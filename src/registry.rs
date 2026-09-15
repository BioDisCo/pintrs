use std::collections::HashMap;

use crate::definition::*;
use crate::errors::*;
use crate::parser;
use crate::units_container::UnitsContainer;

const UNIT_CACHE_MAX: usize = 512;

/// A validated conversion with all unit lookups performed. Keep the arithmetic
/// order identical for scalar and array values, including offsets and logs.
pub(crate) enum Conversion {
    Multiplicative(f64),
    Offset {
        src_factor: f64,
        src_offset: f64,
        dst_factor: f64,
        dst_offset: f64,
    },
    Logarithmic {
        src_factor: f64,
        dst_factor: f64,
        src_log: Option<(f64, f64)>,
        dst_log: Option<(f64, f64)>,
    },
}

impl Conversion {
    #[inline]
    pub(crate) fn apply(&self, value: f64) -> f64 {
        match *self {
            Self::Multiplicative(factor) => value * factor,
            Self::Offset {
                src_factor,
                src_offset,
                dst_factor,
                dst_offset,
            } => (value * src_factor + src_offset - dst_offset) / dst_factor,
            Self::Logarithmic {
                src_factor,
                dst_factor,
                src_log,
                dst_log,
            } => {
                let lin = match src_log {
                    Some((lb, lf)) => src_factor * lb.powf(value / lf),
                    None => value * src_factor,
                };
                match dst_log {
                    Some((lb, lf)) => lf * (lin / dst_factor).ln() / lb.ln(),
                    None => lin / dst_factor,
                }
            }
        }
    }
}

/// Internal representation of a unit in the registry.
#[derive(Debug, Clone)]
pub struct UnitEntry {
    pub name: String,
    /// Conversion factor to the reference unit (in root units)
    pub factor: f64,
    /// The dimensions of this unit expressed as root units
    pub root_units: UnitsContainer,
    /// The dimensionality expressed as base dimensions like [length], [time]
    pub dimensionality: UnitsContainer,
    /// Offset for non-multiplicative units (e.g. degC offset: 273.15)
    pub offset: f64,
    /// Logarithmic base/factor for log units (e.g. dB: logbase 10, logfactor 10).
    /// `None` for ordinary (linear) units.
    pub logbase: Option<f64>,
    pub logfactor: Option<f64>,
    pub symbol: Option<String>,
    pub aliases: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PrefixEntry {
    pub factor: f64,
    pub symbol: Option<String>,
    pub aliases: Vec<String>,
}

/// The UnitRegistry holds all unit definitions, prefixes, and conversion logic.
pub struct UnitRegistry {
    /// Map from canonical name -> UnitEntry
    units: HashMap<String, UnitEntry>,
    /// Map from prefix name -> PrefixEntry
    prefixes: HashMap<String, PrefixEntry>,
    /// Map from any name (symbol, alias, plural) -> canonical name
    name_map: HashMap<String, String>,
    /// Map from prefix symbol/alias -> canonical prefix name
    prefix_map: HashMap<String, String>,
    /// Raw definitions (needed for multi-pass resolution)
    raw_unit_defs: Vec<UnitDef>,
    /// Map from dimension name like "[length]" -> base dimension or derived
    dimensions: HashMap<String, Option<String>>,
    /// Whether the registry is case sensitive
    pub case_sensitive: bool,
    /// Cache for parsed unit expressions
    unit_expr_cache: HashMap<String, UnitsContainer>,
    /// Cache for unit info: name -> (factor, root_units, dimensionality)
    unit_info_cache: HashMap<String, (f64, UnitsContainer, UnitsContainer)>,
    /// Pre-sorted prefix strings (longest first) for fast prefix stripping
    sorted_prefixes: Vec<(String, f64)>,
}

impl UnitRegistry {
    pub fn new() -> PintResult<Self> {
        let mut reg = Self {
            units: HashMap::new(),
            prefixes: HashMap::new(),
            name_map: HashMap::new(),
            prefix_map: HashMap::new(),
            raw_unit_defs: Vec::new(),
            dimensions: HashMap::new(),
            case_sensitive: true,
            unit_expr_cache: HashMap::new(),
            unit_info_cache: HashMap::new(),
            sorted_prefixes: Vec::new(),
        };

        // Load embedded default definitions
        let default_txt = include_str!("default_en.txt");
        let constants_txt = include_str!("constants_en.txt");

        // Parse definitions
        let mut all_defs = parser::parse_definitions(default_txt);

        // Resolve @import directives
        let mut resolved = Vec::new();
        for def in all_defs.drain(..) {
            match def {
                Definition::Import(ref filename) if filename == "constants_en.txt" => {
                    let const_defs = parser::parse_definitions(constants_txt);
                    resolved.extend(const_defs);
                }
                _ => resolved.push(def),
            }
        }

        // First pass: register prefixes
        for def in &resolved {
            if let Definition::Prefix(p) = def {
                reg.add_prefix(p);
            }
        }

        // Build sorted prefix list for fast prefix stripping
        reg.rebuild_sorted_prefixes();

        // Collect unit definitions for multi-pass resolution
        let mut unit_defs = Vec::new();
        let mut alias_defs = Vec::new();

        for def in &resolved {
            match def {
                Definition::Unit(u) => {
                    unit_defs.push(u.clone());
                }
                Definition::Dimension(d) => {
                    reg.dimensions.insert(d.name.clone(), d.relation.clone());
                }
                Definition::Alias(a) => {
                    alias_defs.push(a.clone());
                }
                _ => {}
            }
        }

        reg.raw_unit_defs = unit_defs.clone();

        // Multi-pass: resolve units (some depend on others not yet defined)
        let mut remaining = unit_defs;
        let max_passes = 20;
        for _ in 0..max_passes {
            if remaining.is_empty() {
                break;
            }
            let prev_len = remaining.len();
            let mut unresolved = Vec::new();
            for def in remaining.drain(..) {
                match reg.try_add_unit(&def) {
                    Ok(()) => {}
                    Err(_) => {
                        unresolved.push(def);
                    }
                }
            }
            if unresolved.len() == prev_len {
                break;
            }
            remaining = unresolved;
        }

        // Promote kilogram to root unit for [mass].
        // In SI, kilogram (not gram) is the base unit for mass even though
        // gram is the unprefixed form in the definition file.  Pint applies
        // the same promotion so that to_base_units() returns kilograms.
        reg.promote_kilogram();

        // Process aliases
        for alias_def in &alias_defs {
            if let Some(canonical) = reg.name_map.get(&alias_def.name).cloned() {
                for alias in &alias_def.aliases {
                    reg.name_map.insert(alias.clone(), canonical.clone());
                    reg.name_map
                        .insert(format!("{}s", alias), canonical.clone());
                }
            }
        }

        Ok(reg)
    }

    fn add_prefix(&mut self, p: &PrefixDef) {
        let entry = PrefixEntry {
            factor: p.factor,
            symbol: p.symbol.clone(),
            aliases: p.aliases.clone(),
        };

        self.prefix_map.insert(p.name.clone(), p.name.clone());
        if let Some(sym) = &p.symbol {
            self.prefix_map.insert(sym.clone(), p.name.clone());
        }
        for alias in &p.aliases {
            self.prefix_map.insert(alias.clone(), p.name.clone());
        }

        self.prefixes.insert(p.name.clone(), entry);
    }

    fn try_add_unit(&mut self, def: &UnitDef) -> PintResult<()> {
        if def.is_base {
            // Base unit: defines a new dimension
            let dim_name = def.dimension.as_ref().unwrap().clone();
            let entry = UnitEntry {
                name: def.name.clone(),
                factor: 1.0,
                root_units: UnitsContainer::from_single(def.name.clone(), 1.0),
                dimensionality: UnitsContainer::from_single(dim_name.clone(), 1.0),
                offset: def.offset.unwrap_or(0.0),
                logbase: def.logbase,
                logfactor: def.logfactor,
                symbol: def.symbol.clone(),
                aliases: def.aliases.clone(),
            };
            self.register_unit(entry);
            self.dimensions.insert(dim_name, None);
            return Ok(());
        }

        // Units defined as "[]" (e.g. radian, bit, count) are dimensionless but
        // act as their own base unit -- to_base_units() on a radian should
        // return radian, not "dimensionless".
        if def.relation.trim() == "[]" {
            let entry = UnitEntry {
                name: def.name.clone(),
                factor: 1.0,
                root_units: UnitsContainer::from_single(def.name.clone(), 1.0),
                dimensionality: UnitsContainer::new(),
                offset: def.offset.unwrap_or(0.0),
                logbase: def.logbase,
                logfactor: def.logfactor,
                symbol: def.symbol.clone(),
                aliases: def.aliases.clone(),
            };
            self.register_unit(entry);
            return Ok(());
        }

        // Derived unit: resolve the relation
        let (factor, root_units, dimensionality) = self.resolve_relation(&def.relation)?;

        let entry = UnitEntry {
            name: def.name.clone(),
            factor,
            root_units,
            dimensionality,
            offset: def.offset.unwrap_or(0.0),
            logbase: def.logbase,
            logfactor: def.logfactor,
            symbol: def.symbol.clone(),
            aliases: def.aliases.clone(),
        };

        self.register_unit(entry);
        Ok(())
    }

    /// Promote kilogram to the root unit for mass (matching pint behaviour).
    ///
    /// After all definitions are loaded, `gram` is the root unit for `[mass]`
    /// because the definition file says `gram = [mass]`.  In SI however,
    /// `kilogram` is the base unit.  This method rewrites every UnitEntry so
    /// that occurrences of `gram` in `root_units` are replaced by `kilogram`
    /// with the factor divided by 1000 for each power of gram.
    fn promote_kilogram(&mut self) {
        let kilo_factor = match self.prefixes.get("kilo") {
            Some(p) => p.factor,
            None => return,
        };
        if !self.units.contains_key("gram") {
            return;
        }

        let gram_key = "gram";
        let kg_key = "kilogram";

        let names: Vec<String> = self.units.keys().cloned().collect();
        for name in names {
            let entry = self.units.get(&name).unwrap().clone();
            let gram_exp = entry.root_units.get(gram_key);
            if gram_exp == 0.0 {
                continue;
            }
            let mut map = indexmap::IndexMap::new();
            let mut extra_factor = 1.0_f64;
            for (unit, &exp) in entry.root_units.iter() {
                if unit == gram_key {
                    map.insert(kg_key.to_string(), exp);
                    extra_factor /= kilo_factor.powf(exp);
                } else {
                    map.insert(unit.clone(), exp);
                }
            }
            let mut updated = entry;
            updated.root_units = UnitsContainer::from_map(map);
            updated.factor *= extra_factor;
            self.units.insert(name, updated);
        }

        if !self.name_map.contains_key(kg_key) {
            self.name_map.insert(kg_key.to_string(), kg_key.to_string());
            self.name_map
                .insert("kilograms".to_string(), kg_key.to_string());
            self.name_map.insert("kg".to_string(), kg_key.to_string());
        }

        self.unit_info_cache.clear();
        self.unit_expr_cache.clear();
    }

    fn register_unit(&mut self, entry: UnitEntry) {
        let canonical = entry.name.clone();

        // Register all name variants -> canonical name
        self.name_map.insert(canonical.clone(), canonical.clone());
        // Plural
        self.name_map
            .insert(format!("{}s", canonical), canonical.clone());

        if let Some(ref sym) = entry.symbol {
            self.name_map.insert(sym.clone(), canonical.clone());
        }
        for alias in &entry.aliases {
            self.name_map.insert(alias.clone(), canonical.clone());
            // Plural of aliases
            self.name_map
                .insert(format!("{}s", alias), canonical.clone());
        }

        self.units.insert(canonical, entry);
    }

    /// Resolve a relation string like "1e-10 * meter", "60 * second",
    /// "kilogram * meter / second ** 2", "[mass] * [length] / [time] ** 2",
    /// or just "micrometer" into (factor, root_units, dimensionality).
    fn resolve_relation(
        &self,
        relation: &str,
    ) -> PintResult<(f64, UnitsContainer, UnitsContainer)> {
        let relation = relation.trim();

        // Special case: empty relation = dimensionless
        if relation.is_empty() || relation == "[]" {
            return Ok((1.0, UnitsContainer::new(), UnitsContainer::new()));
        }

        // Tokenize the relation into numbers, unit references, and operators
        let tokens = tokenize_relation(relation);
        self.eval_relation_tokens(&tokens)
    }

    fn eval_relation_tokens(
        &self,
        tokens: &[RelToken],
    ) -> PintResult<(f64, UnitsContainer, UnitsContainer)> {
        let mut factor = 1.0_f64;
        let mut root_units = UnitsContainer::new();
        let mut dimensionality = UnitsContainer::new();
        let mut pending_op = RelOp::Mul;

        let mut i = 0;
        while i < tokens.len() {
            match &tokens[i] {
                RelToken::Number(n) => {
                    let mut val = *n;
                    // Check for ** (power) right after number
                    if i + 2 < tokens.len() {
                        if let RelToken::Op(RelOp::Pow) = &tokens[i + 1] {
                            if let RelToken::Number(exp) = &tokens[i + 2] {
                                val = val.powf(*exp);
                                i += 2;
                            }
                        }
                    }
                    match pending_op {
                        RelOp::Mul => factor *= val,
                        RelOp::Div => factor /= val,
                        RelOp::Pow => factor = factor.powf(val),
                    }
                }
                RelToken::UnitRef(name) => {
                    // Check for ** (power) right after unit
                    let mut power = 1.0;
                    if i + 2 < tokens.len() {
                        if let RelToken::Op(RelOp::Pow) = &tokens[i + 1] {
                            if let RelToken::Number(exp) = &tokens[i + 2] {
                                power = *exp;
                                i += 2;
                            }
                        }
                    }

                    // Check if name is a dimension reference like [length]
                    if name.starts_with('[') && name.ends_with(']') {
                        let dim_uc = UnitsContainer::from_single(name.clone(), power);
                        match pending_op {
                            RelOp::Mul => {
                                dimensionality = &dimensionality * &dim_uc;
                            }
                            RelOp::Div => {
                                dimensionality = &dimensionality / &dim_uc;
                            }
                            _ => {}
                        }
                    } else {
                        // Resolve the unit reference
                        let (uf, uru, udim) = self.resolve_unit_ref(name)?;
                        match pending_op {
                            RelOp::Mul => {
                                factor *= uf.powf(power);
                                root_units = &root_units * &uru.pow(power);
                                dimensionality = &dimensionality * &udim.pow(power);
                            }
                            RelOp::Div => {
                                factor /= uf.powf(power);
                                root_units = &root_units / &uru.pow(power);
                                dimensionality = &dimensionality / &udim.pow(power);
                            }
                            RelOp::Pow => {
                                // Unusual but handle it
                                factor = factor.powf(uf.powf(power));
                            }
                        }
                    }
                }
                RelToken::Op(op) => {
                    pending_op = *op;
                }
                RelToken::LParen => {
                    // Find matching RParen and recurse
                    let mut depth = 1;
                    let start = i + 1;
                    let mut j = start;
                    while j < tokens.len() && depth > 0 {
                        match &tokens[j] {
                            RelToken::LParen => depth += 1,
                            RelToken::RParen => depth -= 1,
                            _ => {}
                        }
                        if depth > 0 {
                            j += 1;
                        }
                    }
                    let sub_tokens = &tokens[start..j];
                    let (sf, sru, sdim) = self.eval_relation_tokens(sub_tokens)?;

                    // Check for ** after parens
                    let mut power = 1.0;
                    if j + 2 < tokens.len() {
                        if let RelToken::Op(RelOp::Pow) = &tokens[j + 1] {
                            if let RelToken::Number(exp) = &tokens[j + 2] {
                                power = *exp;
                                j += 2;
                            }
                        }
                    }

                    match pending_op {
                        RelOp::Mul => {
                            factor *= sf.powf(power);
                            root_units = &root_units * &sru.pow(power);
                            dimensionality = &dimensionality * &sdim.pow(power);
                        }
                        RelOp::Div => {
                            factor /= sf.powf(power);
                            root_units = &root_units / &sru.pow(power);
                            dimensionality = &dimensionality / &sdim.pow(power);
                        }
                        _ => {}
                    }
                    i = j;
                }
                RelToken::RParen => {
                    // Should not happen at top level
                }
            }
            i += 1;
        }

        Ok((factor, root_units, dimensionality))
    }

    /// Resolve a single unit name (possibly prefixed) to its factor, root_units, dimensionality
    fn resolve_unit_ref(&self, name: &str) -> PintResult<(f64, UnitsContainer, UnitsContainer)> {
        // First try direct lookup
        if let Some(canonical) = self.name_map.get(name) {
            if let Some(entry) = self.units.get(canonical) {
                return Ok((
                    entry.factor,
                    entry.root_units.clone(),
                    entry.dimensionality.clone(),
                ));
            }
        }

        // Try prefixed unit
        if let Some((prefix_factor, base_canonical)) = self.try_strip_prefix(name) {
            if let Some(entry) = self.units.get(&base_canonical) {
                return Ok((
                    prefix_factor * entry.factor,
                    entry.root_units.clone(),
                    entry.dimensionality.clone(),
                ));
            }
        }

        Err(Box::new(PintError::UndefinedUnitError {
            unit_name: name.to_string(),
        }))
    }

    fn rebuild_sorted_prefixes(&mut self) {
        let mut sp: Vec<(String, f64)> = Vec::new();
        for (name, entry) in &self.prefixes {
            if !name.is_empty() {
                sp.push((name.clone(), entry.factor));
            }
            if let Some(sym) = &entry.symbol {
                if !sym.is_empty() {
                    sp.push((sym.clone(), entry.factor));
                }
            }
            for alias in &entry.aliases {
                if !alias.is_empty() {
                    sp.push((alias.clone(), entry.factor));
                }
            }
        }
        sp.sort_by_key(|b| std::cmp::Reverse(b.0.len()));
        self.sorted_prefixes = sp;
    }

    /// Try to strip a prefix from a unit name.
    /// Returns (prefix_factor, canonical_base_unit_name) or None.
    #[inline]
    fn try_strip_prefix(&self, name: &str) -> Option<(f64, String)> {
        for (prefix_str, factor) in &self.sorted_prefixes {
            if name.len() > prefix_str.len() && name.starts_with(prefix_str.as_str()) {
                let remainder = &name[prefix_str.len()..];
                if let Some(canonical) = self.name_map.get(remainder) {
                    if self.units.contains_key(canonical) {
                        return Some((*factor, canonical.clone()));
                    }
                }
            }
        }
        None
    }

    // --- Public API ---

    /// Get the canonical name for a unit string
    pub fn get_canonical_name(&self, name: &str) -> PintResult<String> {
        let lookup = if self.case_sensitive {
            name.to_string()
        } else {
            name.to_lowercase()
        };

        if let Some(canonical) = self.name_map.get(&lookup) {
            return Ok(canonical.clone());
        }

        // Try prefixed
        if let Some((_, canonical)) = self.try_strip_prefix(&lookup) {
            return Ok(format!("{}(prefixed)", canonical));
        }

        Err(Box::new(PintError::UndefinedUnitError {
            unit_name: name.to_string(),
        }))
    }

    /// Parse a unit expression string like "kg*m/s^2" into a UnitsContainer (canonical names).
    pub fn parse_unit_expr(&mut self, expr: &str) -> PintResult<UnitsContainer> {
        let expr = expr.trim();
        if expr.is_empty() || expr == "dimensionless" {
            return Ok(UnitsContainer::new());
        }

        if let Some(cached) = self.unit_expr_cache.get(expr) {
            return Ok(cached.clone());
        }

        let tokens = tokenize_relation(expr);
        let result = self.eval_unit_expr_tokens(&tokens)?;

        if self.unit_expr_cache.len() < UNIT_CACHE_MAX {
            self.unit_expr_cache
                .insert(expr.to_string(), result.clone());
        }

        Ok(result)
    }

    /// Evaluate unit expression tokens into a UnitsContainer
    fn eval_unit_expr_tokens(&self, tokens: &[RelToken]) -> PintResult<UnitsContainer> {
        let mut result = UnitsContainer::new();
        let mut pending_op = RelOp::Mul;
        let mut pending_factor = 1.0_f64;

        let mut i = 0;
        while i < tokens.len() {
            match &tokens[i] {
                RelToken::Number(n) => {
                    // Numbers in unit expressions are usually exponents or scale factors
                    // Check if next token is a power op
                    pending_factor *= n;
                }
                RelToken::UnitRef(name) => {
                    let canonical = self.resolve_to_canonical(name)?;
                    let mut power = 1.0;
                    if i + 2 < tokens.len() {
                        if let RelToken::Op(RelOp::Pow) = &tokens[i + 1] {
                            if let RelToken::Number(exp) = &tokens[i + 2] {
                                power = *exp;
                                i += 2;
                            }
                        }
                    }
                    match pending_op {
                        RelOp::Mul => {
                            result = result.add(&canonical, power);
                        }
                        RelOp::Div => {
                            result = result.add(&canonical, -power);
                        }
                        _ => {}
                    }
                }
                RelToken::Op(op) => {
                    pending_op = *op;
                }
                RelToken::LParen => {
                    let mut depth = 1;
                    let start = i + 1;
                    let mut j = start;
                    while j < tokens.len() && depth > 0 {
                        match &tokens[j] {
                            RelToken::LParen => depth += 1,
                            RelToken::RParen => depth -= 1,
                            _ => {}
                        }
                        if depth > 0 {
                            j += 1;
                        }
                    }
                    let sub = self.eval_unit_expr_tokens(&tokens[start..j])?;
                    let mut power = 1.0;
                    if j + 2 < tokens.len() {
                        if let RelToken::Op(RelOp::Pow) = &tokens[j + 1] {
                            if let RelToken::Number(exp) = &tokens[j + 2] {
                                power = *exp;
                                j += 2;
                            }
                        }
                    }
                    let sub = sub.pow(power);
                    match pending_op {
                        RelOp::Mul => result = &result * &sub,
                        RelOp::Div => result = &result / &sub,
                        _ => {}
                    }
                    i = j;
                }
                RelToken::RParen => {}
            }
            i += 1;
        }

        let _ = pending_factor; // Scale factors in unit expressions are handled during conversion
        Ok(result)
    }

    /// Resolve a unit name (possibly prefixed) to its canonical name
    fn resolve_to_canonical(&self, name: &str) -> PintResult<String> {
        // Direct lookup
        if let Some(canonical) = self.name_map.get(name) {
            return Ok(canonical.clone());
        }

        // Try prefixed - store as a prefixed unit
        if let Some((_prefix_factor, _base_canonical)) = self.try_strip_prefix(name) {
            return Ok(name.to_string());
        }

        Err(Box::new(PintError::UndefinedUnitError {
            unit_name: name.to_string(),
        }))
    }

    /// Get the dimensionality of a units container
    pub fn get_dimensionality(&mut self, units: &UnitsContainer) -> PintResult<UnitsContainer> {
        let mut result = UnitsContainer::new();
        for (unit_name, &exp) in units.iter() {
            let dim = self.get_unit_dimensionality(unit_name)?;
            result = &result * &dim.pow(exp);
        }
        Ok(result)
    }

    fn ensure_unit_info_cached(&mut self, name: &str) -> PintResult<()> {
        if self.unit_info_cache.contains_key(name) {
            return Ok(());
        }
        let info = self.resolve_unit_ref(name)?;
        self.unit_info_cache.insert(name.to_string(), info);
        Ok(())
    }

    #[inline]
    fn get_unit_dimensionality(&mut self, name: &str) -> PintResult<UnitsContainer> {
        self.ensure_unit_info_cached(name)?;
        Ok(self.unit_info_cache.get(name).unwrap().2.clone())
    }

    /// Get the conversion factor between two unit containers.
    /// If they have different dimensionality, returns an error.
    pub fn get_conversion_factor(
        &mut self,
        src: &UnitsContainer,
        dst: &UnitsContainer,
    ) -> PintResult<f64> {
        // Most conversions are between single units (km -> m, hour -> second).
        // Compare their cached dimensions directly, without allocating temporary
        // containers or raising factors to the first power.
        if src.len() == 1 && dst.len() == 1 {
            let (src_name, &src_exp) = src.iter().next().unwrap();
            let (dst_name, &dst_exp) = dst.iter().next().unwrap();
            if src_exp == 1.0 && dst_exp == 1.0 {
                self.ensure_unit_info_cached(src_name)?;
                self.ensure_unit_info_cached(dst_name)?;
                let src_info = &self.unit_info_cache[src_name];
                let dst_info = &self.unit_info_cache[dst_name];
                if src_info.2 == dst_info.2 {
                    return Ok(src_info.0 / dst_info.0);
                }
            }
        }

        // Check dimensionality compatibility
        let src_dim = self.get_dimensionality(src)?;
        let dst_dim = self.get_dimensionality(dst)?;

        if src_dim != dst_dim {
            return Err(Box::new(PintError::DimensionalityError {
                src_units: src.to_string(),
                dst_units: dst.to_string(),
                src_dim: Some(src_dim),
                dst_dim: Some(dst_dim),
            }));
        }

        let src_factor = self.get_root_factor(src)?;
        let dst_factor = self.get_root_factor(dst)?;

        Ok(src_factor / dst_factor)
    }

    /// Get the total conversion factor from a UnitsContainer to root units
    fn get_root_factor(&mut self, units: &UnitsContainer) -> PintResult<f64> {
        let mut factor = 1.0_f64;
        for (unit_name, &exp) in units.iter() {
            let uf = self.get_unit_factor(unit_name)?;
            factor *= uf.powf(exp);
        }
        Ok(factor)
    }

    #[inline]
    fn get_unit_factor(&mut self, name: &str) -> PintResult<f64> {
        self.ensure_unit_info_cached(name)?;
        if let Some(info) = self.unit_info_cache.get(name) {
            return Ok(info.0);
        }
        Err(Box::new(PintError::UndefinedUnitError {
            unit_name: name.to_string(),
        }))
    }

    /// Get the root units (base units) for a UnitsContainer
    pub fn get_root_units(&mut self, units: &UnitsContainer) -> PintResult<(f64, UnitsContainer)> {
        let mut factor = 1.0_f64;
        let mut result = UnitsContainer::new();
        for (unit_name, &exp) in units.iter() {
            let (uf, uru) = self.get_unit_root_units(unit_name)?;
            factor *= uf.powf(exp);
            result = &result * &uru.pow(exp);
        }
        Ok((factor, result))
    }

    #[inline]
    fn get_unit_root_units(&mut self, name: &str) -> PintResult<(f64, UnitsContainer)> {
        self.ensure_unit_info_cached(name)?;
        if let Some(info) = self.unit_info_cache.get(name) {
            return Ok((info.0, info.1.clone()));
        }
        Err(Box::new(PintError::UndefinedUnitError {
            unit_name: name.to_string(),
        }))
    }

    /// Get the offset for a unit
    #[inline]
    pub fn get_unit_offset(&self, name: &str) -> f64 {
        if let Some(canonical) = self.name_map.get(name) {
            if let Some(entry) = self.units.get(canonical) {
                return entry.offset;
            }
        }
        0.0
    }

    /// Check if a unit has a non-zero offset (non-multiplicative)
    #[inline]
    pub fn is_offset_unit(&self, name: &str) -> bool {
        self.get_unit_offset(name) != 0.0
    }

    /// Get the logarithmic (base, factor) for a unit, if it is a log unit.
    #[inline]
    pub fn get_unit_log(&self, name: &str) -> Option<(f64, f64)> {
        let canonical = self.name_map.get(name)?;
        let entry = self.units.get(canonical)?;
        match (entry.logbase, entry.logfactor) {
            (Some(lb), Some(lf)) => Some((lb, lf)),
            _ => None,
        }
    }

    #[inline]
    pub fn is_log_unit(&self, name: &str) -> bool {
        self.get_unit_log(name).is_some()
    }

    #[inline]
    pub fn has_log_units(&self, units: &UnitsContainer) -> bool {
        units.iter().any(|(name, _)| self.is_log_unit(name))
    }

    /// A unit is non-multiplicative if it has an offset (degC) or is logarithmic
    /// (dB). Addition/subtraction of such units follows special rules.
    #[inline]
    pub fn is_non_multiplicative(&self, units: &UnitsContainer) -> bool {
        self.has_offset_units(units) || self.has_log_units(units)
    }

    /// Whether a single-unit container is a registered `delta_*` (difference)
    /// unit, which may be added to/subtracted from an absolute offset unit.
    fn is_delta_unit(&self, units: &UnitsContainer) -> bool {
        if units.len() != 1 {
            return false;
        }
        match units.iter().next() {
            Some((name, &exp)) if (exp - 1.0).abs() <= f64::EPSILON => self
                .name_map
                .get(name)
                .is_some_and(|c| c.starts_with("delta_")),
            _ => false,
        }
    }

    /// The `delta_<name>` unit container for a single offset/log unit, if such a
    /// delta unit is registered (e.g. degC -> delta_degree_Celsius).
    fn delta_units_of(&self, units: &UnitsContainer) -> Option<UnitsContainer> {
        if units.len() != 1 {
            return None;
        }
        let (name, &exp) = units.iter().next()?;
        if (exp - 1.0).abs() > f64::EPSILON {
            return None;
        }
        let canonical = self.name_map.get(name)?;
        let delta_name = format!("delta_{canonical}");
        if self.name_map.contains_key(&delta_name) {
            Some(UnitsContainer::from_single(delta_name, 1.0))
        } else {
            None
        }
    }

    /// Add or subtract two quantities where at least one has non-multiplicative
    /// (offset/log) units, following pint's rules:
    /// - absolute +/- absolute addition is ambiguous -> error
    /// - absolute - absolute -> a delta (difference)
    /// - absolute +/- a multiplicative (step/delta) operand -> stays absolute
    pub fn offset_log_add_sub(
        &mut self,
        su: &UnitsContainer,
        sm: f64,
        ou: &UnitsContainer,
        om: f64,
        subtract: bool,
    ) -> PintResult<(f64, UnitsContainer)> {
        let sd = self.get_dimensionality(su)?;
        let od = self.get_dimensionality(ou)?;
        if sd != od {
            return Err(Box::new(PintError::DimensionalityError {
                src_units: su.to_string(),
                dst_units: ou.to_string(),
                src_dim: Some(sd),
                dst_dim: Some(od),
            }));
        }
        let self_nm = self.is_non_multiplicative(su);
        let self_delta = self.is_delta_unit(su);
        let other_delta = self.is_delta_unit(ou);
        let (sf, sroot) = self.get_root_units(su)?;
        let (of, oroot) = self.get_root_units(ou)?;

        let offset_err = || {
            Box::new(PintError::OffsetUnitCalculusError {
                src_units: su.to_string(),
                dst_units: ou.to_string(),
            })
        };

        if !subtract {
            // Only a delta may be added to an absolute offset/log unit; adding
            // anything else (another absolute, or a plain unit like kelvin) is
            // ambiguous, like pint.
            if self_nm {
                if other_delta {
                    return Ok((sm + om * (of / sf), su.clone()));
                }
                return Err(offset_err());
            }
            // other_nm: self must be the delta to keep the absolute result.
            if self_delta {
                return Ok((om + sm * (sf / of), ou.clone()));
            }
            return Err(offset_err());
        }

        // Subtraction. abs - delta -> abs (step); abs - abs -> delta (difference).
        if self_nm {
            if other_delta {
                return Ok((sm - om * (of / sf), su.clone()));
            }
            let diff = if su == ou {
                sm - om
            } else {
                let self_base = self.convert(sm, su, &sroot)?;
                let other_base = self.convert(om, ou, &sroot)?;
                (self_base - other_base) / sf
            };
            let units = self.delta_units_of(su).unwrap_or_else(|| su.clone());
            return Ok((diff, units));
        }
        // other_nm, self is not (other is the absolute).
        if self_delta {
            // delta - absolute -> absolute: apply the delta step to -absolute.
            return Ok((sm * (sf / of) - om, ou.clone()));
        }
        // plain - absolute (e.g. kelvin - degC) -> delta of the absolute.
        let self_base = self.convert(sm, su, &oroot)?;
        let other_base = self.convert(om, ou, &oroot)?;
        let diff = (self_base - other_base) / of;
        let units = self.delta_units_of(ou).unwrap_or_else(|| ou.clone());
        Ok((diff, units))
    }

    /// Log (base, factor) for a single-unit (exponent 1) container, else None.
    fn single_log_params(&self, units: &UnitsContainer) -> Option<(f64, f64)> {
        if units.len() != 1 {
            return None;
        }
        let (name, &exp) = units.iter().next()?;
        if (exp - 1.0).abs() > f64::EPSILON {
            return None;
        }
        self.get_unit_log(name)
    }

    /// Convert a value from src units to dst units
    pub fn convert(
        &mut self,
        value: f64,
        src: &UnitsContainer,
        dst: &UnitsContainer,
    ) -> PintResult<f64> {
        // Logarithmic units (dB, Np, ...) convert via their log/exp transform.
        if self.has_log_units(src) || self.has_log_units(dst) {
            return Ok(self.prepare_log_conversion(src, dst)?.apply(value));
        }

        // Handle offset units
        let src_has_offset = self.has_offset_units(src);
        let dst_has_offset = self.has_offset_units(dst);

        if src_has_offset || dst_has_offset {
            return Ok(self.prepare_offset_conversion(src, dst)?.apply(value));
        }

        let factor = self.get_conversion_factor(src, dst)?;
        Ok(value * factor)
    }

    /// Resolve units once for a batch of magnitudes. No plan is cached across
    /// calls, so runtime definition changes are visible on the next conversion.
    pub(crate) fn prepare_conversion(
        &mut self,
        src: &UnitsContainer,
        dst: &UnitsContainer,
    ) -> PintResult<Conversion> {
        if self.has_log_units(src) || self.has_log_units(dst) {
            self.prepare_log_conversion(src, dst)
        } else if self.has_offset_units(src) || self.has_offset_units(dst) {
            self.prepare_offset_conversion(src, dst)
        } else {
            Ok(Conversion::Multiplicative(
                self.get_conversion_factor(src, dst)?,
            ))
        }
    }

    /// Convert involving logarithmic units, e.g. `dB <-> dimensionless`,
    /// `dBm <-> watt`. A log unit maps to/from its linear reference value via
    /// `x_lin = scale * logbase^(x_log / logfactor)` (and the inverse).
    fn prepare_log_conversion(
        &mut self,
        src: &UnitsContainer,
        dst: &UnitsContainer,
    ) -> PintResult<Conversion> {
        let src_dim = self.get_dimensionality(src)?;
        let dst_dim = self.get_dimensionality(dst)?;
        if src_dim != dst_dim {
            return Err(Box::new(PintError::DimensionalityError {
                src_units: src.to_string(),
                dst_units: dst.to_string(),
                src_dim: Some(src_dim),
                dst_dim: Some(dst_dim),
            }));
        }
        let src_log = self.single_log_params(src);
        let dst_log = self.single_log_params(dst);
        let (src_factor, _) = self.get_root_units(src)?;
        let (dst_factor, _) = self.get_root_units(dst)?;
        Ok(Conversion::Logarithmic {
            src_factor,
            dst_factor,
            src_log,
            dst_log,
        })
    }

    #[inline]
    pub fn has_offset_units(&self, units: &UnitsContainer) -> bool {
        for (name, _) in units.iter() {
            if self.is_offset_unit(name) {
                return true;
            }
        }
        false
    }

    fn prepare_offset_conversion(
        &mut self,
        src: &UnitsContainer,
        dst: &UnitsContainer,
    ) -> PintResult<Conversion> {
        let src_dim = self.get_dimensionality(src)?;
        let dst_dim = self.get_dimensionality(dst)?;
        if src_dim != dst_dim {
            return Err(Box::new(PintError::DimensionalityError {
                src_units: src.to_string(),
                dst_units: dst.to_string(),
                src_dim: Some(src_dim),
                dst_dim: Some(dst_dim),
            }));
        }

        // Simple case: single unit on each side
        // Pint's OffsetConverter uses:
        //   to_reference(value)   = value * scale + offset
        //   from_reference(value) = (value - offset) / scale
        if src.len() == 1 && dst.len() == 1 {
            let (src_name, &src_exp) = src.iter().next().unwrap();
            let (dst_name, &dst_exp) = dst.iter().next().unwrap();

            if (src_exp - 1.0).abs() < f64::EPSILON && (dst_exp - 1.0).abs() < f64::EPSILON {
                let src_factor = self.get_unit_factor(src_name)?;
                let dst_factor = self.get_unit_factor(dst_name)?;
                let src_offset = self.get_unit_offset(src_name);
                let dst_offset = self.get_unit_offset(dst_name);

                return Ok(Conversion::Offset {
                    src_factor,
                    src_offset,
                    dst_factor,
                    dst_offset,
                });
            }
        }

        // Fallback: multiplicative only
        let factor = self.get_conversion_factor(src, dst)?;
        Ok(Conversion::Multiplicative(factor))
    }

    /// Check if a unit name is known to the registry
    #[inline]
    pub fn is_known_unit(&self, name: &str) -> bool {
        if name == "dimensionless" {
            return true;
        }
        if self.name_map.contains_key(name) {
            return true;
        }
        self.try_strip_prefix(name).is_some()
    }

    /// Define a new unit at runtime (e.g. from ureg.define())
    pub fn define_unit(&mut self, def: &UnitDef) -> PintResult<()> {
        self.try_add_unit(def)?;
        self.unit_info_cache.clear();
        self.unit_expr_cache.clear();
        Ok(())
    }

    /// Define a new prefix at runtime
    pub fn define_prefix(&mut self, p: &PrefixDef) {
        self.add_prefix(p);
        self.rebuild_sorted_prefixes();
        self.unit_info_cache.clear();
        self.unit_expr_cache.clear();
    }

    /// Get all unit canonical names that match a given dimensionality
    pub fn get_units_by_dimensionality(&self, dim: &UnitsContainer) -> Vec<String> {
        self.units
            .iter()
            .filter(|(_, entry)| entry.dimensionality == *dim)
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Get all prefix names with their factors
    pub fn get_all_prefixes(&self) -> Vec<(String, f64)> {
        self.prefixes
            .iter()
            .map(|(name, entry)| (name.clone(), entry.factor))
            .collect()
    }

    /// Get all canonical unit names
    pub fn get_all_unit_names(&self) -> Vec<String> {
        self.units.keys().cloned().collect()
    }

    /// Parse a unit name into (prefix, unit_name, suffix) tuples.
    pub fn parse_prefix_and_unit(&self, name: &str) -> Vec<(String, String, String)> {
        // Direct lookup: no prefix
        if let Some(canonical) = self.name_map.get(name) {
            if self.units.contains_key(canonical) {
                return vec![("".to_string(), canonical.clone(), "".to_string())];
            }
        }
        // Try prefix stripping
        for (prefix, _) in &self.sorted_prefixes {
            if let Some(remainder) = name.strip_prefix(prefix.as_str()) {
                if let Some(canonical) = self.name_map.get(remainder) {
                    if self.units.contains_key(canonical) {
                        let prefix_name = self.prefix_map.get(prefix).unwrap_or(prefix);
                        return vec![(prefix_name.clone(), canonical.clone(), "".to_string())];
                    }
                }
            }
        }
        vec![]
    }

    /// Get the display name for a unit in a UnitsContainer.
    /// When `compact` is true, returns the symbol (e.g. "m") if available.
    /// When false, returns the canonical (long) name (e.g. "meter").
    pub fn get_display_name(&self, canonical: &str, compact: bool) -> String {
        if compact {
            if let Some(entry) = self.units.get(canonical) {
                if let Some(ref sym) = entry.symbol {
                    return sym.clone();
                }
            }
        }
        canonical.to_string()
    }

    /// Format a UnitsContainer using canonical (long) unit names.
    pub fn format_units(&self, units: &UnitsContainer) -> String {
        self.format_units_with(units, false)
    }

    /// Format a UnitsContainer using symbols (compact form).
    pub fn format_units_compact(&self, units: &UnitsContainer) -> String {
        self.format_units_with(units, true)
    }

    fn format_units_with(&self, units: &UnitsContainer, compact: bool) -> String {
        if units.is_empty() {
            return "dimensionless".to_string();
        }

        let mut pos: Vec<_> = units.iter().filter(|(_, &v)| v > 0.0).collect();
        let mut neg: Vec<_> = units.iter().filter(|(_, &v)| v < 0.0).collect();
        pos.sort_by(|a, b| a.0.cmp(b.0));
        neg.sort_by(|a, b| a.0.cmp(b.0));

        let fmt_unit = |name: &str, exp: f64| -> String {
            let display = self.get_display_name(name, compact);
            let abs_exp = exp.abs();
            if (abs_exp - 1.0).abs() < f64::EPSILON {
                display
            } else if abs_exp == abs_exp.floor() {
                format!("{} ** {}", display, abs_exp as i64)
            } else {
                format!("{} ** {}", display, abs_exp)
            }
        };

        let pos_str: Vec<String> = pos.iter().map(|(k, &v)| fmt_unit(k, v)).collect();
        let neg_str: Vec<String> = neg.iter().map(|(k, &v)| fmt_unit(k, v)).collect();

        if neg_str.is_empty() {
            pos_str.join(" * ")
        } else if pos_str.is_empty() {
            format!("1 / {}", neg_str.join(" / "))
        } else {
            format!("{} / {}", pos_str.join(" * "), neg_str.join(" / "))
        }
    }
}

// --- Relation tokenizer ---

#[derive(Debug, Clone, Copy, PartialEq)]
enum RelOp {
    Mul,
    Div,
    Pow,
}

#[derive(Debug, Clone)]
enum RelToken {
    Number(f64),
    UnitRef(String),
    Op(RelOp),
    LParen,
    RParen,
}

fn tokenize_relation(s: &str) -> Vec<RelToken> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        match chars[i] {
            ' ' | '\t' => i += 1,
            '(' => {
                tokens.push(RelToken::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(RelToken::RParen);
                i += 1;
            }
            '*' => {
                if i + 1 < chars.len() && chars[i + 1] == '*' {
                    tokens.push(RelToken::Op(RelOp::Pow));
                    i += 2;
                } else {
                    tokens.push(RelToken::Op(RelOp::Mul));
                    i += 1;
                }
            }
            '/' => {
                tokens.push(RelToken::Op(RelOp::Div));
                i += 1;
            }
            '^' => {
                tokens.push(RelToken::Op(RelOp::Pow));
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' || c == '-' => {
                // Check if this could be a negative sign vs minus operator
                let is_unary_minus = c == '-'
                    && (tokens.is_empty()
                        || matches!(tokens.last(), Some(RelToken::Op(_) | RelToken::LParen)));

                if c == '-' && !is_unary_minus {
                    // It's a subtraction operator, treat as a separator
                    tokens.push(RelToken::Op(RelOp::Mul));
                    i += 1;
                    continue;
                }

                let start = i;
                if c == '-' {
                    i += 1;
                }
                while i < chars.len()
                    && (chars[i].is_ascii_digit()
                        || chars[i] == '.'
                        || chars[i] == 'e'
                        || chars[i] == 'E'
                        || ((chars[i] == '+' || chars[i] == '-')
                            && i > start
                            && (chars[i - 1] == 'e' || chars[i - 1] == 'E')))
                {
                    i += 1;
                }
                let num_str: String = chars[start..i].iter().collect();
                if let Ok(v) = num_str.parse::<f64>() {
                    tokens.push(RelToken::Number(v));
                }
            }
            _ => {
                // Unit name or dimension reference
                let start = i;
                while i < chars.len() && !is_rel_separator(chars[i]) {
                    i += 1;
                }
                let name: String = chars[start..i].iter().collect();
                let name = name.trim().to_string();
                if !name.is_empty() {
                    tokens.push(RelToken::UnitRef(name));
                }
            }
        }
    }

    tokens
}

fn is_rel_separator(c: char) -> bool {
    matches!(c, ' ' | '\t' | '*' | '/' | '^' | '(' | ')')
}

impl Default for UnitRegistry {
    fn default() -> Self {
        Self::new().expect("Failed to create default UnitRegistry")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_registry() {
        let reg = UnitRegistry::new().unwrap();
        assert!(reg.is_known_unit("meter"));
        assert!(reg.is_known_unit("m"));
        assert!(reg.is_known_unit("second"));
        assert!(reg.is_known_unit("kilogram"));
    }

    #[test]
    fn test_prefixed_units() {
        let reg = UnitRegistry::new().unwrap();
        assert!(reg.is_known_unit("kilometer"));
        assert!(reg.is_known_unit("millisecond"));
        assert!(reg.is_known_unit("microgram"));
    }

    #[test]
    fn test_conversion() {
        let mut reg = UnitRegistry::new().unwrap();
        let km = UnitsContainer::from_single("kilometer".to_string(), 1.0);
        let m = UnitsContainer::from_single("meter".to_string(), 1.0);
        let factor = reg.get_conversion_factor(&km, &m).unwrap();
        assert!((factor - 1000.0).abs() < 1e-10);
    }

    #[test]
    fn test_dimensionality_check() {
        let mut reg = UnitRegistry::new().unwrap();
        let m = UnitsContainer::from_single("meter".to_string(), 1.0);
        let s = UnitsContainer::from_single("second".to_string(), 1.0);
        assert!(reg.get_conversion_factor(&m, &s).is_err());
    }

    #[test]
    fn test_meter_dimensionality() {
        let mut reg = UnitRegistry::new().unwrap();
        let m = UnitsContainer::from_single("meter".to_string(), 1.0);
        let dim = reg.get_dimensionality(&m).unwrap();
        assert!(!dim.is_empty());
        assert_eq!(dim.get("[length]"), 1.0);
    }
}
