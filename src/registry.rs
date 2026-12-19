use std::collections::HashMap;

use numpy::Complex64;

use crate::definition::*;
use crate::errors::*;
use crate::parser;
use crate::units_container::UnitsContainer;

const UNIT_CACHE_MAX: usize = 512;

/// A validated conversion, shared by scalar and array magnitudes.
pub(crate) enum Conversion {
    Multiplicative(f64),
    ViaRoot { src: Scale, dst: Scale },
}

/// Each side has its own transform, even when the other side is logarithmic.
#[derive(Clone, Copy)]
pub(crate) enum Scale {
    Linear(f64),
    Affine(f64, f64),
    Logarithmic(f64, f64, f64),
}

impl Scale {
    #[inline]
    fn complex_root(self, value: Complex64) -> Complex64 {
        match self {
            Self::Linear(factor) => value * factor,
            Self::Affine(factor, offset) => value * factor + offset,
            Self::Logarithmic(factor, base, multiplier) => {
                (value / multiplier * base.ln()).exp() * factor
            }
        }
    }
}

impl Conversion {
    #[inline]
    pub(crate) fn apply(&self, value: f64) -> f64 {
        match *self {
            Self::Multiplicative(factor) => value * factor,
            // The intermediate linear value can overflow or underflow even
            // when both logarithmic readings are in range.
            Self::ViaRoot {
                src: Scale::Logarithmic(sf, sb, sm),
                dst: Scale::Logarithmic(df, db, dm),
            } => (value / sm * sb.ln() + (sf.ln() - df.ln())) * dm / db.ln(),
            Self::ViaRoot { src, dst } => {
                let root = match src {
                    Scale::Linear(factor) => value * factor,
                    Scale::Affine(factor, offset) => value * factor + offset,
                    Scale::Logarithmic(factor, base, multiplier) => {
                        factor * base.powf(value / multiplier)
                    }
                };
                match dst {
                    Scale::Linear(factor) => root / factor,
                    Scale::Affine(factor, offset) => (root - offset) / factor,
                    Scale::Logarithmic(factor, base, multiplier) => {
                        multiplier * (root / factor).ln() / base.ln()
                    }
                }
            }
        }
    }

    /// Convert a complex reading using the principal logarithm for linear inputs.
    #[inline]
    pub(crate) fn apply_complex(&self, value: Complex64) -> Complex64 {
        match *self {
            Self::Multiplicative(factor) => value * factor,
            // Going through exp and log here would wrap the phase and overflow
            // for large readings even when the answer is representable.
            Self::ViaRoot {
                src: Scale::Logarithmic(sf, sb, sm),
                dst: Scale::Logarithmic(df, db, dm),
            } => (value / sm * sb.ln() + (sf.ln() - df.ln())) * dm / db.ln(),
            Self::ViaRoot { src, dst } => {
                let root = src.complex_root(value);
                match dst {
                    Scale::Linear(factor) => root / factor,
                    Scale::Affine(factor, offset) => (root - offset) / factor,
                    Scale::Logarithmic(factor, base, multiplier) => {
                        (root / factor).ln() * multiplier / base.ln()
                    }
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

impl UnitEntry {
    #[inline]
    fn promote_gram(&mut self, kilo_factor: f64) {
        let power = self.root_units.get("gram");
        if power == 0.0 {
            return;
        }

        // Preserve the order used for display, including compound units.
        let mut map = indexmap::IndexMap::new();
        for (unit, &exp) in self.root_units.iter() {
            if unit == "gram" {
                map.insert("kilogram".to_string(), exp);
            } else {
                map.insert(unit.clone(), exp);
            }
        }
        self.root_units = UnitsContainer::from_map(map);
        self.factor *= 1.0 / kilo_factor.powf(power);
    }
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

        reg.initialize(
            include_str!("default_en.txt"),
            include_str!("constants_en.txt"),
        );
        Ok(reg)
    }

    fn initialize(&mut self, defaults: &str, constants: &str) {
        let mut resolved = Vec::new();
        for def in parser::parse_definitions(defaults) {
            match def {
                Definition::Import(ref filename) if filename == "constants_en.txt" => {
                    resolved.extend(parser::parse_definitions(constants));
                }
                _ => resolved.push(def),
            }
        }

        for def in &resolved {
            if let Definition::Prefix(p) = def {
                self.add_prefix(p);
            }
        }
        self.rebuild_sorted_prefixes();

        let mut unit_defs = Vec::new();
        let mut alias_defs = Vec::new();
        for def in &resolved {
            match def {
                Definition::Unit(u) => {
                    unit_defs.push(u.clone());
                }
                Definition::Dimension(d) => {
                    self.dimensions.insert(d.name.clone(), d.relation.clone());
                }
                Definition::Alias(a) => {
                    alias_defs.push(a.clone());
                }
                _ => {}
            }
        }
        self.raw_unit_defs = unit_defs.clone();
        self.resolve_all(unit_defs);
        self.promote_kilogram();

        for alias_def in &alias_defs {
            if let Some(canonical) = self.name_map.get(&alias_def.name).cloned() {
                for alias in &alias_def.aliases {
                    self.register_name(alias, &canonical);
                }
            }
        }
    }

    fn resolve_all(&mut self, mut remaining: Vec<UnitDef>) {
        // Every continuing pass removes at least one unresolved definition.
        let max_passes = remaining.len();
        for _ in 0..max_passes {
            if remaining.is_empty() {
                break;
            }
            let previous = remaining.len();
            let unresolved = self.resolve_pass(remaining);
            if unresolved.len() == previous {
                break;
            }
            remaining = unresolved;
        }
    }

    fn resolve_pass(&mut self, definitions: Vec<UnitDef>) -> Vec<UnitDef> {
        let mut unresolved = Vec::new();
        for def in definitions {
            let result = self.try_add_unit(&def);
            if result.is_err() {
                unresolved.push(def);
            }
        }
        unresolved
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
        let Some(kilo) = self.prefixes.get("kilo") else {
            return;
        };
        if !self.units.contains_key("gram") {
            return;
        }

        for entry in self.units.values_mut() {
            entry.promote_gram(kilo.factor);
        }

        let kg_key = "kilogram";
        if !self.name_map.contains_key(kg_key) {
            self.name_map.insert(kg_key.to_string(), kg_key.to_string());
            self.name_map
                .insert("kilograms".to_string(), kg_key.to_string());
            self.name_map.insert("kg".to_string(), kg_key.to_string());
        }

        self.unit_info_cache.clear();
        self.unit_expr_cache.clear();
    }

    fn register_name(&mut self, name: &str, canonical: &str) {
        self.name_map
            .insert(name.to_string(), canonical.to_string());
        // A prefix followed by 's' already names a time unit, e.g. μs.
        // Generated plurals must also respect earlier explicit definitions.
        if !self.prefix_map.contains_key(name) {
            let plural = format!("{}s", name);
            self.name_map
                .entry(plural)
                .or_insert_with(|| canonical.to_string());
        }
    }

    fn register_unit(&mut self, entry: UnitEntry) {
        let canonical = entry.name.clone();
        self.register_name(&canonical, &canonical);
        if let Some(ref sym) = entry.symbol {
            self.name_map.insert(sym.clone(), canonical.clone());
        }
        for alias in &entry.aliases {
            self.register_name(alias, &canonical);
        }
        self.units.insert(canonical, entry);
    }

    /// Resolve a relation string like "1e-10 * meter", "60 * second",
    /// "kilogram * meter / second ** 2", "[mass] * [length] / [time] ** 2",
    /// or just "micrometer" into (factor, root_units, dimensionality).
    fn resolve_relation(&self, raw: &str) -> PintResult<(f64, UnitsContainer, UnitsContainer)> {
        let relation = raw.trim();

        // Special case: empty relation = dimensionless
        if relation.is_empty() || relation == "[]" {
            return Ok((1.0, UnitsContainer::new(), UnitsContainer::new()));
        }

        // Tokenize the relation into numbers, unit references, and operators
        let chars = checked_characters(relation)?;
        let tokens = checked_tokens(&chars)?;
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
                    let (next, end) = number_step(tokens, i, *n, pending_op, factor);
                    factor = next;
                    i = end;
                }
                RelToken::UnitRef(name) => {
                    let (power, end) = power_after(tokens, i);
                    i = end;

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
                    let start = i + 1;
                    let j = closing_position(tokens, start);
                    let sub_tokens = &tokens[start..j];
                    let (sf, sru, sdim) = self.eval_relation_tokens(sub_tokens)?;

                    let (power, end) = power_after(tokens, j);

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
                    i = end;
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
        self.sorted_prefixes
            .iter()
            .find_map(|(prefix, factor)| self.prefix_candidate(name, prefix, *factor))
    }

    #[inline]
    fn prefix_candidate(&self, name: &str, prefix: &str, factor: f64) -> Option<(f64, String)> {
        let remainder = name.strip_prefix(prefix)?;
        if remainder.is_empty() {
            return None;
        }
        let canonical = self.name_map.get(remainder)?;
        if self.units.contains_key(canonical) {
            return Some((factor, canonical.clone()));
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
    pub fn parse_unit_expr(&mut self, raw: &str) -> PintResult<UnitsContainer> {
        let expr = raw.trim();
        if expr.is_empty() || expr == "dimensionless" {
            return Ok(UnitsContainer::new());
        }

        if let Some(cached) = self.unit_expr_cache.get(expr) {
            return Ok(cached.clone());
        }

        let chars = checked_characters(expr)?;
        let tokens = checked_tokens(&chars)?;
        let result = self.eval_unit_expr_tokens(&tokens)?;

        if self.unit_expr_cache.len() < UNIT_CACHE_MAX {
            self.unit_expr_cache
                .insert(expr.to_string(), result.clone());
        }

        Ok(result)
    }

    fn eval_unit_expr_tokens(&self, tokens: &[RelToken]) -> PintResult<UnitsContainer> {
        let (factor, units) = self.eval_unit_product(tokens)?;
        if factor != 1.0 {
            return Err(Box::new(PintError::DefinitionSyntaxError {
                message: "Unit expression cannot have a scaling factor".to_string(),
            }));
        }
        Ok(units)
    }

    // Only the outermost product must have coefficient one. A group's
    // coefficient can cancel against another factor outside the group.
    fn eval_unit_product(&self, tokens: &[RelToken]) -> PintResult<(f64, UnitsContainer)> {
        let mut factor = 1.0_f64;
        let mut result = UnitsContainer::new();
        let mut pending_op = RelOp::Mul;

        let mut i = 0;
        while i < tokens.len() {
            match &tokens[i] {
                RelToken::Number(n) => {
                    let (next, end) = number_step(tokens, i, *n, pending_op, factor);
                    factor = next;
                    i = end;
                }
                RelToken::UnitRef(name) => {
                    let canonical = self.resolve_to_canonical(name)?;
                    let (power, end) = power_after(tokens, i);
                    i = end;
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
                    let start = i + 1;
                    let j = closing_position(tokens, start);
                    let (coefficient, group) = self.eval_unit_product(&tokens[start..j])?;
                    let (power, end) = power_after(tokens, j);
                    let sub = group.pow(power);
                    match pending_op {
                        RelOp::Mul => {
                            if coefficient != 1.0 {
                                factor *= coefficient.powf(power);
                            }
                            result = &result * &sub;
                        }
                        RelOp::Div => {
                            if coefficient != 1.0 {
                                factor /= coefficient.powf(power);
                            }
                            result = &result / &sub;
                        }
                        _ => {}
                    }
                    i = end;
                }
                RelToken::RParen => {}
            }
            i += 1;
        }

        Ok((factor, result))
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
        if let Some(name) = units.single_name() {
            return self.get_unit_dimensionality(name);
        }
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
        if let Some(name) = units.single_name() {
            return self.get_unit_root_units(name);
        }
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
        let Some((name, &exp)) = units.iter().next() else {
            return false;
        };
        exp == 1.0
            && self
                .name_map
                .get(name)
                .is_some_and(|c| c.starts_with("delta_"))
    }

    /// The `delta_<name>` unit container for a single offset/log unit, if such a
    /// delta unit is registered (e.g. degC -> delta_degree_Celsius).
    fn delta_units_of(&self, units: &UnitsContainer) -> Option<UnitsContainer> {
        if units.len() != 1 {
            return None;
        }
        let (name, &exp) = units.iter().next()?;
        if exp != 1.0 {
            return None;
        }
        let canonical = self.name_map.get(name)?;
        let delta_name = format!("delta_{}", canonical);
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

    /// Convert a value from src units to dst units.
    #[inline]
    pub fn convert(
        &mut self,
        value: f64,
        src: &UnitsContainer,
        dst: &UnitsContainer,
    ) -> PintResult<f64> {
        let conversion = self.prepare_conversion(src, dst)?;
        Ok(conversion.apply(value))
    }

    /// Resolve units once per batch. Definition changes take effect on the next call.
    #[inline]
    pub(crate) fn prepare_conversion(
        &mut self,
        src: &UnitsContainer,
        dst: &UnitsContainer,
    ) -> PintResult<Conversion> {
        let src_special = self.is_non_multiplicative(src);
        let dst_special = self.is_non_multiplicative(dst);
        if !src_special && !dst_special {
            let factor = self.get_conversion_factor(src, dst)?;
            return Ok(Conversion::Multiplicative(factor));
        }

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
        let src_scale = self.conversion_scale(src, src_special)?;
        let dst_scale = self.conversion_scale(dst, dst_special)?;
        Ok(Conversion::ViaRoot {
            src: src_scale,
            dst: dst_scale,
        })
    }

    /// Evaluate the reference magnitude without allocating a root-unit map.
    pub(crate) fn reference_value(
        &mut self,
        value: f64,
        units: &UnitsContainer,
    ) -> PintResult<f64> {
        let special = self.is_non_multiplicative(units);
        let src = self.conversion_scale(units, special)?;
        let conversion = Conversion::ViaRoot {
            src,
            dst: Scale::Linear(1.0),
        };
        Ok(conversion.apply(value))
    }

    fn conversion_scale(&mut self, units: &UnitsContainer, special: bool) -> PintResult<Scale> {
        if !special {
            let factor = self.get_root_factor(units)?;
            return Ok(Scale::Linear(factor));
        }
        // An offset or logarithm applies to the whole quantity. It has no
        // unambiguous meaning inside a product or raised to another power.
        match units.iter().next() {
            Some((name, exp)) if units.len() == 1 && *exp == 1.0 => {
                let factor = self.get_unit_factor(name)?;
                match self.get_unit_log(name) {
                    Some((base, multiplier)) => Ok(Scale::Logarithmic(factor, base, multiplier)),
                    None => Ok(Scale::Affine(factor, self.get_unit_offset(name))),
                }
            }
            _ => Err(Box::new(PintError::OffsetUnitCalculusError {
                src_units: units.to_string(),
                dst_units: "root units".to_string(),
            })),
        }
    }

    #[inline]
    pub fn has_offset_units(&self, units: &UnitsContainer) -> bool {
        units.iter().any(|(name, _)| self.is_offset_unit(name))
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
        let matched = self.sorted_prefixes.iter().find_map(|(prefix, factor)| {
            self.prefix_candidate(name, prefix, *factor)
                .map(|(_, base)| (prefix, base))
        });
        if let Some((prefix, base)) = matched {
            let prefix_name = self.prefix_map.get(prefix).unwrap_or(prefix);
            return vec![(prefix_name.clone(), base, "".to_string())];
        }
        vec![]
    }

    /// Suggest a spelling only. A direct definition can override an SI prefix.
    pub(crate) fn compact_candidate(&self, value: f64, units: &UnitsContainer) -> Option<String> {
        let scales = si_scales();
        let name = units.single_name()?;
        let magnitude = value.abs();
        if magnitude == 0.0 || (1.0..1000.0).contains(&magnitude) {
            return None;
        }
        // Kilogram is promoted to a root unit, but its SI prefixes apply to gram.
        let (scaled, base) = if name == "kilogram" {
            (magnitude * 1000.0, "gram".to_string())
        } else if self.units.contains_key(name) {
            (magnitude, name.to_string())
        } else {
            let (factor, base) = self.try_strip_prefix(name)?;
            (magnitude * factor, base)
        };
        let (prefix, _) = scales
            .iter()
            .rev()
            .find(|(_, scale)| (1.0..1000.0).contains(&(scaled / scale)))?;
        Some(format!("{}{}", prefix, base))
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
        units.format_with(|name| self.get_display_name(name, compact))
    }
}

// --- Relation tokenizer ---

#[inline]
fn si_scales() -> &'static [(&'static str, f64)] {
    &[
        ("quecto", 1e-30),
        ("ronto", 1e-27),
        ("yocto", 1e-24),
        ("zepto", 1e-21),
        ("atto", 1e-18),
        ("femto", 1e-15),
        ("pico", 1e-12),
        ("nano", 1e-9),
        ("micro", 1e-6),
        ("milli", 1e-3),
        ("centi", 1e-2),
        ("deci", 1e-1),
        ("", 1.0),
        ("deca", 1e1),
        ("hecto", 1e2),
        ("kilo", 1e3),
        ("mega", 1e6),
        ("giga", 1e9),
        ("tera", 1e12),
        ("peta", 1e15),
        ("exa", 1e18),
        ("zetta", 1e21),
        ("yotta", 1e24),
        ("ronna", 1e27),
        ("quetta", 1e30),
    ]
}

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

// Both evaluators assume every opening delimiter has a matching close.
// Check this while materializing the character buffer the scanner already needs.
fn checked_characters(s: &str) -> PintResult<Vec<char>> {
    let mut chars = Vec::with_capacity(s.len());
    let mut depth = 0usize;
    for c in s.chars() {
        if c == '(' {
            depth += 1;
        }
        if c == ')' {
            if depth == 0 {
                return Err(Box::new(PintError::DefinitionSyntaxError {
                    message: "Unexpected ')' in unit expression".to_string(),
                }));
            }
            depth -= 1;
        }
        chars.push(c);
    }
    if depth != 0 {
        return Err(Box::new(PintError::DefinitionSyntaxError {
            message: "Missing ')' in unit expression".to_string(),
        }));
    }
    Ok(chars)
}

fn checked_tokens(chars: &[char]) -> PintResult<Vec<RelToken>> {
    tokenize_relation(chars).ok_or_else(|| {
        Box::new(PintError::DefinitionSyntaxError {
            message: "Invalid numeric factor or exponent in unit expression".to_string(),
        })
    })
}

#[inline]
fn read_coefficient(chars: &[char], start: usize) -> Option<(f64, usize)> {
    let mut i = start;
    while i < chars.len() && (chars[i] == ' ' || chars[i] == '\t') {
        i += 1;
    }
    if i == chars.len() {
        return None;
    }
    let negative = chars[i] == '-';
    if negative || chars[i] == '+' {
        i += 1;
    }
    let (value, end) = parser::read_number(chars, i)?;
    Some((if negative { -value } else { value }, end))
}

fn tokenize_relation(chars: &[char]) -> Option<Vec<RelToken>> {
    let mut tokens = Vec::new();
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
            '*' | '^' => {
                let mut start = i + 1;
                if chars[i] == '*' {
                    if start == chars.len() || chars[start] != '*' {
                        tokens.push(RelToken::Op(RelOp::Mul));
                        i += 1;
                        continue;
                    }
                    start += 1;
                }
                // A power operator and its operand are consumed together by both evaluators.
                let (power, end) = read_coefficient(chars, start)?;
                tokens.push(RelToken::Op(RelOp::Pow));
                tokens.push(RelToken::Number(power));
                i = end;
            }
            '/' => {
                tokens.push(RelToken::Op(RelOp::Div));
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' || c == '-' => {
                if c == '-'
                    && !tokens.is_empty()
                    && !matches!(
                        tokens.last(),
                        Some(RelToken::Op(_)) | Some(RelToken::LParen)
                    )
                {
                    tokens.push(RelToken::Op(RelOp::Mul));
                    i += 1;
                    continue;
                }
                let (value, end) = read_coefficient(chars, i)?;
                tokens.push(RelToken::Number(value));
                i = end;
            }
            _ => {
                let start = i;
                while i < chars.len() && !is_rel_separator(chars[i]) {
                    i += 1;
                }
                let raw: String = chars[start..i].iter().collect();
                let name = raw.trim().to_string();
                if !name.is_empty() {
                    tokens.push(RelToken::UnitRef(name));
                }
            }
        }
    }

    Some(tokens)
}

#[inline]
fn power_after(tokens: &[RelToken], pos: usize) -> (f64, usize) {
    if pos + 2 < tokens.len() {
        if let RelToken::Op(RelOp::Pow) = &tokens[pos + 1] {
            if let RelToken::Number(exp) = &tokens[pos + 2] {
                return (*exp, pos + 2);
            }
        }
    }
    (1.0, pos)
}

#[inline]
fn number_step(tokens: &[RelToken], pos: usize, n: f64, op: RelOp, factor: f64) -> (f64, usize) {
    let (power, end) = power_after(tokens, pos);
    let value = if pos == end { n } else { n.powf(power) };
    let next = match op {
        RelOp::Mul => factor * value,
        RelOp::Div => factor / value,
        RelOp::Pow => factor.powf(value),
    };
    (next, end)
}

// The delimiter check guarantees that this suffix contains the matching close.
#[inline]
fn closing_position(tokens: &[RelToken], start: usize) -> usize {
    let mut depth = 1usize;
    let mut pos = start;
    for token in &tokens[start..] {
        match token {
            RelToken::LParen => depth += 1,
            RelToken::RParen => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            break;
        }
        pos += 1;
    }
    pos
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

#[cfg(test)]
#[path = "../tests/native/registry.rs"]
mod registry_tests;
