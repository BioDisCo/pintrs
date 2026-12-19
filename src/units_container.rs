use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Div, Mul};

use indexmap::IndexMap;

#[inline]
fn display_power(exponent: f64) -> Option<f64> {
    let power = exponent.abs();
    if power == 1.0 {
        None
    } else {
        Some(power)
    }
}

/// Unit strings are also parsed as conversion targets, so powers must round-trip.
fn format_unit_power(name: String, exponent: f64) -> String {
    match display_power(exponent) {
        Some(power) => format!("{} ** {}", name, power),
        None => name,
    }
}

fn format_product(pos: &[String], neg: &[String]) -> String {
    if neg.is_empty() {
        pos.join(" * ")
    } else if pos.is_empty() {
        format!("1 / {}", neg.join(" / "))
    } else {
        format!("{} / {}", pos.join(" * "), neg.join(" / "))
    }
}

/// Stores the product of unit names and their exponents.
/// e.g. {"meter": 1, "second": -2} represents m/s^2
#[derive(Clone, Debug)]
pub struct UnitsContainer {
    inner: IndexMap<String, f64>,
}

impl UnitsContainer {
    /// Keep a division before each denominator so left-to-right parsing preserves its sign.
    pub(crate) fn format_with(&self, name: impl Fn(&str) -> String) -> String {
        if self.inner.is_empty() {
            return "dimensionless".to_string();
        }

        let mut pos: Vec<_> = self.inner.iter().filter(|(_, &v)| v > 0.0).collect();
        let mut neg: Vec<_> = self.inner.iter().filter(|(_, &v)| v < 0.0).collect();
        pos.sort_by(|a, b| a.0.cmp(b.0));
        neg.sort_by(|a, b| a.0.cmp(b.0));

        let label = |(k, &v): &(&String, &f64)| format_unit_power(name(k), v);
        let pos_str: Vec<_> = pos.iter().map(label).collect();
        let neg_str: Vec<_> = neg.iter().map(label).collect();
        format_product(&pos_str, &neg_str)
    }

    #[inline]
    pub fn new() -> Self {
        Self {
            inner: IndexMap::new(),
        }
    }

    pub fn from_map(map: IndexMap<String, f64>) -> Self {
        let mut uc = Self {
            inner: IndexMap::new(),
        };
        for (k, v) in map {
            if v != 0.0 {
                uc.inner.insert(k, v);
            }
        }
        uc
    }

    #[inline]
    pub fn from_single(name: String, exp: f64) -> Self {
        let mut inner = IndexMap::new();
        if exp != 0.0 {
            inner.insert(name, exp);
        }
        Self { inner }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[inline]
    pub fn get(&self, key: &str) -> f64 {
        self.inner.get(key).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&String, &f64)> {
        self.inner.iter()
    }

    /// Use a deterministic multiplication order for compound quantity keys.
    pub(crate) fn ordered(&self) -> Self {
        let mut inner = self.inner.clone();
        inner.sort_keys();
        Self { inner }
    }

    /// Identify an unpowered singleton whose cached entry can be used directly.
    #[inline]
    pub(crate) fn single_name(&self) -> Option<&str> {
        if self.len() != 1 {
            return None;
        }
        let (name, &exp) = self.iter().next()?;
        if exp == 1.0 {
            Some(name.as_str())
        } else {
            None
        }
    }

    #[inline]
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.inner.keys()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    pub fn contains(&self, key: &str) -> bool {
        self.inner.contains_key(key)
    }

    /// Add an exponent to an existing key, or insert if not present.
    /// Removes the key if the resulting exponent is zero.
    pub fn add(&self, key: &str, value: f64) -> Self {
        let mut new = self.clone();
        let current = new.inner.get(key).copied().unwrap_or(0.0);
        let result = current + value;
        if result == 0.0 {
            new.inner.shift_remove(key);
        } else {
            new.inner.insert(key.to_string(), result);
        }
        new
    }

    pub fn rename(&self, old: &str, new_name: &str) -> Self {
        let mut result = self.clone();
        if let Some(val) = result.inner.shift_remove(old) {
            result.inner.insert(new_name.to_string(), val);
        }
        result
    }

    pub fn inner_map(&self) -> &IndexMap<String, f64> {
        &self.inner
    }
}

impl Default for UnitsContainer {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for UnitsContainer {
    fn eq(&self, other: &Self) -> bool {
        // Hash uses the complete exponent word. Approximate equality is neither
        // transitive nor consistent with that key, even for finite exponents.
        self.inner.len() == other.inner.len()
            && self.inner.iter().all(|(k, v)| {
                other
                    .inner
                    .get(k)
                    .is_some_and(|ov| v.to_bits() == ov.to_bits())
            })
    }
}

impl Eq for UnitsContainer {}

impl Hash for UnitsContainer {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let mut pairs: Vec<_> = self.inner.iter().collect();
        pairs.sort_by(|a, b| a.0.cmp(b.0));
        for (k, v) in pairs {
            k.hash(state);
            v.to_bits().hash(state);
        }
    }
}

impl Mul for &UnitsContainer {
    type Output = UnitsContainer;

    fn mul(self, rhs: Self) -> UnitsContainer {
        let mut result = self.inner.clone();
        for (k, v) in &rhs.inner {
            let entry = result.entry(k.clone()).or_insert(0.0);
            *entry += v;
            if *entry == 0.0 {
                result.shift_remove(k);
            }
        }
        UnitsContainer { inner: result }
    }
}

impl Div for &UnitsContainer {
    type Output = UnitsContainer;

    fn div(self, rhs: Self) -> UnitsContainer {
        let mut result = self.inner.clone();
        for (k, v) in &rhs.inner {
            let entry = result.entry(k.clone()).or_insert(0.0);
            *entry -= v;
            if *entry == 0.0 {
                result.shift_remove(k);
            }
        }
        UnitsContainer { inner: result }
    }
}

impl UnitsContainer {
    /// Raise all exponents to a power
    pub fn pow(&self, power: f64) -> Self {
        let mut inner = IndexMap::new();
        for (k, v) in &self.inner {
            let new_exp = v * power;
            if new_exp != 0.0 {
                inner.insert(k.clone(), new_exp);
            }
        }
        Self { inner }
    }

    /// Invert: negate all exponents
    pub fn inv(&self) -> Self {
        self.pow(-1.0)
    }
}

impl fmt::Display for UnitsContainer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_with(|k| k.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mul_div() {
        let a = UnitsContainer::from_single("meter".into(), 1.0);
        let b = UnitsContainer::from_single("second".into(), 1.0);
        let result = &a * &b;
        assert_eq!(result.get("meter"), 1.0);
        assert_eq!(result.get("second"), 1.0);

        let result = &a / &b;
        assert_eq!(result.get("meter"), 1.0);
        assert_eq!(result.get("second"), -1.0);
    }

    #[test]
    fn test_cancellation() {
        let a = UnitsContainer::from_single("meter".into(), 1.0);
        let b = UnitsContainer::from_single("meter".into(), 1.0);
        let result = &a / &b;
        assert!(result.is_empty());
    }

    #[test]
    fn test_display() {
        let uc = UnitsContainer::from_single("meter".into(), 1.0);
        assert_eq!(uc.to_string(), "meter");
    }
}

#[cfg(test)]
#[path = "../tests/native/units.rs"]
mod units_tests;
