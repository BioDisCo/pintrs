use std::collections::{hash_map::DefaultHasher, HashSet};
use std::hash::{Hash, Hasher};

use super::UnitsContainer;

fn hash(units: &UnitsContainer) -> u64 {
    let mut hasher = DefaultHasher::new();
    units.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn adjacent_exponents_are_distinct_keys() {
    let a = UnitsContainer::from_single("m".into(), 0.5);
    let b = UnitsContainer::from_single("m".into(), f64::from_bits(0.5_f64.to_bits() + 1));
    assert_ne!(a, b);
    assert_eq!(HashSet::from([a, b]).len(), 2);
}

#[test]
fn nan_keys_obey_reflexivity_and_retain_payloads() {
    let nan = f64::NAN.to_bits();
    let a = UnitsContainer::from_single("x".into(), f64::from_bits(nan));
    let b = UnitsContainer::from_single("x".into(), f64::from_bits(nan + 1));
    assert_eq!(a, a.clone());
    assert_ne!(a, b);
    assert!(HashSet::from([a.clone()]).contains(&a));
}

#[test]
fn permutations_have_equal_hashes_and_identical_displays() {
    let units = [("m", 1.0), ("s", -2.0), ("kg", 1.0)];
    let build = |order: [usize; 3]| {
        order.into_iter().fold(UnitsContainer::new(), |u, index| {
            let (k, v) = units[index];
            u.add(k, v)
        })
    };
    let a = build([0, 1, 2]);
    for order in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        let b = build(order);
        assert_eq!(a, b);
        assert_eq!(hash(&a), hash(&b));
        assert_eq!(a.to_string(), b.to_string());
    }
}

#[test]
fn zero_has_no_stored_exponent_even_with_a_sign() {
    for z in [0.0, -0.0] {
        assert!(UnitsContainer::from_single("m".into(), z).is_empty());
        assert!(UnitsContainer::new().add("m", z).is_empty());
        assert!(UnitsContainer::from_single("m".into(), 1.5)
            .pow(z)
            .is_empty());
    }
}

#[test]
fn multiplying_then_dividing_preserves_dyadic_exponents() {
    for n in -12..=12 {
        for m in -12..=12 {
            let x = UnitsContainer::new()
                .add("m", f64::from(n) / 4.0)
                .add("kg", 1.0);
            let y = UnitsContainer::new()
                .add("m", f64::from(m) / 4.0)
                .add("s", -1.0);
            assert_eq!(&(&x * &y) / &y, x);
            assert_eq!(&x * &y.inv(), &x / &y);
            assert_eq!((&x * &y).pow(2.0), &x.pow(2.0) * &y.pow(2.0));
            assert!((&x * &x.inv()).is_empty());
        }
    }
}

#[test]
fn display_retains_near_integral_powers() {
    for x in [1.0 - f64::EPSILON / 2.0, 1.0 + f64::EPSILON, 2.0 + 1e-12] {
        let u = UnitsContainer::from_single("meter".into(), x);
        assert_eq!(u.to_string(), format!("meter ** {x}"));
        assert_eq!(u.inv().to_string(), format!("1 / meter ** {x}"));
    }
}
