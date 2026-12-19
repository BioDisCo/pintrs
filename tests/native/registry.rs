use super::{PintError, PintResult, UnitRegistry};
use crate::definition::Definition;
use crate::parser::parse_definitions;
use crate::units_container::UnitsContainer;

fn close(actual: f64, expected: f64) {
    let tol = 2e-12 * expected.abs().max(1.0);
    assert!((actual - expected).abs() <= tol, "{actual} != {expected}");
}

fn registry_with_log_temperature() -> PintResult<UnitRegistry> {
    let mut reg = UnitRegistry::new()?;
    let definitions = parse_definitions("log_kelvin = 2 * kelvin; logbase: 2; logfactor: 3");
    let [Definition::Unit(def)] = definitions.as_slice() else {
        panic!("missing definition")
    };
    reg.define_unit(def)?;
    Ok(reg)
}

#[test]
fn all_temperature_scales_preserve_physical_values() -> PintResult<()> {
    let mut r = registry_with_log_temperature()?;
    for kelvin in [2.0_f64, 4.0, 273.15, 373.15, 800.0] {
        let cases = [
            ("K", kelvin),
            ("degC", kelvin - 273.15),
            ("degF", (kelvin - 273.15) * 1.8 + 32.0),
            ("log_kelvin", 3.0 * (kelvin / 2.0).log2()),
            ("kelvin * m / cm", kelvin / 100.0),
        ];
        for (src, x) in cases {
            for (dst, y) in cases {
                let from = r.parse_unit_expr(src)?;
                let to = r.parse_unit_expr(dst)?;
                close(r.convert(x, &from, &to)?, y);
            }
        }
    }
    Ok(())
}

#[test]
fn extreme_log_readings_change_reference_without_linear_overflow() -> PintResult<()> {
    let mut r = UnitRegistry::new()?;
    let a = r.parse_unit_expr("dBm")?;
    let b = r.parse_unit_expr("dBW")?;
    for value in [-4000.0, 0.0, 30.0, 4000.0] {
        let converted = r.convert(value, &a, &b)?;
        close(converted, value - 30.0);
        close(r.convert(converted, &b, &a)?, value);
    }
    Ok(())
}

#[test]
fn invalid_special_products_are_rejected_on_either_side() -> PintResult<()> {
    let mut r = UnitRegistry::new()?;
    for (a, b) in [("degC ** 2", "K ** 2"), ("dBm / meter", "W / meter")] {
        let from = r.parse_unit_expr(a)?;
        let to = r.parse_unit_expr(b)?;
        for (u, v) in [(&from, &to), (&to, &from)] {
            let error = r.convert(1.0, u, v).expect_err("ambiguous scale");
            assert!(matches!(*error, PintError::OffsetUnitCalculusError { .. }));
        }
    }
    Ok(())
}

#[test]
fn dimension_mismatch_precedes_special_unit_errors() -> PintResult<()> {
    let mut r = UnitRegistry::new()?;
    let a = r.parse_unit_expr("degC ** 2")?;
    let b = r.parse_unit_expr("s")?;
    let err = r.convert(0.0, &a, &b).expect_err("different dimensions");
    assert!(matches!(*err, PintError::DimensionalityError { .. }));
    Ok(())
}

#[test]
fn plan_can_be_reused_for_an_entire_batch() -> PintResult<()> {
    let mut r = UnitRegistry::new()?;
    for (a, b) in [("m/s", "km/h"), ("degF", "degC"), ("dBm", "mW")] {
        let u = r.parse_unit_expr(a)?;
        let v = r.parse_unit_expr(b)?;
        let plan = r.prepare_conversion(&u, &v)?;
        for x in [-9.0, -0.0, 0.0, 1.25, 30.0, 100.5] {
            let result = plan.apply(x);
            close(result, r.convert(x, &u, &v)?);
            close(r.convert(result, &v, &u)?, x);
        }
    }
    Ok(())
}

#[test]
fn mixed_temperature_difference_and_delta_addition_are_inverses() -> PintResult<()> {
    let mut r = UnitRegistry::new()?;
    let c = r.parse_unit_expr("degC")?;
    let f = r.parse_unit_expr("degF")?;
    let (step, delta) = r.offset_log_add_sub(&c, 20.0, &f, 50.0, true)?;
    close(step, 10.0);
    assert_eq!(delta, r.parse_unit_expr("delta_degC")?);
    let (v, unit) = r.offset_log_add_sub(&f, 50.0, &delta, step, false)?;
    close(v, 68.0);
    assert_eq!(unit, f);
    assert!(r.offset_log_add_sub(&c, 20.0, &f, 50.0, false).is_err());
    Ok(())
}

#[test]
fn dimensions_do_not_round_neighboring_exponents_together() -> PintResult<()> {
    let mut r = UnitRegistry::new()?;
    let a = UnitsContainer::from_single("meter".into(), 0.5);
    let b = UnitsContainer::from_single("meter".into(), f64::from_bits(0.5_f64.to_bits() + 1));
    let err = r.convert(1.0, &a, &b).expect_err("distinct exponents");
    assert!(matches!(*err, PintError::DimensionalityError { .. }));
    Ok(())
}

#[test]
fn root_factor_and_root_dimensions_agree_for_compound_units() -> PintResult<()> {
    let mut reg = UnitRegistry::new()?;
    let u = reg.parse_unit_expr("km ** 2 / hour")?;
    let (factor, root) = reg.get_root_units(&u)?;
    close(factor, 1e6 / 3600.0);
    assert_eq!(reg.get_dimensionality(&root)?, reg.get_dimensionality(&u)?);
    let (next_factor, next_root) = reg.get_root_units(&root)?;
    close(next_factor, 1.0);
    assert_eq!(root, next_root);
    Ok(())
}

#[test]
fn cache_saturation_does_not_change_results() -> PintResult<()> {
    let mut r = UnitRegistry::new()?;
    for n in 1..=550 {
        let u = r.parse_unit_expr(&format!("meter ** {n}"))?;
        assert_eq!(u.get("meter"), f64::from(n));
    }
    let snapshot = r.unit_expr_cache.clone();
    assert!(r.parse_unit_expr("test_missing_name").is_err());
    assert_eq!(r.unit_expr_cache, snapshot);
    assert_eq!(r.parse_unit_expr("meter ** 548")?.get("meter"), 548.0);
    Ok(())
}

#[test]
fn runtime_prefix_definition_invalidates_old_lookups() -> PintResult<()> {
    let mut r = UnitRegistry::new()?;
    let definitions = parse_definitions("testprefix- = 123 = testprefixshort-");
    let [Definition::Prefix(p)] = definitions.as_slice() else {
        panic!("prefix")
    };
    assert!(r.parse_unit_expr("testprefixmeter").is_err());
    let m = r.parse_unit_expr("m")?;
    r.get_dimensionality(&m)?;
    r.define_prefix(p);
    assert!(r.unit_expr_cache.is_empty() && r.unit_info_cache.is_empty());
    let scaled = r.parse_unit_expr("testprefixshortmeter")?;
    close(r.convert(1.0, &scaled, &m)?, 123.0);
    Ok(())
}

#[test]
fn formatting_round_trips_compound_and_fractional_powers() -> PintResult<()> {
    let mut r = UnitRegistry::new()?;
    for text in [
        "kg / m / s",
        "1 / m / s",
        "cm ** 0.5",
        "m ** 1.0000000000000002",
    ] {
        let u = r.parse_unit_expr(text)?;
        let long = r.format_units(&u);
        let short = r.format_units_compact(&u);
        assert_eq!(r.parse_unit_expr(&long)?, u, "{long}");
        assert_eq!(r.parse_unit_expr(&short)?, u, "{short}");
    }
    Ok(())
}

#[test]
fn display_round_trips_every_denominator_factor() -> PintResult<()> {
    let mut r = UnitRegistry::new()?;
    for expression in ["kg / m / s", "1 / m / s", "kg * A / m / s ** 2 / mol"] {
        let units = r.parse_unit_expr(expression)?;
        let text = units.to_string();
        assert_eq!(text, r.format_units(&units));
        assert_eq!(r.parse_unit_expr(&text)?, units);
        assert_eq!(r.parse_unit_expr(&r.format_units_compact(&units))?, units);
    }
    Ok(())
}

#[path = "conversions.rs"]
mod conversions;

#[path = "prefixes.rs"]
mod prefixes;

#[test]
fn startup_resolves_reverse_chains_and_stops_at_cycles() -> PintResult<()> {
    let mut registry = UnitRegistry::new()?;
    let mut text = String::new();
    for index in 0..32 {
        text.push_str(&format!("step{index} = step{}\n", index + 1));
    }
    text.push_str("step32 = 2 * meter\ncycle_a = cycle_b\ncycle_b = cycle_a");
    registry.initialize(&text, "");
    let start = registry.parse_unit_expr("step0")?;
    let meter = registry.parse_unit_expr("meter")?;
    close(registry.convert(1.0, &start, &meter)?, 2.0);
    assert!(!registry.is_known_unit("cycle_a"));
    assert!(!registry.is_known_unit("cycle_b"));
    Ok(())
}
