//! Exercise the Python slots installed by PyO3, including argument decoding and boxing.

use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError, PyZeroDivisionError};

use super::*;

type Object<'py> = Bound<'py, PyAny>;
type TestResult = PyResult<()>;

fn in_registry(test: impl for<'py> FnOnce(&Object<'py>) -> TestResult) -> TestResult {
    with_python(|py| {
        let reg = Bound::new(py, PyUnitRegistry::new(py, None)?)?;
        test(reg.as_any())
    })
}

fn q<'py>(r: &Object<'py>, value: f64, units: &str) -> PyResult<Object<'py>> {
    r.call_method1("_f64_quantity", (value, units))
}

fn unit<'py>(r: &Object<'py>, units: &str) -> PyResult<Object<'py>> {
    r.call_method1("Unit", (units,))
}

#[track_caller]
fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1e-12),
        "expected {expected}, observed {actual}"
    );
}

#[track_caller]
fn reading(result: &Object<'_>, units: &str, expected: f64) -> TestResult {
    near(result.call_method1("m_as", (units,))?.extract()?, expected);
    Ok(())
}

#[derive(Clone, Copy)]
struct Scale {
    source: &'static str,
    base: &'static str,
    factor: f64,
}

fn constructors(r: &Object<'_>, s: Scale) -> TestResult {
    let v = -3.25;
    let a = q(r, v, s.source)?;
    for method in ["parse_expression", "_scalar_quantity"] {
        let b = r.call_method1(method, (format!("{v} {}", s.source),))?;
        assert!(a.eq(&b)?);
    }
    let b = r.call_method1("_scalar_quantity", (&a, s.base))?;
    near(b.getattr("m")?.extract()?, v * s.factor);
    assert!(r.call_method1("_scalar_quantity", (&a,))?.eq(&a)?);
    assert!(r.call_method1("_scalar_quantity", (v, s.source))?.eq(&a)?);
    assert!(a.getattr("_registry")?.is(r));
    Ok(())
}

fn arguments(r: &Object<'_>, s: Scale) -> TestResult {
    let a = q(r, 5., s.source)?;
    let base = unit(r, s.base)?;
    let b = q(r, 7., s.base)?;
    for dest in [&base, &b] {
        let out = a.call_method1("to", (dest,))?;
        assert!(out.getattr("units")?.eq(&base)?);
        near(out.getattr("magnitude")?.extract()?, 5. * s.factor);
        near(a.call_method1("m_as", (dest,))?.extract()?, 5. * s.factor);
    }
    a.call_method1("ito", (&base,))?;
    assert!(a.getattr("u")?.eq(&base)?);
    near(a.getattr("m")?.extract()?, 5. * s.factor);
    Ok(())
}

fn root_conversions(r: &Object<'_>, s: Scale) -> TestResult {
    let a = q(r, 2., s.source)?;
    for method in ["base_units", "root_units", "reduced_units", "unprefixed"] {
        let b = a.call_method0(format!("to_{method}").as_str())?;
        near(b.getattr("m")?.extract()?, 2. * s.factor);
        let c = a.call_method0("__copy__")?;
        c.call_method0(format!("ito_{method}").as_str())?;
        assert!(c.getattr("units")?.eq(b.getattr("units")?)?);
        near(c.getattr("m")?.extract()?, 2. * s.factor);
        near(a.getattr("m")?.extract()?, 2.);
    }
    Ok(())
}

fn preferences(r: &Object<'_>, s: Scale) -> TestResult {
    let a = q(r, 42., s.base)?;
    let target = unit(r, s.source)?;
    let candidates = [s.source, s.base, "not_a_real_unit"];
    let result = a.call_method1("to_preferred", (candidates,))?;
    assert!(result.getattr("u")?.eq(&target)?);
    near(result.getattr("m")?.extract()?, 42. / s.factor);
    a.call_method1("ito_preferred", (candidates,))?;
    assert!(a.eq(result)?);
    assert!(
        a.call_method0("to_preferred")?
            .getattr("m")?
            .extract::<f64>()?
            > 0.
    );
    Ok(())
}

fn add_sub(r: &Object<'_>, s: Scale) -> TestResult {
    let a = q(r, -7., s.source)?;
    let b = q(r, 2. * s.factor, s.base)?;
    for (op, x, y) in [("__add__", -5., -5.), ("__sub__", -9., 9.)] {
        let out = a.call_method1(op, (&b,))?;
        assert!(out.getattr("units")?.eq(a.getattr("units")?)?);
        near(out.getattr("magnitude")?.extract()?, x);
        reading(&b.call_method1(op, (&a,))?, s.source, y)?;
        reading(&a.call_method1(op, (0,))?, s.source, -7.)?;
    }
    reading(&a.call_method1("__add__", (&a,))?, s.source, -14.)?;
    reading(&a.call_method1("__sub__", (&a,))?, s.source, 0.)
}

fn products(r: &Object<'_>, s: Scale) -> TestResult {
    let a = q(r, -6., s.source)?;
    let b = q(r, 4., "s")?;
    let time = b.getattr("units")?;
    let product = format!("{} * s", s.source);
    let quotient = format!("{} / s", s.source);
    reading(&a.call_method1("__mul__", (&b,))?, &product, -24.)?;
    reading(&a.call_method1("__truediv__", (&b,))?, &quotient, -1.5)?;
    reading(&a.call_method1("__mul__", (&time,))?, &product, -6.)?;
    reading(&a.call_method1("__truediv__", (&time,))?, &quotient, -6.)?;
    reading(&a.call_method1("__mul__", (2,))?, s.source, -12.)?;
    reading(&a.call_method1("__rmul__", (2.5,))?, s.source, -15.)?;
    reading(&a.call_method1("__truediv__", (3,))?, s.source, -2.)?;
    reading(
        &a.call_method1("__rtruediv__", (12,))?,
        &format!("1 / {}", s.source),
        -2.,
    )
}

fn quotient_remainder(r: &Object<'_>, s: Scale) -> TestResult {
    for (x, y, quotient, remainder) in [(-7., 3., -3., 2.), (7., -3., -3., -2.), (7., 3., 2., 1.)] {
        let a = q(r, x, s.source)?;
        for b in [q(r, y * s.factor, s.base)?, q(r, y, s.source)?] {
            let pair = a.call_method1("__divmod__", (&b,))?;
            reading(&pair.get_item(0)?, "dimensionless", quotient)?;
            reading(&pair.get_item(1)?, s.source, remainder)?;
        }
    }
    Ok(())
}

fn powers(r: &Object<'_>, s: Scale) -> TestResult {
    let a = q(r, 4., s.source)?;
    for (n, expected) in [(-1., 0.25), (0., 1.), (0.5, 2.), (1., 4.), (2., 16.)] {
        let result = a.call_method1("__pow__", (n,))?;
        near(result.getattr("m")?.extract()?, expected);
        assert!(result
            .getattr("u")?
            .eq(a.getattr("u")?.call_method1("__pow__", (n,))?)?);
        let root = result.call_method0("to_base_units")?;
        near(root.getattr("m")?.extract()?, (4. * s.factor).powf(n));
    }
    Ok(())
}

fn ordering(r: &Object<'_>, s: Scale) -> TestResult {
    let a = q(r, 2., s.source)?;
    let b = q(r, 3. * s.factor, s.base)?;
    for (op, expected) in [
        ("==", false),
        ("!=", true),
        ("<", true),
        ("<=", true),
        (">", false),
        (">=", false),
    ] {
        assert_eq!(
            a.call_method1("compare", (&b, op))?.extract::<bool>()?,
            expected
        );
    }
    // Compare using the actual binary64 scale. For example, a litre's scale
    // computed from cubic decimetres can differ by one ulp from literal 0.001.
    let actual = a.call_method1("m_as", (s.base,))?.extract()?;
    near(actual, 2. * s.factor);
    let equal = q(r, actual, s.base)?;
    assert!(a.eq(&equal)? && a.ge(&equal)? && a.le(&equal)?);
    assert_eq!(a.hash()?, equal.hash()?);
    assert!(a.gt(0)?);
    Ok(())
}

fn unit_arithmetic(r: &Object<'_>, s: Scale) -> TestResult {
    let a = unit(r, s.source)?;
    let b = unit(r, "second")?;
    let ratio = a.call_method1("__truediv__", (&b,))?;
    let restored = ratio.call_method1("__mul__", (&b,))?;
    assert!(restored.eq(&a)?);
    assert_eq!(a.hash()?, restored.hash()?);
    assert!(a.call_method1("compare", (&restored, "eq"))?.is_truthy()?);
    for op in ["__mul__", "__rmul__"] {
        reading(&a.call_method1(op, (-2,))?, s.base, -2. * s.factor)?;
    }
    let value = q(r, 5. * s.factor, s.base)?;
    near(a.call_method1("m_from", (&value,))?.extract()?, 5.);
    let converted = a.call_method1("from_", (&value,))?;
    near(converted.getattr("m")?.extract()?, 5.);
    assert!(converted.getattr("u")?.eq(&a)?);
    Ok(())
}

fn compatibility(r: &Object<'_>, s: Scale) -> TestResult {
    let a = q(r, 1., s.source)?;
    let u = a.getattr("u")?;
    let b = unit(r, s.base)?;
    let dim = r.call_method1("get_dimensionality", (s.base,))?;
    assert!(u.getattr("dimensionality")?.eq(&dim)?);
    assert!(a.getattr("dimensionality")?.eq(&dim)?);
    assert!(a.call_method1("check", (&dim,))?.is_truthy()?);
    for object in [&a, &u] {
        assert!(object
            .call_method1("is_compatible_with", (&b,))?
            .is_truthy()?);
        assert!(object
            .call_method1("is_compatible_with", (s.base,))?
            .is_truthy()?);
        assert!(!object
            .call_method1("is_compatible_with", ("dimensionless",))?
            .is_truthy()?);
        assert!(!object.getattr("dimensionless")?.is_truthy()?);
    }
    assert!(a
        .call_method1("is_compatible_with", (q(r, 2., s.base)?,))?
        .is_truthy()?);
    assert!(!a.getattr("unitless")?.is_truthy()?);
    assert!(r
        .call_method1("is_compatible_with", (s.source, s.base))?
        .is_truthy()?);
    Ok(())
}

fn copy_and_serialize(r: &Object<'_>, s: Scale) -> TestResult {
    let a = q(r, -1.25, s.source)?;
    let representation = a.call_method0("to_tuple")?;
    let restored = a
        .get_type()
        .call_method1("from_tuple", (&representation,))?;
    assert!(restored.eq(&a)?);
    let u = a.getattr("u")?;
    assert!(a
        .call_method0("unit_items")?
        .eq(u.call_method0("_units_dict")?)?);
    assert!(a
        .call_method0("_units_str")?
        .eq(u.call_method0("_units_str")?)?);
    for x in [&a, &u] {
        assert!(x.call_method0("__copy__")?.eq(x)?);
        assert!(x.call_method1("__deepcopy__", (x.py().None(),))?.eq(x)?);
        assert!(x.call_method0("__reduce__")?.get_item(0)?.is_callable());
        assert!(!x.repr()?.to_str()?.is_empty());
        assert!(x.call_method1("__format__", ("",))?.eq(x.str()?)?);
    }
    Ok(())
}

fn registry_lookup(r: &Object<'_>, s: Scale) -> TestResult {
    let value = r.call_method1("convert", (2., s.source, s.base))?;
    near(value.extract()?, 2. * s.factor);
    near(
        r.call_method1("_get_conversion_factor", (s.source, s.base))?
            .extract()?,
        s.factor,
    );
    for method in ["get_base_units", "get_root_units", "_get_root_units"] {
        let result = r.call_method1(method, (s.source,))?;
        near(result.get_item(0)?.extract()?, s.factor);
    }
    let dim = r.call_method1("_get_dimensionality", (s.source,))?;
    assert!(dim.eq(r.call_method1("get_dimensionality", (s.base,))?)?);
    assert!(!r.call_method1("_is_log_unit", (s.source,))?.is_truthy()?);
    assert!(!r
        .call_method1("_is_non_multiplicative", (s.source,))?
        .is_truthy()?);
    Ok(())
}

macro_rules! run_cases {
    ($scale:ident; $($case:ident),+) => {$(
        #[test]
        fn $case() -> TestResult {
            in_registry(|r| super::$case(r,$scale))
        }
    )+};
}

macro_rules! scales {
    ($($name:ident: $src:literal => $base:literal, $factor:expr;)+) => {$(
        mod $name {
            use super::{in_registry, Scale, TestResult};
            const CASE: Scale = Scale {source: $src, base: $base, factor: $factor};
            run_cases!(CASE; constructors, arguments, root_conversions, preferences, add_sub,
                products, quotient_remainder, powers, ordering, unit_arithmetic, compatibility,
                copy_and_serialize, registry_lookup);
        }
    )+};
}

scales! {
    length: "cm" => "m", 0.01;
    duration: "hour" => "s", 3600.;
    unicode_time: "μs" => "s", 1e-6;
    mass: "g" => "kg", 0.001;
    current: "mA" => "A", 0.001;
    temperature: "mK" => "K", 0.001;
    substance: "mmol" => "mol", 0.001;
    intensity: "millicandela" => "cd", 0.001;
    area: "hectare" => "m**2", 10000.;
    volume: "liter" => "m**3", 0.001;
    pressure: "bar" => "Pa", 100000.;
    energy: "kWh" => "J", 3600000.;
    speed: "kph" => "m/s", 1./3.6;
    force: "dyne" => "N", 1e-5;
    frequency: "kHz" => "Hz", 1000.;
    power: "mW" => "W", 0.001;
}

#[test]
fn scaled_number_slots_use_base_ratios() -> TestResult {
    in_registry(|r| {
        let a = q(r, 275., "percent")?;
        near(a.call_method0("__float__")?.extract()?, 2.75);
        assert_eq!(a.call_method0("__int__")?.extract::<i64>()?, 2);
        for (op, x) in [
            ("__add__", 4.75),
            ("__radd__", 4.75),
            ("__sub__", 0.75),
            ("__rsub__", -0.75),
            ("__floordiv__", 1.),
            ("__rfloordiv__", 0.),
            ("__mod__", 0.75),
            ("__rmod__", 2.),
        ] {
            reading(&a.call_method1(op, (2,))?, "dimensionless", x)?;
        }
        let pair = a.call_method1("__rdivmod__", (-3,))?;
        reading(&pair.get_item(0)?, "dimensionless", -2.)?;
        reading(&pair.get_item(1)?, "dimensionless", 2.5)?;
        near(
            q(r, 50., "percent")?
                .call_method1("__rpow__", (9,))?
                .extract()?,
            3.,
        );
        assert!(a.gt(2)? && a.lt(3)? && a.ge(2.75)? && a.le(2.75)?);
        assert!(a.call_method1("is_compatible_with", (42,))?.is_truthy()?);
        Ok(())
    })
}

#[test]
fn unary_operators_and_display_retain_units() -> TestResult {
    in_registry(|r| {
        let a = q(r, -2.337, "m")?;
        assert!(a.is_truthy()? && !q(r, 0., "m")?.is_truthy()?);
        for op in ["__neg__", "__abs__"] {
            reading(&a.call_method0(op)?, "m", 2.337)?;
        }
        reading(&a.call_method1("__round__", (2,))?, "m", -2.34)?;
        reading(&a.call_method0("__round__")?, "m", -2.)?;
        assert_eq!(
            a.call_method1("__format__", ("~",))?.extract::<String>()?,
            "-2.337 m"
        );
        assert_eq!(
            a.getattr("u")?
                .call_method1("__format__", ("~",))?
                .extract::<String>()?,
            "m"
        );
        assert_eq!(q(r, 5., "m")?.repr()?.to_str()?, "<Quantity(5, 'meter')>");
        Ok(())
    })
}

#[test]
fn direct_class_construction_uses_default_definitions() -> TestResult {
    in_registry(|r| {
        let a = q(r, 2., "m")?;
        let cls = a.get_type();
        let other = cls.call1(("2e2 cm",))?;
        assert!(other.eq(&a)?);
        assert!(cls.call1((&a,))?.eq(&a)?);
        assert!(cls.call1((2, "m"))?.eq(&a)?);
        near(cls.call1((&a, "cm"))?.getattr("m")?.extract()?, 200.);
        let u = a.getattr("u")?;
        assert!(u.get_type().call1(("meter",))?.eq(&u)?);
        assert!(cls
            .call1(("1 m", "cm"))
            .unwrap_err()
            .is_instance_of::<PyValueError>(r.py()));
        assert!(r
            .call_method1("_scalar_quantity", ("1 m", "m"))
            .unwrap_err()
            .is_instance_of::<PyValueError>(r.py()));
        assert!(r
            .call_method1("parse_expression", ("",))
            .unwrap_err()
            .is_instance_of::<PyValueError>(r.py()));
        Ok(())
    })
}

#[test]
fn registry_protocols_share_the_same_catalog() -> TestResult {
    in_registry(|r| {
        assert!(r.call_method0("__copy__")?.is(r));
        assert!(r.call_method1("__deepcopy__", (r.py().None(),))?.is(r));
        assert!(r.call_method0("__reduce__")?.get_item(0)?.is_callable());
        assert_eq!(r.getattr("default_format")?.extract::<String>()?, "D");
        assert!(!r.getattr("auto_reduce_dimensions")?.is_truthy()?);
        assert!(r.contains("cm")? && !r.contains("no_such_name")?);
        for key in ["no_such_name", "_private"] {
            assert!(r
                .getattr(key)
                .unwrap_err()
                .is_instance_of::<PyAttributeError>(r.py()));
        }
        let names = r
            .try_iter()?
            .map(|x| x?.extract::<String>())
            .collect::<PyResult<Vec<_>>>()?;
        assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(names.iter().any(|name| name == "meter"));
        assert!(r.getattr("m")?.eq(unit(r, "meter")?)?);
        assert!(r.getattr("m")?.getattr("_registry")?.is(r));
        assert_eq!(
            r.call_method1("get_name", ("m",))?.extract::<String>()?,
            "meter"
        );
        assert_eq!(
            r.call_method1("get_symbol", ("meter",))?
                .extract::<String>()?,
            "m"
        );
        assert_eq!(
            r.call_method1("_format_units", ("m",))?
                .extract::<String>()?,
            "meter"
        );
        assert!(r.call_method0("_get_prefixes")?.len()? > 10);
        assert!(r.call_method1("parse_unit_name", ("kilometer",))?.len()? > 0);
        let compatible = r.call_method1("get_compatible_units", ("meter",))?;
        assert!(compatible.contains("foot")? && !compatible.contains("day")?);
        for obj in [q(r, 2., "meter")?, unit(r, "meter")?] {
            assert!(obj.call_method0("compatible_units")?.contains("foot")?);
        }
        Ok(())
    })
}

#[test]
fn additional_definitions_invalidate_cached_parses() -> TestResult {
    in_registry(|r| {
        r.call_method1("define", ("customspan = 3 * m = cspn",))?;
        reading(&q(r, 1., "cspn")?, "m", 3.)?;
        r.call_method1(
            "load_definitions",
            ("customspan = 4 * m = cspn\ncustomprefix- = 2 = xpref-",),
        )?;
        reading(&q(r, 1., "cspn")?, "m", 4.)?;
        reading(&q(r, 1., "xprefcspn")?, "m", 8.)?;
        assert!(r
            .call_method1("define", ("failedname = 1 * totallyunknown",))
            .is_err());
        assert!(!r.contains("failedname")?);
        Ok(())
    })
}

#[test]
fn prefixed_seconds_and_explicit_names_survive_alias_registration() -> TestResult {
    in_registry(|r| {
        for definition in [
            "customprefix- = 2 = xpref-",
            "alreadys = 7 * second",
            "customspan = 5 * m = xxsp = xpref = already",
        ] {
            r.call_method1("define", (definition,))?;
        }
        for (name, target, expected) in [
            ("xpref", "m", 5.),
            ("xprefs", "s", 2.),
            ("alreadys", "s", 7.),
            ("customspans", "m", 5.),
        ] {
            reading(&q(r, 1., name)?, target, expected)?;
        }
        Ok(())
    })
}

#[test]
fn time_intervals_pass_seconds_to_datetime() -> TestResult {
    in_registry(|r| {
        for (x, u, y) in [
            (-0.25, "min", -15.),
            (1500., "ms", 1.5),
            (1.5, "day", 129600.),
        ] {
            let time = q(r, x, u)?.call_method0("to_timedelta")?;
            near(time.call_method0("total_seconds")?.extract()?, y);
        }
        assert!(q(r, 1., "m")?.call_method0("to_timedelta").is_err());
        Ok(())
    })
}

#[test]
fn offset_arithmetic_distinguishes_intervals_from_readings() -> TestResult {
    in_registry(|r| {
        let a = q(r, 23., "degC")?;
        let b = q(r, 50., "degF")?;
        let step = q(r, 18., "delta_degF")?;
        reading(&a.call_method1("__sub__", (&b,))?, "delta_degC", 13.)?;
        reading(&a.call_method1("__add__", (&step,))?, "degC", 33.)?;
        reading(&a.call_method1("__sub__", (&step,))?, "degC", 13.)?;
        assert!(a
            .call_method1("__add__", (&b,))
            .unwrap_err()
            .is_instance_of::<OffsetUnitCalculusError>(r.py()));
        Ok(())
    })
}

#[test]
fn nonlinear_scales_reject_products_on_either_side() -> TestResult {
    in_registry(|r| {
        for u in ["degC", "degF", "dB", "dBm"] {
            let a = q(r, 2., u)?;
            let b = q(r, 3., "meter")?;
            for op in ["__mul__", "__truediv__"] {
                for (left, right) in [(&a, &b), (&b, &a)] {
                    assert!(left
                        .call_method1(op, (right,))
                        .unwrap_err()
                        .is_instance_of::<OffsetUnitCalculusError>(r.py()));
                }
            }
            assert!(a
                .call_method1("__pow__", (2,))
                .unwrap_err()
                .is_instance_of::<OffsetUnitCalculusError>(r.py()));
            assert!(a.call_method1("__pow__", (1,))?.eq(&a)?);
            reading(&a.call_method1("__pow__", (0,))?, "dimensionless", 1.)?;
        }
        Ok(())
    })
}

#[test]
fn division_by_zero_raises_for_reflected_and_direct_calls() -> TestResult {
    in_registry(|r| {
        let zero = q(r, 0., "percent")?;
        let a = q(r, 2., "percent")?;
        for op in ["__truediv__", "__floordiv__", "__mod__", "__divmod__"] {
            assert!(a
                .call_method1(op, (0,))
                .unwrap_err()
                .is_instance_of::<PyZeroDivisionError>(r.py()));
            assert!(a
                .call_method1(op, (&zero,))
                .unwrap_err()
                .is_instance_of::<PyZeroDivisionError>(r.py()));
            let rev = op.replacen("__", "__r", 1);
            assert!(zero
                .call_method1(rev.as_str(), (2,))
                .unwrap_err()
                .is_instance_of::<PyZeroDivisionError>(r.py()));
        }
        Ok(())
    })
}

#[test]
fn dimensional_and_type_failures_have_distinct_classes() -> TestResult {
    in_registry(|r| {
        let a = q(r, 7., "m")?;
        let b = q(r, 1., "s")?;
        assert!(!a.eq(&b)?);
        for op in [
            "__add__",
            "__sub__",
            "__lt__",
            "__gt__",
            "__floordiv__",
            "__mod__",
        ] {
            assert!(a
                .call_method1(op, (&b,))
                .unwrap_err()
                .is_instance_of::<DimensionalityError>(r.py()));
            assert!(a
                .call_method1(op, (1,))
                .unwrap_err()
                .is_instance_of::<DimensionalityError>(r.py()));
        }
        for op in [
            "__add__",
            "__sub__",
            "__mul__",
            "__truediv__",
            "__floordiv__",
            "__mod__",
            "__lt__",
        ] {
            assert!(a
                .call_method1(op, ("bad",))
                .unwrap_err()
                .is_instance_of::<PyTypeError>(r.py()));
        }
        for x in [&a, &a.getattr("u")?] {
            assert!(x
                .call_method1("compare", (&b, "bogus"))
                .unwrap_err()
                .is_instance_of::<PyValueError>(r.py()));
        }
        Ok(())
    })
}
