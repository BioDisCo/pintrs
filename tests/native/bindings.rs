use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyString};

use super::{
    _core, parse_quantity_string, py_divmod, to_py_err, DefinitionSyntaxError, DimensionalityError,
    OffsetUnitCalculusError, PintError, PyQuantity, PyUnitRegistry, RedefinitionError,
    UndefinedUnitError,
};

pub(crate) fn with_python(test: impl for<'py> FnOnce(Python<'py>) -> PyResult<()>) -> PyResult<()> {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(test)
}

pub(crate) fn quantity(
    registry: &PyUnitRegistry,
    magnitude: f64,
    units: &str,
) -> PyResult<PyQuantity> {
    let parsed = registry.parse_units(units)?;
    Ok(PyQuantity::from_parts(
        magnitude,
        parsed.units,
        parsed.registry,
    ))
}

#[test]
fn separates_units_beginning_with_e_from_exponents() {
    for (text, magnitude, unit) in [
        ("1eV", "1", "eV"),
        ("eV", "1", "eV"),
        ("electron_volt", "1", "electron_volt"),
        ("-1.25E+2eV", "-1.25E+2", "eV"),
        ("3E-2µm", "3E-2", "µm"),
        ("  5.2 °C ", "5.2", "°C"),
    ] {
        assert_eq!(parse_quantity_string(text), (magnitude.to_string(), unit));
    }
}

#[test]
fn floor_division_matches_python_for_both_signs_and_signed_zero() -> PyResult<()> {
    with_python(|py| {
        let divmod = py.import("builtins")?.getattr("divmod")?;
        for a in [-11.0, -4.0, -0.0, 0.0, 4.0, 11.0] {
            for b in [-3.0, -2.0, -0.1, 0.1, 2.0, 3.0] {
                let (x, y): (f64, f64) = divmod.call1((a, b))?.extract()?;
                let (q, r) = py_divmod(a, b);
                assert_eq!(
                    (q.to_bits(), r.to_bits()),
                    (x.to_bits(), y.to_bits()),
                    "{a}, {b}"
                );
            }
        }
        Ok(())
    })
}

#[test]
fn module_exports_and_calls_real_pyo3_methods() -> PyResult<()> {
    with_python(|py| {
        let module = PyModule::new(py, "_core")?;
        _core(&module)?;
        let registry = module.getattr("UnitRegistry")?.call0()?;
        let reading = registry.call_method1("_f64_quantity", (0.0, "degC"))?;
        assert!(reading.is_instance(&module.getattr("Quantity")?)?);
        assert_eq!(
            reading
                .call_method1("m_as", ("kelvin",))?
                .extract::<f64>()?,
            273.15
        );
        let err = reading
            .call_method1("to", ("meter",))
            .expect_err("dimension mismatch");
        assert!(err.is_instance(py, &module.getattr("DimensionalityError")?));
        Ok(())
    })
}

#[test]
fn all_domain_failures_retain_python_exception_classes() -> PyResult<()> {
    with_python(|py| {
        let error = |e| to_py_err(Box::new(e));
        assert!(error(PintError::UndefinedUnitError {
            unit_name: "bad".into()
        })
        .is_instance_of::<UndefinedUnitError>(py));
        assert!(error(PintError::DefinitionSyntaxError {
            message: "bad".into()
        })
        .is_instance_of::<DefinitionSyntaxError>(py));
        assert!(error(PintError::RedefinitionError { name: "m".into() })
            .is_instance_of::<RedefinitionError>(py));
        assert!(error(PintError::OffsetUnitCalculusError {
            src_units: "degC".into(),
            dst_units: "m".into()
        })
        .is_instance_of::<OffsetUnitCalculusError>(py));
        assert!(error(PintError::DimensionalityError {
            src_units: "m".into(),
            dst_units: "s".into(),
            src_dim: None,
            dst_dim: None
        })
        .is_instance_of::<DimensionalityError>(py));
        Ok(())
    })
}

#[test]
fn failed_in_place_conversion_preserves_receiver_and_registry() -> PyResult<()> {
    with_python(|py| {
        let r = PyUnitRegistry::new(py, None)?;
        let mut q = quantity(&r, 12.0, "meter")?;
        let before = q.units.clone();
        for bad in ["second", "unknown_test_unit"] {
            assert!(q.ito(PyString::new(py, bad).as_any()).is_err());
            assert_eq!(q.units, before);
            assert_eq!(q.magnitude, 12.0);
            assert!(Arc::ptr_eq(&q.registry, &r.inner));
        }
        q.ito(PyString::new(py, "centimeter").as_any())?;
        assert_eq!(q.magnitude, 1200.0);
        assert!(Arc::ptr_eq(&q.registry, &r.inner));
        Ok(())
    })
}

#[test]
fn preferred_conversion_stops_at_first_match() -> PyResult<()> {
    with_python(|py| {
        let r = PyUnitRegistry::new(py, None)?;
        let q = quantity(&r, 1.0, "meter")?;
        let units = ["second", "cm", "not_a_test_unit"]
            .map(str::to_string)
            .to_vec();
        let p = q.to_preferred(Some(units))?;
        assert_eq!(p.magnitude, 100.0);
        assert_eq!(p.units, r.parse_units("cm")?.units);
        Ok(())
    })
}

#[test]
fn preference_and_prefix_fallback_apply_the_whole_scale() -> PyResult<()> {
    with_python(|py| {
        let r = PyUnitRegistry::new(py, None)?;
        for (u, x, y) in [
            ("degC", 0.0, 273.15),
            ("dB", 20.0, 100.0),
            ("dBm", 30.0, 1.0),
        ] {
            let q = quantity(&r, x, u)?;
            for p in [
                q.to_preferred(None)?,
                q.to_preferred(Some(vec!["s".into()]))?,
                q.to_unprefixed()?,
            ] {
                assert!((p.magnitude - y).abs() < 1e-10, "{u}");
                assert!(Arc::ptr_eq(&p.registry, &q.registry));
            }
        }
        Ok(())
    })
}

#[test]
fn bare_number_casts_and_order_use_the_linear_ratio() -> PyResult<()> {
    with_python(|py| {
        let r = PyUnitRegistry::new(py, None)?;
        let q = quantity(&r, 20.0, "dB")?;
        assert_eq!(q.__float__()?, 100.0);
        assert_eq!(q.__int__()?, 100);
        let zero = PyFloat::new(py, 0.0);
        assert!(quantity(&r, -5.0, "dB")?.__gt__(zero.as_any())?);
        Ok(())
    })
}

#[test]
fn quantity_hash_matches_python_numeric_keys() -> PyResult<()> {
    with_python(|py| {
        let r = PyUnitRegistry::new(py, None)?;
        for (x, u, v) in [(1.0, "", 1.0), (20.0, "dB", 100.0), (-0.0, "", 0.0)] {
            let q = Py::new(py, quantity(&r, x, u)?)?;
            let number = PyFloat::new(py, v);
            assert!(q.bind(py).eq(&number)?);
            assert_eq!(q.bind(py).hash()?, number.hash()?);
        }
        Ok(())
    })
}

#[test]
fn compound_keys_ignore_operand_order() -> PyResult<()> {
    with_python(|py| {
        let r = PyUnitRegistry::new(py, None)?;
        let a = Py::new(py, quantity(&r, 1.0, "inch * hour * mile")?)?;
        let b = Py::new(py, quantity(&r, 1.0, "inch * mile * hour")?)?;
        assert!(a.bind(py).eq(b.bind(py))?);
        assert_eq!(a.bind(py).hash()?, b.bind(py).hash()?);
        Ok(())
    })
}

#[test]
fn ordering_is_consistent_across_units_and_large_integers() -> PyResult<()> {
    with_python(|py| {
        let r = PyUnitRegistry::new(py, None)?;
        let x = quantity(&r, 0.1, "degC")?;
        let y = Py::new(py, x._to("kelvin")?)?;
        assert!(x.__eq__(y.bind(py).as_any())?);
        assert!(x.__le__(y.bind(py).as_any())? && x.__ge__(y.bind(py).as_any())?);
        let q = Py::new(py, quantity(&r, 2.0_f64.powi(53), "")?)?;
        assert!(q.bind(py).lt((1_u64 << 53) + 1)?);
        Ok(())
    })
}

#[test]
fn compact_resolves_names_and_preserves_the_original_measurement() -> PyResult<()> {
    with_python(|py| {
        let reg = PyUnitRegistry::new(py, None)?;
        for (x, unit) in [
            (1000.0, "kg"),
            (0.001, "km"),
            (1000.0, "degC"),
            (1000.0, "dBm"),
        ] {
            let q = quantity(&reg, x, unit)?;
            let compact = q.to_compact(None)?;
            assert!(Arc::ptr_eq(&q.registry, &compact.registry));
            let original = compact._to(unit)?;
            assert!((original.magnitude - x).abs() <= x * 1e-12);
        }
        let q = quantity(&reg, 1_000_000.0, "g")?;
        let compact = q.to_compact(Some("kg"))?;
        assert!((compact._to("g")?.magnitude - q.magnitude).abs() < 1e-7);
        Ok(())
    })
}

#[path = "operators.rs"]
mod operators;
