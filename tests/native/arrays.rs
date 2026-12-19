use std::sync::Arc;

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PySlice, PyString};

use super::PyArrayQuantity;
use crate::bindings_tests::{quantity, with_python};
use crate::{DimensionalityError, PyUnitRegistry};

fn array(py: Python<'_>, xs: &[f64], unit: &str) -> PyResult<PyArrayQuantity> {
    py.import("numpy")?;
    PyArrayQuantity::new(py, PyArray1::from_slice(py, xs).as_any(), unit, None)
}

fn values(q: &PyArrayQuantity, py: Python<'_>) -> Vec<f64> {
    q.magnitude(py)
        .readonly()
        .as_array()
        .iter()
        .copied()
        .collect()
}

#[test]
fn scalar_assignment_uses_offsets_and_logarithms() -> PyResult<()> {
    with_python(|py| {
        let reg = PyUnitRegistry::new(py, None)?;
        for (src, x, dst, y) in [("degC", 0.0, "K", 273.15), ("W", 1.0, "dBm", 30.0)] {
            let q = array(py, &[1.0, 2.0], dst)?;
            let p = Py::new(py, quantity(&reg, x, src)?)?;
            q.__setitem__(py, PyInt::new(py, 0).as_any(), p.bind(py).as_any())?;
            let result = values(&q, py);
            assert!((result[0] - y).abs() < 1e-10);
            assert_eq!(result[1], 2.0);
        }
        Ok(())
    })
}

#[test]
fn array_assignment_converts_before_slice_update() -> PyResult<()> {
    with_python(|py| {
        let q = array(py, &[-1.0; 4], "W")?;
        let p = Py::new(py, array(py, &[30.0, 40.0], "dBm")?)?;
        q.__setitem__(py, PySlice::new(py, 0, 4, 2).as_any(), p.bind(py).as_any())?;
        assert_eq!(values(&q, py), vec![1.0, -1.0, 10.0, -1.0]);
        assert_eq!(values(&p.borrow(py), py), vec![30.0, 40.0]);
        Ok(())
    })
}

#[test]
fn raw_assignments_are_converted_from_base_ratios() -> PyResult<()> {
    with_python(|py| {
        let q = array(py, &[0.0; 3], "dB")?;
        let values_in = PyArray1::from_slice(py, &[0.1, 1.0, 100.0]);
        q.__setitem__(py, PySlice::new(py, 0, 3, 1).as_any(), values_in.as_any())?;
        for (a, b) in values(&q, py).into_iter().zip([-10.0, 0.0, 20.0]) {
            assert!((a - b).abs() < 1e-10);
        }
        Ok(())
    })
}

#[test]
fn assignment_dimension_error_leaves_buffer_unchanged() -> PyResult<()> {
    with_python(|py| {
        let q = array(py, &[2.0, 3.0], "m")?;
        let other = Py::new(py, array(py, &[11.0, 12.0], "s")?)?;
        let result = q.__setitem__(
            py,
            PySlice::new(py, 0, 2, 1).as_any(),
            other.bind(py).as_any(),
        );
        assert!(result
            .expect_err("mixed dimensions")
            .is_instance_of::<DimensionalityError>(py));
        assert_eq!(values(&q, py), [2.0, 3.0]);
        Ok(())
    })
}

#[test]
fn sliced_conversion_preserves_order_and_registry() -> PyResult<()> {
    with_python(|py| {
        py.import("numpy")?;
        let buffer = PyArray1::from_slice(py, &[0.0, 2.0, 10.0, 4.0, 20.0]);
        let view = buffer.as_any().get_item(PySlice::new(py, 4, -6, -2))?;
        let q = PyArrayQuantity::new(py, &view, "dB", None)?;
        let result = q.to(py, PyString::new(py, "dimensionless").as_any())?;
        assert_eq!(values(&result, py), [100.0, 10.0, 1.0]);
        assert!(Arc::ptr_eq(&q.registry, &result.registry));
        assert_eq!(values(&q, py), [20.0, 10.0, 0.0]);
        Ok(())
    })
}

#[test]
fn native_addition_converts_then_broadcasts() -> PyResult<()> {
    with_python(|py| {
        let q = array(py, &[1.0, 2.0, 3.0], "m")?;
        let mut rhs = array(py, &[50.0], "cm")?;
        rhs.registry = Arc::clone(&q.registry);
        let p = Py::new(py, rhs)?;
        let result = q.__add__(py, p.bind(py).as_any())?;
        let sum = result.bind(py).extract::<PyRef<'_, PyArrayQuantity>>()?;
        assert_eq!(values(&sum, py), [1.5, 2.5, 3.5]);
        assert_eq!(sum.units, q.units);
        Ok(())
    })
}

#[test]
fn dividing_by_zero_raises_before_numpy_evaluation() -> PyResult<()> {
    with_python(|py| {
        let q = array(py, &[1.0, 2.0], "meter")?;
        let err = q
            .__truediv__(py, PyFloat::new(py, 0.0).as_any())
            .expect_err("zero divisor");
        assert!(err.is_instance_of::<pyo3::exceptions::PyZeroDivisionError>(py));
        Ok(())
    })
}

#[test]
fn empty_arrays_keep_shape_and_check_dimensions() -> PyResult<()> {
    with_python(|py| {
        let q = array(py, &[], "degC")?;
        let valid = q.to(py, PyString::new(py, "kelvin").as_any())?;
        assert_eq!(valid.shape(py), vec![0]);
        assert!(matches!(q.to(py, PyString::new(py, "meter").as_any()),
            Err(e) if e.is_instance_of::<DimensionalityError>(py)));
        Ok(())
    })
}

#[test]
fn iteration_returns_scalar_quantities_in_order() -> PyResult<()> {
    with_python(|py| {
        let q = Py::new(py, array(py, &[7.0, -2.0, 0.0], "cm")?)?;
        let items = PyArrayQuantity::__iter__(q.bind(py), py)?;
        let mut magnitudes = Vec::new();
        for element in items.bind(py).try_iter()? {
            let item = element?.extract::<crate::PyQuantity>()?;
            assert!(Arc::ptr_eq(&item.registry, &q.borrow(py).registry));
            assert_eq!(item.units, q.borrow(py).units);
            magnitudes.push(item.magnitude);
        }
        assert_eq!(magnitudes, [7.0, -2.0, 0.0]);
        Ok(())
    })
}

#[test]
fn indexing_and_slicing_preserve_units_and_registry() -> PyResult<()> {
    with_python(|py| {
        let q = array(py, &[7.0, -2.0, 3.0], "degF")?;
        let item = q.__getitem__(py, PyInt::new(py, -1).as_any())?;
        let scalar = item.extract::<crate::PyQuantity>(py)?;
        assert_eq!(scalar.magnitude, 3.0);
        assert!(Arc::ptr_eq(&scalar.registry, &q.registry));
        assert_eq!(scalar.units, q.units);
        let slice = q.__getitem__(py, PySlice::new(py, 2, -4, -1).as_any())?;
        let reversed = slice.bind(py).extract::<PyRef<'_, PyArrayQuantity>>()?;
        assert_eq!(values(&reversed, py), [3.0, -2.0, 7.0]);
        assert!(Arc::ptr_eq(&reversed.registry, &q.registry));
        assert_eq!(reversed.units, q.units);
        assert!(q.__getitem__(py, PyInt::new(py, 3).as_any()).is_err());
        Ok(())
    })
}

#[test]
fn compatibility_accepts_both_names_and_unit_objects() -> PyResult<()> {
    with_python(|py| {
        let registry = PyUnitRegistry::new(py, None)?;
        let q = array(py, &[1.0], "dBm")?;
        for (name, expected) in [("W", true), ("kg * m ** 2 / s ** 3", true), ("kg", false)] {
            let unit = Py::new(py, registry.parse_units(name)?)?;
            assert_eq!(
                q.is_compatible_with(PyString::new(py, name).as_any())?,
                expected
            );
            assert_eq!(q.is_compatible_with(unit.bind(py).as_any())?, expected);
        }
        assert!(!q.is_compatible_with(PyInt::new(py, 4).as_any())?);
        Ok(())
    })
}

#[path = "array_ops.rs"]
mod array_ops;
