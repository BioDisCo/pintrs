//! Cross the PyO3 boundary with real NumPy buffers and shared registries.

use super::*;

type Object<'py> = Bound<'py, PyAny>;
type TestResult = PyResult<()>;

fn vector<'py>(r: &Bound<'py, PyUnitRegistry>, xs: &[f64], unit: &str) -> PyResult<Object<'py>> {
    let py = r.py();
    let data = PyArray1::from_slice(py, xs);
    let obj = PyArrayQuantity::new(py, data.as_any(), unit, Some(r))?;
    Ok(Bound::new(py, obj)?.into_any())
}

fn compare(data: &Object<'_>, expected: &[f64]) -> TestResult {
    let actual = data.call_method0("tolist")?.extract::<Vec<f64>>()?;
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= 2e-12 * e.abs() + 8. * f64::EPSILON,
            "{actual:?} != {expected:?}"
        );
    }
    Ok(())
}

fn check(x: &Object<'_>, u: &str, expected: &[f64]) -> TestResult {
    compare(&x.call_method1("m_as", (u,))?, expected)
}

#[derive(Clone, Copy)]
struct Pair(&'static str, &'static str, f64);
type Registry<'py> = Bound<'py, PyUnitRegistry>;

fn run(pair: Pair, test: fn(&Registry<'_>, Pair) -> TestResult) -> TestResult {
    with_python(|py| {
        py.import("numpy")?;
        test(&Bound::new(py, PyUnitRegistry::new(py, None)?)?, pair)
    })
}

fn metadata(r: &Registry<'_>, Pair(u, v, _): Pair) -> TestResult {
    let a = vector(r, &[1., 2., 3.], u)?;
    assert_eq!(a.len()?, 3);
    assert_eq!(a.getattr("shape")?.extract::<Vec<usize>>()?, [3]);
    assert_eq!(a.getattr("ndim")?.extract::<usize>()?, 1);
    assert_eq!(a.getattr("dtype")?.str()?.to_str()?, "float64");
    assert!(a.getattr("m")?.is(&a.getattr("magnitude")?));
    assert!(a.getattr("u")?.eq(a.getattr("units")?)?);
    assert!(a.getattr("_registry")?.is(r) && a.getattr("_REGISTRY")?.is(r));
    assert!(a.getattr("units_str")?.eq(a.getattr("_units_str")?)?);
    let name = a.getattr("units_str")?.extract::<String>()?;
    assert!(a.str()?.to_str()?.contains(&name));
    assert!(a.repr()?.to_str()?.contains(&name));
    assert!(a
        .getattr("dimensionality")?
        .eq(r.call_method1("get_dimensionality", (v,))?)?);
    assert_eq!(
        a.getattr("dimensionless")?.is_truthy()?,
        v == "dimensionless"
    );
    Ok(())
}

fn readouts(r: &Registry<'_>, Pair(u, v, k): Pair) -> TestResult {
    let a = vector(r, &[-1., 0., 3., 5.], u)?;
    let expected = [-k, 0., 3. * k, 5. * k];
    let b = a.call_method1("to", (v,))?;
    compare(&b.getattr("m")?, &expected)?;
    compare(&a.call_method0("to_base_units")?.getattr("m")?, &expected)?;
    check(&b, u, &[-1., 0., 3., 5.])?;
    for (op, value) in [("sum", 7.), ("mean", 1.75)] {
        let q = a.call_method0(op)?;
        assert_eq!(q.getattr("m")?.extract::<f64>()?, value);
        assert!(q.getattr("u")?.eq(a.getattr("u")?)?);
    }
    Ok(())
}

fn broadcast(r: &Registry<'_>, Pair(u, v, k): Pair) -> TestResult {
    let a = vector(r, &[1., -2., 4.], u)?;
    let b = vector(r, &[2. * k], v)?;
    let c = r.call_method1("_f64_quantity", (2. * k, v))?;
    for rhs in [&b, &c] {
        for op in ["__add__", "__radd__"] {
            check(&a.call_method1(op, (rhs,))?, u, &[3., 0., 6.])?;
        }
        check(&a.call_method1("__sub__", (rhs,))?, u, &[-1., -4., 2.])?;
    }
    check(&a.call_method1("__rsub__", (&c,))?, u, &[1., 4., -2.])?;
    check(&a.call_method1("__add__", (&a,))?, u, &[2., -4., 8.])?;
    check(&a, u, &[1., -2., 4.])
}

fn numerical(r: &Registry<'_>, Pair(u, _, _): Pair) -> TestResult {
    let a = vector(r, &[1., -2., 4.], u)?;
    for op in ["__mul__", "__rmul__"] {
        check(&a.call_method1(op, (-2,))?, u, &[-2., 4., -8.])?;
    }
    check(&a.call_method0("__neg__")?, u, &[-1., 2., -4.])?;
    check(&a.call_method1("__truediv__", (2,))?, u, &[0.5, -1., 2.])?;
    check(
        &a.call_method1("__rtruediv__", (4,))?,
        &format!("1 / {u}"),
        &[4., -2., 1.],
    )
}

fn multiplication(r: &Registry<'_>, Pair(u, _, _): Pair) -> TestResult {
    let a = vector(r, &[1., -2., 4.], u)?;
    let b = vector(r, &[2., -1., 4.], "s")?;
    let c = r.call_method1("_f64_quantity", (2., "s"))?;
    let expected = format!("{u} * s");
    check(
        &a.call_method1("__mul__", (&b,))?,
        &expected,
        &[2., 2., 16.],
    )?;
    check(
        &a.call_method1("__mul__", (&c,))?,
        &expected,
        &[2., -4., 8.],
    )
}

fn division(r: &Registry<'_>, Pair(u, _, _): Pair) -> TestResult {
    let a = vector(r, &[1., -2., 4.], u)?;
    let b = vector(r, &[2., -1., 4.], "s")?;
    let c = r.call_method1("_f64_quantity", (2., "s"))?;
    let units = c.getattr("u")?;
    let expected = format!("{u} / s");
    check(
        &a.call_method1("__truediv__", (&b,))?,
        &expected,
        &[0.5, 2., 1.],
    )?;
    check(
        &a.call_method1("__truediv__", (&c,))?,
        &expected,
        &[0.5, -1., 2.],
    )?;
    check(
        &a.call_method1("__truediv__", (&units,))?,
        &expected,
        &[1., -2., 4.],
    )?;
    check(
        &a.call_method1("__rtruediv__", (&c,))?,
        &format!("s / {u}"),
        &[2., -1., 0.5],
    )
}

fn writes(r: &Registry<'_>, Pair(u, v, k): Pair) -> TestResult {
    let a = vector(r, &[1., 2., 3.], u)?;
    let b = a.call_method0("copy")?;
    let slots = PySlice::new(r.py(), 0, 3, 2);
    b.set_item(&slots, vector(r, &[7. * k, -4. * k], v)?)?;
    check(&b, u, &[7., 2., -4.])?;
    b.set_item(&slots, vector(r, &[2., 1.], u)?)?;
    b.set_item(-2, r.call_method1("_f64_quantity", (5. * k, v))?)?;
    check(&b, u, &[2., 5., 1.])?;
    b.set_item(0, 0.)?;
    check(&b, u, &[0., 5., 1.])?;
    check(&a, u, &[1., 2., 3.])
}

fn strided_conversion(r: &Registry<'_>, Pair(u, v, k): Pair) -> TestResult {
    let py = r.py();
    let data = PyArray1::from_slice(py, &[0., -2., 4., -6., 8., -10.]);
    let matrix = data.call_method1("reshape", (2, 3))?.getattr("T")?;
    let out = r.call_method1("_convert_array", (&matrix, u, v))?;
    assert_eq!(out.getattr("shape")?.extract::<Vec<usize>>()?, [3, 2]);
    compare(
        &out.call_method0("flatten")?,
        &[0., -6. * k, -2. * k, 8. * k, 4. * k, -10. * k],
    )?;
    let z = matrix.call_method1("astype", ("complex128",))?;
    z.setattr("imag", &matrix)?;
    let out = r.call_method1("_convert_complex_array", (&z, u, v))?;
    assert_eq!(out.getattr("shape")?.extract::<Vec<usize>>()?, [3, 2]);
    for part in ["real", "imag"] {
        compare(
            &out.getattr(part)?.call_method0("flatten")?,
            &[0., -6. * k, -2. * k, 8. * k, 4. * k, -10. * k],
        )?;
    }
    compare(data.as_any(), &[0., -2., 4., -6., 8., -10.])
}

macro_rules! vector_cases {
    ($pair:ident; $($case:ident),+) => {$(
        #[test]
        fn $case() -> TestResult { run($pair,super::$case) }
    )+};
}

macro_rules! units {
    ($($name:ident: $u:literal => $v:literal, $factor:expr;)+) => {$(
        mod $name {
            use super::{run,Pair,TestResult};
            const CASE: Pair = Pair($u,$v,$factor);
            vector_cases!(CASE; metadata, readouts, broadcast, numerical, multiplication,
                division, writes, strided_conversion);
        }
    )+};
}

units! {
    distance: "cm" => "m", 0.01;
    duration: "hour" => "s", 3600.;
    prefixed: "μs" => "s", 1e-6;
    mass: "g" => "kg", 0.001;
    ratio: "percent" => "dimensionless", 0.01;
    pressure: "bar" => "Pa", 100000.;
    energy: "kWh" => "J", 3600000.;
    velocity: "kph" => "m/s", 1./3.6;
    area: "hectare" => "m**2", 10000.;
    current: "mA" => "A", 0.001;
    volume: "liter" => "m**3", 0.001;
    temperature: "mK" => "K", 0.001;
}

#[test]
fn fallback_returns_not_implemented_for_unsupported_operands() -> TestResult {
    with_python(|py| {
        let a = array(py, &[1., 2.], "meter")?;
        let unknown = py.None();
        let other = Bound::new(py, array(py, &[1.], "meter")?)?;
        for value in [unknown.bind(py), other.as_any()] {
            for out in [
                a.__add__(py, value)?,
                a.__sub__(py, value)?,
                a.__rsub__(py, value)?,
            ] {
                assert!(out.is(py.NotImplemented()));
            }
        }
        let value = unknown.bind(py);
        for out in [
            a.__mul__(py, value)?,
            a.__truediv__(py, value)?,
            a.__rtruediv__(py, value)?,
        ] {
            assert!(out.is(py.NotImplemented()));
        }
        assert!(!a.is_compatible_with(value)?);
        Ok(())
    })
}

#[test]
fn incompatible_shapes_and_zero_quantities_propagate_exceptions() -> TestResult {
    with_python(|py| {
        py.import("numpy")?;
        let r = Bound::new(py, PyUnitRegistry::new(py, None)?)?;
        let a = vector(&r, &[1., 2.], "m")?;
        let wrong = vector(&r, &[1., 2., 3.], "m")?;
        let zero = r.call_method1("_f64_quantity", (0., "s"))?;
        assert!(a
            .call_method1("__add__", (&wrong,))
            .unwrap_err()
            .is_instance_of::<pyo3::exceptions::PyValueError>(py));
        assert!(a
            .call_method1("__truediv__", (&zero,))
            .unwrap_err()
            .is_instance_of::<pyo3::exceptions::PyZeroDivisionError>(py));
        check(&a, "m", &[1., 2.])
    })
}
