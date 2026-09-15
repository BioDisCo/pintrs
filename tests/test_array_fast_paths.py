"""Public behavior retained by the native array arithmetic/conversion paths."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import numpy as np
import pytest
from pintrs import Context, DimensionalityError, UnitRegistry
from pintrs.numpy_support import ArrayQuantity

if TYPE_CHECKING:
    from typing import Any


@pytest.mark.parametrize("op", [operator.add, operator.sub])
@pytest.mark.parametrize("other_units", ["meter", "kilometer"])
def test_native_addition_preserves_array_api(
    ureg: UnitRegistry, op: Any, other_units: str
) -> None:
    values = np.array([1.0, 2.0, 3.0])
    left = ureg.Quantity(values, "meter")
    right = ureg.Quantity(np.array([2.0]), other_units)
    result = op(left, right)
    expected = op(values, 2000.0 if other_units == "kilometer" else 2.0)
    np.testing.assert_array_equal(result.magnitude, expected)
    assert isinstance(result, ArrayQuantity)
    assert result.shape == (3,)
    assert result._REGISTRY is ureg
    assert result.sum(axis=0).magnitude == pytest.approx(expected.sum())
    result[0] = ureg.Quantity(7.0, "meter")
    assert values[0] == 1.0


@pytest.mark.parametrize("dtype", ["int64", "float32", "float64", "complex128"])
def test_addition_with_mixed_array_backends(ureg: UnitRegistry, dtype: str) -> None:
    left = ureg.Quantity(np.array([1.0, 2.0]), "meter")
    right = ureg.Quantity(np.array([1, 2], dtype=dtype), "kilometer")
    np.testing.assert_allclose((left + right).magnitude, [1001.0, 2002.0])
    np.testing.assert_allclose((left - right).magnitude, [-999.0, -1998.0])


def test_addition_rejects_incompatible_dimensions(ureg: UnitRegistry) -> None:
    left = ureg.Quantity(np.ones(3), "meter")
    right = ureg.Quantity(np.ones(3), "second")
    with pytest.raises(DimensionalityError):
        _ = left + right


@pytest.mark.parametrize("layout", ["rust", "strided", "python"])
@pytest.mark.parametrize(
    ("src", "dst", "values", "expected"),
    [
        ("degC", "kelvin", [-273.15, 0, 100], [0, 273.15, 373.15]),
        ("degF", "degC", [-40, 32, 212], [-40, 0, 100]),
        ("degC", "degF", [-40, 0, 100], [-40, 32, 212]),
        ("dBm", "watt", [-30, 0, 30], [1e-6, 0.001, 1]),
        ("watt", "dBm", [1e-6, 0.001, 1], [-30, 0, 30]),
        ("dBW", "dBm", [-30, 0, 30], [0, 30, 60]),
        ("dB", "dimensionless", [0, 10, 20], [1, 10, 100]),
        ("dimensionless", "dB", [1, 10, 100], [0, 10, 20]),
    ],
)
def test_batch_conversion_physical_values(
    *,
    ureg: UnitRegistry,
    layout: str,
    src: str,
    dst: str,
    values: list[float],
    expected: list[float],
) -> None:
    magnitude = np.array(values, dtype=float)
    target = np.array(expected, dtype=float)
    if layout == "strided":
        magnitude = np.repeat(magnitude, 2)[::2]
    elif layout == "python":
        magnitude = np.asfortranarray(np.tile(magnitude, (2, 1)))
        target = np.tile(target, (2, 1))
    magnitude.setflags(write=False)
    quantity = ureg.Quantity(magnitude, src)
    original = magnitude.copy()
    result = quantity.to(dst)
    np.testing.assert_allclose(result.magnitude, target, atol=1e-12)
    np.testing.assert_allclose(quantity.m_as(dst), target, atol=1e-12)
    assert result.magnitude.shape == magnitude.shape
    assert result._REGISTRY is ureg
    assert not np.shares_memory(result.magnitude, magnitude)
    np.testing.assert_array_equal(magnitude, original)


@pytest.mark.parametrize("layout", ["rust", "python"])
def test_batch_conversion_custom_definitions(ureg: UnitRegistry, layout: str) -> None:
    ureg.define("review_temperature = 2 * kelvin; offset: 123")
    ureg.define("review_log = 2 * watt; logbase: 2; logfactor: 3")
    values = np.array([0.0, 3.0, 6.0])
    if layout == "python":
        values = values.reshape(1, 3)
    temperature = ureg.Quantity(values, "review_temperature")
    logarithmic = ureg.Quantity(values, "review_log")
    np.testing.assert_allclose(temperature.to("kelvin").magnitude, values * 2 + 123)
    np.testing.assert_allclose(logarithmic.to("watt").magnitude, 2 * 2 ** (values / 3))
    # Updating definitions must affect a subsequent call on the same quantity.
    ureg.load_definitions("review_temperature = 3 * kelvin; offset: 100")
    np.testing.assert_allclose(temperature.to("kelvin").magnitude, values * 3 + 100)


@pytest.mark.parametrize("layout", ["rust", "python"])
def test_batch_conversion_nonfinite_values(ureg: UnitRegistry, layout: str) -> None:
    values = np.array([0.0, -1.0, np.inf, np.nan])
    if layout == "python":
        values = values.reshape(1, 4)
    quantity = ureg.Quantity(values, "watt")
    expected = np.array([-np.inf, np.nan, np.inf, np.nan]).reshape(values.shape)
    np.testing.assert_allclose(quantity.to("dBm").magnitude, expected, equal_nan=True)


def test_batch_conversion_retains_scalar_context_fallback(ureg: UnitRegistry) -> None:
    context = Context("array_temperature_length")
    context.add_transformation(
        "[temperature]",
        "[length]",
        lambda registry, value: registry.Quantity(
            value.to("kelvin").magnitude, "meter"
        ),
    )
    ureg.add_context(context)
    quantity = ArrayQuantity(np.array([[0.0, 100.0]]), "degC", ureg)
    with ureg.context(context):
        result = quantity.to("meter")
    np.testing.assert_allclose(result.magnitude, [[273.15, 373.15]])
