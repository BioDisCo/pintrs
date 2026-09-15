"""Regression coverage for dtype preservation and runtime unit definitions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from pintrs import DimensionalityError, UnitRegistry
from pintrs.numpy_support import ArrayQuantity

if TYPE_CHECKING:
    from typing import Any


@pytest.mark.parametrize(
    "dtype", ["int64", "uint64", "float32", "float64", "complex128"]
)
def test_array_constructor_preserves_dtype(ureg: UnitRegistry, dtype: str) -> None:
    values = np.array([1, 2], dtype=dtype)
    quantity = ureg.Quantity(values, "meter")
    assert quantity.magnitude.dtype == values.dtype
    assert np.shares_memory(quantity.magnitude, values)


def test_array_constructor_preserves_large_integers(ureg: UnitRegistry) -> None:
    values = np.array([2**53 + 1, 2**63 - 1], dtype=np.int64)
    quantity = ureg.Quantity(values, "meter")
    assert quantity.magnitude.tolist() == values.tolist()


@pytest.mark.parametrize("method", ["define", "load_definitions"])
def test_runtime_prefix(ureg: UnitRegistry, method: str) -> None:
    getattr(ureg, method)("double- = 2 = dbl-")
    for units in ("doublemeter", "dblm", "doublemeters"):
        assert ureg.Quantity(1, units).to("meter").magnitude == 2


def test_redefined_prefix_refreshes_conversion(ureg: UnitRegistry) -> None:
    ureg.define("double- = 2 = dbl-")
    quantity = ureg.Quantity(1, "dblm")
    assert quantity.to("meter").magnitude == 2
    ureg.define("double- = 3 = dbl-")
    assert quantity.to("meter").magnitude == 3


def test_loaded_definition_refreshes_conversion(ureg: UnitRegistry) -> None:
    ureg.define("review_length = 2 * meter")
    quantity = ureg.Quantity(1, "review_length")
    assert quantity.to("meter").magnitude == 2
    ureg.load_definitions("review_length = 3 * meter")
    assert quantity.to("meter").magnitude == 3


def test_new_symbol_refreshes_parsed_units(ureg: UnitRegistry) -> None:
    ureg.define("review_length = 2 * meter = rlen")
    assert ureg.Quantity(1, "rlen").to("meter").magnitude == 2
    ureg.define("review_time = 3 * second = rlen")
    assert ureg.Quantity(1, "rlen").to("second").magnitude == 3


@pytest.mark.parametrize(
    ("name", "prefix", "unit"),
    [
        ("km", "kilo", "meter"),
        ("kilometers", "kilo", "meter"),
        ("ms", "milli", "second"),
        ("µm", "micro", "meter"),
        ("meter", "", "meter"),
    ],
)
def test_parse_prefixed_alias(
    ureg: UnitRegistry, name: str, prefix: str, unit: str
) -> None:
    assert list(ureg.parse_unit_name(name)) == [(prefix, unit, "")]


@pytest.mark.parametrize("step", [2, -1])
@pytest.mark.parametrize(("src", "dst"), [("degC", "kelvin"), ("dBm", "watt")])
def test_strided_nonlinear_array_conversion(
    ureg: UnitRegistry, step: int, src: str, dst: str
) -> None:
    values = np.arange(6.0)[::step]
    original = values.copy()
    quantity = ureg.Quantity(values, src)
    expected = [ureg.Quantity(float(v), src).to(dst).magnitude for v in values]
    np.testing.assert_allclose(quantity.to(dst).magnitude, expected)
    np.testing.assert_allclose(quantity.m_as(dst), expected)
    np.testing.assert_allclose(quantity.to_base_units().magnitude, expected)
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("factory", ["registry", "python"])
@pytest.mark.parametrize("src", ["degC", "dBm"])
@pytest.mark.parametrize("method", ["to", "m_as"])
def test_empty_conversion_checks_dimensions(
    ureg: UnitRegistry, factory: str, src: str, method: str
) -> None:
    quantity: Any = (
        ureg.Quantity(np.array([]), src)
        if factory == "registry"
        else ArrayQuantity(np.empty((0, 2)), src, ureg)
    )
    with pytest.raises(DimensionalityError):
        getattr(quantity, method)("meter")
    assert quantity.to_base_units().magnitude.shape == quantity.magnitude.shape
