"""Physical uncertainty is independent of the chosen unit and origin."""

from __future__ import annotations

import math

import pytest
from pintrs import Measurement, UnitRegistry


@pytest.mark.parametrize("scale", [0.001, 0.01, 1000.0])
@pytest.mark.parametrize("reverse", [False, True])
def test_additive_uncertainty_has_result_units(scale: float, reverse: bool) -> None:
    registry = UnitRegistry()
    unit = {0.001: "mm", 0.01: "cm", 1000.0: "km"}[scale]
    left = Measurement(registry.Quantity(2, "meter"), 3)
    right = Measurement(registry.Quantity(5, unit), 4 / scale)
    if reverse:
        left, right = right, left
    for result in (left + right, left - right):
        assert result.error.to("meter").magnitude == pytest.approx(5)


def test_offset_difference_uses_both_scales() -> None:
    registry = UnitRegistry()
    celsius = Measurement(registry.Quantity(30, "degC"), 3)
    fahrenheit = Measurement(registry.Quantity(68, "degF"), 7.2)
    assert (celsius - fahrenheit).error.magnitude == pytest.approx(5)
    assert (fahrenheit - celsius).error.magnitude == pytest.approx(9)


def test_offset_uncertainty_has_no_origin() -> None:
    registry = UnitRegistry()
    reading = Measurement(registry.Quantity(30, "degC"), registry.Quantity(9, "degF"))
    assert reading.error.magnitude == pytest.approx(5)


@pytest.mark.parametrize("unit", ["cm", "km", "meter"])
def test_uncertainty_survives_large_reading(unit: str) -> None:
    registry = UnitRegistry()
    reading = Measurement(registry.Quantity(1e30, "meter"), 0.25)
    assert reading.to(unit).error.to("meter").magnitude == pytest.approx(0.25)


@pytest.mark.parametrize("x", [0.0, -2.0, 3.0])
@pytest.mark.parametrize("y", [0.0, -7.0, 5.0])
def test_product_uncertainty_at_zero(x: float, y: float) -> None:
    registry = UnitRegistry()
    a = Measurement(registry.Quantity(x, "meter"), 0.3)
    b = Measurement(registry.Quantity(y, "second"), 0.4)
    assert (a * b).error.magnitude == pytest.approx(math.hypot(y * 0.3, x * 0.4))
    assert (a * b.value).error.magnitude == pytest.approx(abs(y) * 0.3)


@pytest.mark.parametrize("y", [-7.0, 5.0])
def test_zero_numerator_uncertainty(y: float) -> None:
    registry = UnitRegistry()
    a = Measurement(registry.Quantity(0, "meter"), 0.3)
    b = Measurement(registry.Quantity(y, "second"), 0.4)
    assert (a / b).error.magnitude == pytest.approx(0.3 / abs(y))
    assert (a / b.value).error.magnitude == pytest.approx(0.3 / abs(y))
