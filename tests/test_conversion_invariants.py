"""Unit identity and conservation of the physical value across conversions."""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pytest
from pintrs import (
    DefinitionSyntaxError,
    DimensionalityError,
    LogarithmicQuantity,
    OffsetUnitCalculusError,
    UndefinedUnitError,
    UnitRegistry,
)
from pintrs.context import Context
from pintrs.numpy_support import ArrayQuantity
from pintrs.system import System

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Never

    from numpy.typing import NDArray
    from pintrs import Quantity


class _WritableArray(Protocol):
    @property
    def magnitude(self) -> NDArray[np.float32] | NDArray[np.float64]: ...

    def __setitem__(self, index: int | slice, value: object) -> None: ...


def test_distinct_exponent_bits_separate_units(ureg: UnitRegistry) -> None:
    """Neighboring exponents must remain distinct in sets and comparisons."""
    a = ureg.meter**0.5
    b = ureg.meter ** math.nextafter(0.5, 1)
    assert a != b
    assert len({a, b}) == 2


def test_dimension_check_preserves_small_differences(ureg: UnitRegistry) -> None:
    """Even a one-bit difference in dimension powers prevents conversion."""
    quantity = ureg.Quantity(1, "meter ** 0.5")
    with pytest.raises(DimensionalityError):
        quantity.to(f"meter ** {math.nextafter(0.5, 1)}")


def test_target_unit_retains_its_power(ureg: UnitRegistry) -> None:
    """Converting through a unit object must preserve a near-integer exponent."""
    exponent = math.nextafter(1.0, 0)
    target = ureg.meter**exponent
    assert str(target) == f"meter ** {exponent}"
    with pytest.raises(DimensionalityError):
        ureg.Quantity(1, "meter").to(target)


def test_unit_identity_ignores_insertion_order(ureg: UnitRegistry) -> None:
    """Equal products have the same dictionary key even after cancellation."""
    a = (ureg.meter * ureg.second) / ureg.meter * ureg.meter
    b = ureg.meter * ureg.second
    assert a == b
    assert {a: 1}[b] == 1


@pytest.mark.parametrize(
    ("source", "value", "kelvin"),
    [
        ("log_kelvin", 3.0, 4.0),
        ("degC", 0.0, 273.15),
        ("kelvin * m / cm", 3.7315, 373.15),
    ],
)
def test_base_and_root_conversions(
    ureg: UnitRegistry, source: str, value: float, kelvin: float
) -> None:
    """Scalar, array and in-place conversions agree on the reference scale."""
    ureg.define("log_kelvin = 2 * kelvin; logbase: 2; logfactor: 3")
    quantity = ureg.Quantity(value, source)
    for result in (quantity.to_base_units(), quantity.to_root_units()):
        assert result.units == ureg.kelvin
        assert result.magnitude == pytest.approx(kelvin)
    quantity.ito_root_units()
    assert quantity.units == ureg.kelvin
    assert quantity.magnitude == pytest.approx(kelvin)
    array = ureg.Quantity(np.array([value]), source).to_base_units()
    assert array.units == ureg.kelvin
    np.testing.assert_allclose(array.magnitude, [kelvin])


@pytest.mark.parametrize(
    ("source", "target", "value", "expected"),
    [
        ("degC", "log_kelvin", 0.0, 3 * math.log2(273.15 / 2)),
        ("log_kelvin", "degC", 3.0, 4 - 273.15),
        ("degC", "kelvin * m / cm", 100.0, 3.7315),
        ("kelvin * m / cm", "degC", 3.7315, 100.0),
    ],
)
@pytest.mark.parametrize("shape", [(), (2,), (1, 2)])
def test_offset_survives_change_of_reference(
    *,
    ureg: UnitRegistry,
    source: str,
    target: str,
    value: float,
    expected: float,
    shape: tuple[int, ...],
) -> None:
    """Use a physical reference independent of the forward and reverse paths."""
    ureg.define("log_kelvin = 2 * kelvin; logbase: 2; logfactor: 3")
    magnitude = np.full(shape, value) if shape else value
    quantity = ureg.Quantity(magnitude, source)
    converted = quantity.to(target)
    np.testing.assert_allclose(converted.magnitude, expected, atol=1e-12)
    np.testing.assert_allclose(converted.m_as(source), magnitude, atol=1e-12)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("degC ** 2", "kelvin ** 2"),
        ("kelvin / meter", "degC / meter"),
        ("dBm / meter", "watt / meter"),
        ("watt ** 2", "dBm ** 2"),
    ],
)
def test_no_silent_linearization_of_compound_units(
    ureg: UnitRegistry, source: str, target: str
) -> None:
    """A product or power cannot silently discard an offset or logarithm."""
    with pytest.raises(OffsetUnitCalculusError):
        ureg.Quantity(1, source).to(target)


def test_in_place_conversion_is_atomic(ureg: UnitRegistry) -> None:
    """A rejected conversion cannot leave a partially changed quantity."""
    quantity = ureg.Quantity(273.15, "kelvin")
    with pytest.raises(OffsetUnitCalculusError):
        quantity.ito("degC * meter / centimeter")
    assert quantity.magnitude == 273.15
    assert quantity.units == ureg.kelvin
    quantity.ito("degC")
    assert quantity.magnitude == pytest.approx(0.0)
    assert quantity.units == ureg.degC


@pytest.mark.parametrize("value", [-4000.0, 4000.0])
def test_log_change_stays_in_range(ureg: UnitRegistry, value: float) -> None:
    """The log reading fits even when its power in watts cannot fit in a float."""
    assert ureg.Quantity(value, "dBW").m_as("dBm") == pytest.approx(value + 30)
    values = np.full((2, 1), value)
    np.testing.assert_allclose(ureg.Quantity(values, "dBW").m_as("dBm"), values + 30)


@pytest.mark.parametrize("dtype", ["complex64", "complex128", "clongdouble"])
def test_complex_dtype(ureg: UnitRegistry, dtype: str) -> None:
    """A logarithmic conversion preserves the input array's complex dtype."""
    ureg.define("log_kelvin = 2 * kelvin; logbase: 2; logfactor: 3")
    values = np.array([1 + 1j, 2 - 3j], dtype=dtype)
    result = ureg.Quantity(values, "degC").m_as("log_kelvin")
    assert np.asarray(result).dtype == values.dtype
    np.testing.assert_allclose(result, 3 * np.log2((values + 273.15) / 2), rtol=1e-6)


@pytest.mark.parametrize("reverse", [False, True])
def test_complex_logarithm_and_offset(ureg: UnitRegistry, *, reverse: bool) -> None:
    """The offset acts in root units even for non-real readings."""
    ureg.define("log_kelvin = 2 * kelvin; logbase: 2; logfactor: 3")
    temperature = np.array([0j, 1 + 1j, 10 - 2j])
    level = 3 * np.log2((temperature + 273.15) / 2)
    if reverse:
        quantity = ureg.Quantity(level, "log_kelvin")
        np.testing.assert_allclose(quantity.m_as("degC"), temperature, atol=1e-12)
    else:
        quantity = ureg.Quantity(temperature, "degC")
        np.testing.assert_allclose(quantity.m_as("log_kelvin"), level, atol=1e-12)


def test_complex_log_scale_keeps_unwrapped_phase(ureg: UnitRegistry) -> None:
    """A change of log reference preserves phases outside the principal branch."""
    values = np.array([4000 + 100j, -4000 - 100j])
    quantity = ureg.Quantity(values, "dBW")
    np.testing.assert_allclose(quantity.m_as("dBm"), values + 30)


@pytest.mark.parametrize(
    ("source", "magnitude", "expected"),
    [("degC", 25, 298.15), ("dB", 20, 100), ("dBm", 30, 1)],
)
@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("to_unprefixed", ()),
        ("ito_unprefixed", ()),
        ("to_preferred", ()),
        ("ito_preferred", ()),
        ("to_preferred", (["second"],)),
        ("ito_preferred", (["second"],)),
    ],
)
def test_special_units_on_base_fallback(
    *,
    ureg: UnitRegistry,
    source: str,
    magnitude: float,
    expected: float,
    method: str,
    args: tuple[list[str], ...],
) -> None:
    """Every fallback to root units must evaluate the complete source scale."""
    quantity = ureg.Quantity(magnitude, source)
    result = getattr(quantity, method)(*args)
    if method.startswith("ito"):
        assert result is None
        result = quantity
    assert result.units == ureg.Quantity(magnitude, source).to_base_units().units
    assert result.magnitude == pytest.approx(expected)


def test_logarithmic_casts(ureg: UnitRegistry) -> None:
    """Numerical casts use the physical dimensionless ratio."""
    quantity = ureg.Quantity(20, "dB")
    assert float(quantity) == pytest.approx(100.0)
    assert int(quantity) == 100
    with pytest.raises(DimensionalityError):
        float(ureg.Quantity(20, "dBm"))


def test_preferred_order_and_short_circuit(ureg: UnitRegistry) -> None:
    """Stop at the first compatible unit, including before unknown names."""
    quantity = ureg.Quantity(0, "degC")
    target = quantity.to_preferred(["second", "degF", "kelvin", "unknown_xyz"])
    assert target.units == ureg.degF
    assert target.magnitude == pytest.approx(32.0)


def test_shared_reference_survives_failure(ureg: UnitRegistry) -> None:
    """All aliases of a Python object observe a completed conversion together."""
    quantity = ureg.Quantity(1, "km")
    alias = quantity
    with pytest.raises(DimensionalityError):
        alias.ito("second")
    assert quantity.magnitude == 1
    assert quantity.units == ureg.km
    alias.ito("meter")
    assert quantity.magnitude == 1000
    assert quantity.units == ureg.meter


@pytest.mark.parametrize(
    ("value", "unit", "number"),
    [(1.0, "dimensionless", 1), (20.0, "dB", 100), (25.0, "percent", 0.25)],
)
def test_numeric_hash_contract(
    *, ureg: UnitRegistry, value: float, unit: str, number: float
) -> None:
    """A number and an equal quantity must be interchangeable dictionary keys."""
    quantity = ureg.Quantity(value, unit)
    assert quantity == number
    lookup: dict[object, str] = {quantity: "present"}
    assert lookup[number] == "present"


def test_signed_zero_quantity_hash(ureg: UnitRegistry) -> None:
    """The sign of zero cannot affect dictionary lookup."""
    positive = ureg.Quantity(0.0, "meter")
    negative = ureg.Quantity(-0.0, "centimeter")
    assert positive == negative
    assert {positive: "zero"}[negative] == "zero"


def test_exact_quantity_keys(ureg: UnitRegistry) -> None:
    """Equality is exact even when readings fit within one epsilon."""
    one = ureg.Quantity(1.0, "meter")
    adjacent = ureg.Quantity(math.nextafter(1.0, 0), "meter")
    assert one != adjacent
    assert len({one, adjacent}) == 2
    assert ureg.Quantity(float(2**53), "dimensionless") != 2**53 + 1


def test_array_ito_constructor_error_is_atomic(
    ureg: UnitRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed unit lookup must leave all aliases in the original state."""
    quantity = ureg.Quantity(np.array([[1.0, 2.0]]), "meter")
    assert isinstance(quantity, ArrayQuantity)
    magnitude, unit = quantity.magnitude, quantity.units

    def fail(_registry: UnitRegistry, _name: str) -> None:
        raise ValueError("unit construction failed")

    monkeypatch.setattr(type(ureg), "Unit", fail)
    with pytest.raises(ValueError, match="unit construction failed"):
        quantity.ito("centimeter")
    assert quantity.magnitude is magnitude
    assert quantity.units is unit
    assert vars(quantity)["_units_str"] == "meter"


@pytest.mark.parametrize("factor", ["1 2", "2x3", "(1+2", "4)"])
def test_prefix_rejects_partial_factor(ureg: UnitRegistry, factor: str) -> None:
    """Malformed expressions cannot silently register a different factor."""
    with pytest.raises(DefinitionSyntaxError):
        ureg.define(f"malformed- = {factor}")
    with pytest.raises(UndefinedUnitError):
        ureg.Quantity(1, "malformedmeter")


def test_prefix_negative_exponent_in_expression(ureg: UnitRegistry) -> None:
    """Keep the sign of a scientific exponent after a unary minus."""
    ureg.define("scaled- = 2 + (-1e-3 * 2)")
    assert ureg.Quantity(1, "scaledmeter").m_as("meter") == pytest.approx(1.998)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((30.0, "dBm"), (0.0, "dBW")),
        ((10.0, "dB"), (1.0, "Bel")),
        ((4000.0, "dB"), (400.0, "B")),
    ],
)
def test_logarithmic_keys(left: tuple[float, str], right: tuple[float, str]) -> None:
    """A change of reference must preserve dictionary lookup."""
    a, b = LogarithmicQuantity(*left), LogarithmicQuantity(*right)
    assert a == b
    assert {a: 1}[b] == 1
    assert a <= b <= a


def test_absolute_power_and_relative_level_are_distinct() -> None:
    """A ratio alone cannot identify a power without a reference."""
    ratio = LogarithmicQuantity(0, "dB")
    power = LogarithmicQuantity(0, "dBm")
    assert ratio != power
    with pytest.raises(TypeError, match="relative level"):
        _ = ratio < power


def test_compound_quantity_hash_ignores_factor_order(ureg: UnitRegistry) -> None:
    """Different binary64 multiplication orders must not separate equal keys."""
    a = ureg.Quantity(1, "inch * hour * mile")
    b = ureg.Quantity(1, "inch * mile * hour")
    assert a == b
    assert {a: 1}[b] == 1


@pytest.mark.parametrize(
    ("magnitude", "source", "target", "expected"),
    [
        (0.0, "degC", "kelvin", 273.15),
        (30.0, "dBm", "watt", 1.0),
        (1.0, "watt", "dBm", 30.0),
    ],
)
def test_system_conversion_preserves_physical_value(
    ureg: UnitRegistry, magnitude: float, source: str, target: str, expected: float
) -> None:
    """System preferences must apply the complete transform in both directions."""
    system = System()
    system.add_rule(str(ureg.get_dimensionality(source)), target)
    result, label = system.convert(ureg, magnitude, source)
    assert label == target
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("value", [-20.0, -5.0, 0.0])
def test_decibels_compare_to_zero_as_ratios(ureg: UnitRegistry, value: float) -> None:
    """Ratios below one remain positive, including when written in dB."""
    q = ureg.Quantity(value, "dB")
    assert q > 0
    assert not q <= 0


@pytest.mark.parametrize(
    ("value", "source", "target"),
    [(0.1, "degC", "kelvin"), (100.0, "degF", "degC"), (2.54, "m/s", "km/h")],
)
def test_order_and_equality_agree(
    ureg: UnitRegistry, value: float, source: str, target: str
) -> None:
    """A comparison must be independent of which operand is on the left."""
    x = ureg.Quantity(value, source)
    y = x.to(target)
    assert (x < y) == (y > x)
    assert (y < x) == (x > y)
    assert (x == y) == (x <= y <= x)
    assert (x == y) == (x >= y >= x)


def test_order_preserves_integer_precision(ureg: UnitRegistry) -> None:
    """Python integers can differ even when conversion to float loses the bit."""
    boundary = 2**53
    q = ureg.Quantity(float(boundary), "")
    assert q < boundary + 1
    assert not q >= boundary + 1


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize(
    ("source", "target", "value", "expected"),
    [("degC", "kelvin", 0.0, 273.15), ("dBm", "W", 30.0, 1.0), ("W", "dBm", 1.0, 30.0)],
)
def test_array_assignment_converts_readings(
    ureg: UnitRegistry,
    *,
    native: bool,
    source: str,
    target: str,
    value: float,
    expected: float,
) -> None:
    """A stored reading must mean the same thing as its source."""
    dtype = np.float64 if native else np.float32
    q = cast("_WritableArray", ureg.Quantity(np.zeros(3, dtype=dtype), target))
    q[0] = ureg.Quantity(value, source)
    assert q.magnitude[0] == pytest.approx(expected)
    for source_dtype in (np.float32, np.float64):
        q[1:] = ureg.Quantity(np.full(2, value, dtype=source_dtype), source)
        np.testing.assert_allclose(q.magnitude, expected, rtol=1e-6)
    with pytest.raises(DimensionalityError):
        q[0] = ureg.Quantity(1, "meter")
    np.testing.assert_allclose(q.magnitude, expected, rtol=1e-6)


@pytest.mark.parametrize("native", [True, False])
def test_assign_bare_ratios_in_decibels(ureg: UnitRegistry, native: bool) -> None:
    """Bare values denote linear ratios for dimensionless arrays."""
    q = cast(
        "_WritableArray",
        ureg.Quantity(np.zeros(3, dtype=np.float64 if native else np.float32), "dB"),
    )
    q[0] = 100.0
    q[1:] = [0.1, 10.0]
    np.testing.assert_allclose(q.magnitude, [20.0, -10.0, 10.0])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1eV", 1.0),
        ("eV", 1.0),
        ("electron_volt", 1.0),
        ("-1.25eV", -1.25),
        ("5E-4eV", 5e-4),
        ("2e+3eV", 2000.0),
    ],
)
def test_unit_initial_e_requires_exponent_digits(
    ureg: UnitRegistry, text: str, expected: float
) -> None:
    """Only treat e as an exponent marker if signed or unsigned digits follow."""
    for q in (ureg.Quantity(text), ureg.parse_expression(text), ureg(text)):
        assert q.m_as("electron_volt") == pytest.approx(expected)


def test_user_defined_unit_initial_uppercase_e(ureg: UnitRegistry) -> None:
    """An adjacent E-prefixed symbol can start a unit even after a fraction."""
    ureg.define("example_length = 2 * meter = ExampleLen")
    assert ureg.Quantity(".5ExampleLen").m_as("meter") == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("unit", "display"),
    [
        ("kg / m / s", "[mass] / [length] / [time]"),
        ("1 / m / s", "1 / [length] / [time]"),
        ("kg * A / m / s ** 2", "[current] * [mass] / [length] / [time] ** 2"),
    ],
)
def test_dimensionality_preserves_each_denominator(
    ureg: UnitRegistry, unit: str, display: str
) -> None:
    """Reading left to right must preserve every negative exponent."""
    assert str(ureg.Quantity(1, unit).dimensionality) == display
    assert str(ureg.get_dimensionality(unit)) == display


@pytest.mark.parametrize(
    ("reading", "unit", "expected"),
    [
        (1000.0, "kg", "megagram"),
        (-1000.0, "km", "megameter"),
        (0.001, "km", "meter"),
        (1000.0, "degC", "degC"),
        (1000.0, "dBm", "dBm"),
    ],
)
def test_compact_uses_a_resolved_scale(
    ureg: UnitRegistry, reading: float, unit: str, expected: str
) -> None:
    """Compaction must never invent a double prefix or rescale an offset."""
    result = ureg.Quantity(reading, unit).to_compact()
    assert result.units == ureg.Unit(expected)
    assert result.m_as(unit) == pytest.approx(reading)


def test_compact_checks_the_registry_before_accepting_a_prefix(
    ureg: UnitRegistry,
) -> None:
    """A direct definition can override the guessed SI prefix."""
    ureg.define("kilometer = 2 * second")
    result = ureg.Quantity(1000, "meter").to_compact()
    assert result.m_as("meter") == pytest.approx(1000.0)


def test_array_iteration_propagates_numpy_error(ureg: UnitRegistry) -> None:
    """A NumPy subclass may raise when Rust asks it for a scalar."""

    class Unreadable(np.ndarray[tuple[int, ...], np.dtype[np.float64]]):
        def __getitem__(self, key: object, /) -> Never:
            raise ValueError(f"unreadable index {key}")

    data = np.array([3.0, 4.0])
    # The factory coerces ndarray subclasses, so invoke its native class directly.
    native = cast(
        "Callable[[object, str], Iterable[object]]", type(ureg.Quantity(data, "m"))
    )
    q = native(data.view(Unreadable), "m")
    with pytest.raises(ValueError, match="unreadable index 0"):
        list(q)


@pytest.mark.parametrize("spelling", ["μs", "µs", "us", "mus", "mcs", "microseconds"])
def test_microsecond_spellings_are_time(ureg: UnitRegistry, spelling: str) -> None:
    """An inferred plural of a length alias cannot hide a time prefix."""
    assert ureg.Quantity(1, spelling).m_as("second") == pytest.approx(1e-6)
    assert ureg.get_dimensionality(spelling) == ureg.second.dimensionality
    assert ureg.Quantity(1, "μ").m_as("meter") == pytest.approx(1e-6)


def test_runtime_alias_does_not_shadow_prefixed_seconds(ureg: UnitRegistry) -> None:
    """The same rule applies to user-defined prefixes and aliases."""
    ureg.define("testprefix- = 4 = zpu-")
    ureg.define("testlength = 3 * meter = symtest = zpu")
    assert ureg.Quantity(1, "zpu").m_as("meter") == pytest.approx(3.0)
    assert ureg.Quantity(1, "zpus").m_as("second") == pytest.approx(4.0)
    assert ureg.Quantity(1, "testlengths").m_as("meter") == pytest.approx(3.0)


def test_autoplural_preserves_previously_defined_name(ureg: UnitRegistry) -> None:
    """An explicit definition has priority over another unit's inferred plural."""
    ureg.define("testaliass = 4 * second")
    ureg.define("testalias = 2 * meter")
    assert ureg.Quantity(1, "testaliass").m_as("second") == pytest.approx(4.0)
    assert ureg.Quantity(1, "testalias").m_as("meter") == pytest.approx(2.0)


@pytest.mark.parametrize("text", ["m/(s", "m)", "kg/(m*(s**2)", ")m(", "µs*(m))"])
def test_unbalanced_unit_expression_is_rejected(ureg: UnitRegistry, text: str) -> None:
    """A missing or premature close must never silently change the target unit."""
    q = ureg.Quantity(3.0, "m")
    with pytest.raises(DefinitionSyntaxError):
        q.ito(text)
    assert q.magnitude == 3.0
    assert q.units == ureg.meter
    with pytest.raises(DefinitionSyntaxError):
        ureg.Unit(text)
    with pytest.raises(DefinitionSyntaxError):
        ureg.define(f"malformedunit = {text}")
    assert "malformedunit" not in ureg


def test_nested_grouping_works_through_definition_and_conversion(
    ureg: UnitRegistry,
) -> None:
    """A nested denominator must retain the grouping of every factor."""
    ureg.define("testpressure = kg / (m * (s ** 2))")
    assert ureg.Quantity(2.0, "testpressure").m_as("Pa") == pytest.approx(2.0)


@pytest.mark.parametrize("key", ["offset", "logbase", "logfactor"])
@pytest.mark.parametrize("value", ["", "(1+2", "2 3", "2**"])
def test_failed_attribute_is_reported(ureg: UnitRegistry, key: str, value: str) -> None:
    """An invalid field must not silently turn a custom unit into a linear one."""
    with pytest.raises(DefinitionSyntaxError):
        ureg.define(f"badreading = 2 * kelvin = brdg; {key}: {value} = brokenalias")
    for spelling in ("badreading", "brdg", "brokenalias"):
        assert spelling not in ureg


def test_invalid_definition_stops_before_later_units(ureg: UnitRegistry) -> None:
    """An explicit definition reports the first error and stops the input stream."""
    with pytest.raises(DefinitionSyntaxError):
        ureg.define(
            "firstgood = 2 * meter\nbadreading = kelvin; offset: (\nlatergood = meter"
        )
    assert ureg.Quantity(1, "firstgood").m_as("meter") == 2
    assert "badreading" not in ureg
    assert "latergood" not in ureg


def test_bulk_load_skips_failed_numeric_fields(ureg: UnitRegistry) -> None:
    """Bulk loading can still use good definitions after a malformed entry."""
    ureg.load_definitions(
        "broken- = 1 2\nbadreading = kelvin; logbase: (\nlatergood = 2 * meter"
    )
    assert "brokenmeter" not in ureg
    assert "badreading" not in ureg
    assert ureg.Quantity(1, "latergood").m_as("meter") == 2


@pytest.mark.parametrize("op", ["**", "^"])
@pytest.mark.parametrize(
    "exponent", ["", "-", ".", "1e", "1e+", "1e-", "2.3.4", "second"]
)
def test_invalid_power_never_converts_as_first_power(
    ureg: UnitRegistry, op: str, exponent: str
) -> None:
    """A missing or invalid exponent must fail before conversion or registration."""
    target = f"meter {op} {exponent}"
    q = ureg.Quantity(3, "meter")
    original_units = q.units
    with pytest.raises(DefinitionSyntaxError):
        q.ito(target)
    assert q.units == original_units
    assert q.magnitude == 3
    with pytest.raises(DefinitionSyntaxError):
        ureg.Unit(f"({target}) / second")
    with pytest.raises(DefinitionSyntaxError):
        ureg.define(f"badpower = {target}")
    assert "badpower" not in ureg


@pytest.mark.parametrize("factor", ["1e", "1e-", "1e+", ".", "-.", "3.4.5"])
def test_invalid_coefficient_never_turns_into_one(
    ureg: UnitRegistry, factor: str
) -> None:
    """A failed token must not disappear from the middle of a relation."""
    with pytest.raises(DefinitionSyntaxError):
        ureg.define(f"badscale = 2 * {factor} * meter")
    assert "badscale" not in ureg


@pytest.mark.parametrize(("literal", "power"), [("-2", -2), ("1e-2", 0.01), ("2.", 2)])
def test_numeric_powers_keep_their_full_value(
    ureg: UnitRegistry, literal: str, power: float
) -> None:
    """The unit and definition parsers must agree on valid signed powers."""
    ureg.define(f"mypower = meter ** {literal}")
    assert ureg.Quantity(1, "mypower").m_as(ureg.meter**power) == 1
    assert ureg.Unit(f"meter ^ {literal}") == ureg.Unit("meter") ** power


@pytest.mark.parametrize(
    "target",
    [
        "2 * hour",
        "0 * hour",
        "-1 * hour",
        "hour / 2",
        "1e-3 * hour",
        "hour * (2 / 3)",
        "(2 * hour)**2 / hour",
        "(2 ** 3) * hour / 4",
    ],
)
def test_unit_only_input_rejects_an_uncancelled_scale(
    ureg: UnitRegistry, target: str
) -> None:
    """A units argument cannot absorb a change of magnitude."""
    q = ureg.Quantity(3600, "second")
    for parse in (ureg.Unit, ureg.parse_units, q.to, q.m_as, q.ito):
        with pytest.raises(DefinitionSyntaxError, match="scaling factor"):
            parse(target)
    with pytest.raises(DefinitionSyntaxError, match="scaling factor"):
        ureg.Quantity(1, target)
    assert q.units == ureg.second
    assert q.magnitude == 3600


@pytest.mark.parametrize(
    "target",
    [
        "2 / 2 * hour",
        "hour * (2 / 2)",
        "(2 * hour)**2 / (4 * hour)",
        "(2 * hour) / 2",
        "2 ** 0 * hour",
        "(4 ** -1) * hour * 4",
    ],
)
def test_unit_scale_can_cancel_across_groups(ureg: UnitRegistry, target: str) -> None:
    """Only the final numeric coefficient determines validity."""
    assert ureg.Unit(target) == ureg.hour
    assert ureg.Quantity(3600, "second").m_as(target) == 1


def test_definition_can_introduce_a_scale(ureg: UnitRegistry) -> None:
    """Definitions and quantity strings have a place for a magnitude."""
    ureg.define("double_hour = 2 * hour")
    assert ureg.Quantity(1, "double_hour").m_as("second") == 7200
    assert ureg.Quantity("2 hour").m_as("second") == 7200


@pytest.mark.parametrize("temporary", [True, False])
def test_failed_context_batch_preserves_outer_conversions(
    ureg: UnitRegistry, *, temporary: bool
) -> None:
    """An unknown later name must not leave the first transformation enabled."""
    wavelength = ureg.Quantity(500, "nanometer")
    with ureg.context(Context()):
        names = ("spectroscopy", "missing_for_atomicity")
        if temporary:
            with (
                pytest.raises(KeyError, match="missing_for_atomicity"),
                ureg.context(*names),
            ):
                pytest.fail("Unknown context was accepted")
        else:
            with pytest.raises(KeyError, match="missing_for_atomicity"):
                ureg.enable_contexts(*names)
        with pytest.raises(DimensionalityError):
            wavelength.to("hertz")


def test_exception_restores_outer_context(ureg: UnitRegistry) -> None:
    """Nested scope cleanup must survive an exception after activation."""
    wavelength = ureg.Quantity(500, "nanometer")
    with ureg.context(Context()):
        with pytest.raises(RuntimeError, match="abort"), ureg.context("spectroscopy"):
            wavelength.to("hertz")
            raise RuntimeError("abort")
        with pytest.raises(DimensionalityError):
            wavelength.to("hertz")


@pytest.mark.parametrize("value", [1, 2.5])
def test_first_quantity_respects_force_ndarray(value: float) -> None:
    """Constructor options apply before the first config property access."""
    registry = UnitRegistry(force_ndarray=True)
    quantity = registry.Quantity(value, "meter")
    assert isinstance(quantity.magnitude, np.ndarray)
    magnitude = cast("NDArray[np.int64] | NDArray[np.float64]", quantity.magnitude)
    assert magnitude.shape == ()
    assert magnitude.item() == value
    registry.force_ndarray = False
    assert isinstance(registry.Quantity(value, "meter").magnitude, float)


def test_registry_settings_have_instance_lifetime() -> None:
    """Discarded registries must not supply a successor's configuration."""
    for flag in (False, True, False, True):
        registry = UnitRegistry(force_ndarray_like=flag)
        assert registry.force_ndarray_like is flag
        assert registry.preprocessors == []
        registry.preprocessors.append(str.strip)
        del registry


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("pascal", {"[mass]": 1, "[length]": -1, "[time]": -2}),
        ("ohm", {"[length]": 2, "[mass]": 1, "[current]": -2, "[time]": -3}),
        (
            "watt / kelvin",
            {"[length]": 2, "[mass]": 1, "[temperature]": -1, "[time]": -3},
        ),
    ],
)
def test_all_denominator_dimensions_are_negative(
    ureg: UnitRegistry, name: str, expected: dict[str, int]
) -> None:
    for dimensions in (
        ureg.get_dimensionality(name),
        ureg.Quantity(1, name).dimensionality,
    ):
        assert cast("object", dimensions) == expected


@pytest.mark.parametrize(
    ("target", "expected"),
    [("mW", 2000.0), ("kilonewton", 0.002), ("bar", 0.00002), ("ohm", 2.0)],
)
def test_numeric_context_result_in_destination_base_units(
    ureg: UnitRegistry, target: str, expected: float
) -> None:
    def two_in_base_units(_registry: UnitRegistry, _value: object) -> float:
        return 2.0

    context = Context()
    context.add_transformation(
        "[length]", str(ureg.get_dimensionality(target)), two_in_base_units
    )
    with ureg.context(context):
        assert ureg.Quantity(1, "m").to(target).magnitude == pytest.approx(expected)


@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 3, 4)])
@pytest.mark.parametrize("axis", [None, -1, (0,), ()])
def test_product_raises_units_to_reduced_size(
    ureg: UnitRegistry, shape: tuple[int, ...], axis: int | tuple[int, ...] | None
) -> None:
    data = np.full(shape, 2.0)
    quantity = ureg.Quantity(data, "meter")
    count = (
        math.prod(shape)
        if axis is None
        else (
            shape[axis] if isinstance(axis, int) else math.prod(shape[i] for i in axis)
        )
    )
    expected = ureg.Unit("meter") ** count
    dispatched = cast("Callable[..., Quantity]", np.prod)
    for result in (quantity.prod(axis=axis), dispatched(quantity, axis=axis)):
        assert result.units == expected
        np.testing.assert_array_equal(result.magnitude, np.prod(data, axis=axis))


@pytest.mark.parametrize("native", [False, True])
def test_broadcast_alignment_precedes_array_arithmetic(
    ureg: UnitRegistry, native: bool
) -> None:
    left = ureg.Quantity(np.array([[0.0, 2.0]]), "meter")
    right = ureg.Quantity(
        np.array([1.0, 20.0], dtype=np.float64 if native else np.float32), "cm"
    )
    add = cast("Callable[..., Quantity]", np.add)
    subtract = cast("Callable[..., Quantity]", np.subtract)
    np.testing.assert_allclose(add(left, right).magnitude, [[0.01, 2.2]])
    np.testing.assert_allclose(subtract(left, right).magnitude, [[-0.01, 1.8]])


@pytest.mark.parametrize("native", [False, True])
def test_order_converts_absolute_temperatures(ureg: UnitRegistry, native: bool) -> None:
    left = ureg.Quantity(np.array([[0.0, 2.0]]), "degC")
    right = ureg.Quantity(
        np.array([1.0, 20.0], dtype=np.float64 if native else np.float32), "degF"
    )
    less = cast("Callable[..., NDArray[np.bool_]]", np.less)
    np.testing.assert_array_equal(left < right, [[False, False]])
    np.testing.assert_array_equal(less(left, right), [[False, False]])


@pytest.mark.parametrize(
    ("mask", "power"), [(False, 0), ([False, True, True], 2), (True, 3)]
)
def test_product_counts_selected_factors(
    ureg: UnitRegistry, mask: bool | list[bool], power: int
) -> None:
    data = np.full((2, 3), 2.0)
    quantity = ureg.Quantity(data, "meter")
    product = cast("Callable[..., Quantity]", np.prod)
    result = product(quantity, axis=1, where=mask)
    assert result.units == ureg.Unit("meter") ** power
    np.testing.assert_array_equal(result.magnitude, np.full(2, 2.0**power))


def test_incompatible_product_powers_leave_output_unchanged(ureg: UnitRegistry) -> None:
    quantity = ureg.Quantity(np.full((2, 2), 3.0), "meter")
    product = cast("Callable[..., Quantity]", np.prod)
    output = np.zeros(2)
    with pytest.raises(ValueError, match="different unit powers"):
        product(quantity, axis=1, where=[[True, False], [True, True]], out=output)
    np.testing.assert_array_equal(output, np.zeros(2))


@pytest.mark.parametrize("numeric", [Decimal, Fraction])
@pytest.mark.parametrize(
    ("start", "source", "target", "expected"),
    [
        (0, "degC", "kelvin", 273.15),
        (32, "degF", "degC", 0.0),
        (0, "dBm", "W", 0.001),
        (1, "W", "dBm", 30.0),
        (0, "degC", None, 273.15),
        (0, "dBm", None, 0.001),
    ],
)
def test_generic_conversions_preserve_physical_value(
    numeric: type[Decimal] | type[Fraction],
    start: int,
    source: str,
    target: str | None,
    expected: float,
) -> None:
    registry = UnitRegistry(non_int_type=numeric)
    q = registry.Quantity(numeric(start), source)
    result = q.to_base_units() if target is None else q.to(target)
    magnitude: object = result.magnitude
    assert isinstance(magnitude, numeric)
    assert float(magnitude) == pytest.approx(expected)


def test_generic_affine_input_preserves_precision() -> None:
    registry = UnitRegistry(non_int_type=Decimal)
    magnitude = Decimal("1.234567890123456789012345")
    result = registry.Quantity(magnitude, "degC").to("kelvin")
    assert result.magnitude == magnitude + Decimal("273.15")


@pytest.mark.parametrize("numeric", [Decimal, Fraction])
@pytest.mark.parametrize(
    ("a", "source", "b", "target"),
    [
        ("1", "m", "100", "cm"),
        ("0", "degC", "273.15", "kelvin"),
        ("0", "dBm", "0.001", "W"),
        ("1", "m * s", "1", "s * m"),
    ],
)
def test_generic_equivalent_keys(
    numeric: type[Decimal] | type[Fraction], a: str, source: str, b: str, target: str
) -> None:
    registry = UnitRegistry(non_int_type=numeric)
    x = registry.Quantity(numeric(a), source)
    y = registry.Quantity(numeric(b), target)
    assert x == y
    assert y == x
    assert not x < y
    assert not x > y
    assert x <= y
    assert x >= y
    assert hash(x) == hash(y)
    assert {x: 1}[y] == 1


@pytest.mark.parametrize("numeric", [Decimal, Fraction])
def test_generic_incompatible_keys(numeric: type[Decimal] | type[Fraction]) -> None:
    registry = UnitRegistry(non_int_type=numeric)
    x = registry.Quantity(numeric(0), "meter")
    y = registry.Quantity(numeric(0), "second")
    assert x != y
    with pytest.raises(DimensionalityError):
        _ = x < y
