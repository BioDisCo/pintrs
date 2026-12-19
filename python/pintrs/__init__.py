"""pintrs - Fast Rust-based Python extension for physical unit manipulation."""

# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false, reportAttributeAccessIssue=false, reportUnnecessaryIsInstance=false, reportUnnecessaryComparison=false

from __future__ import annotations

import contextlib
import functools
import math
import operator
import sys
from typing import TYPE_CHECKING

from pintrs import _core as _core_module
from pintrs._core import (
    DefinitionSyntaxError,
    OffsetUnitCalculusError,
    PintError,
    RedefinitionError,
    UndefinedUnitError,
    Unit,
    UnitRegistry,
)
from pintrs._core import DimensionalityError as _RustDimensionalityError


# Preserve Pint's positional exception-constructor signature.
def _dim_error_init(  # noqa: PLR0913, PLR0917
    self: _RustDimensionalityError,
    units1: object = "",
    units2: object = "",
    dim1: str = "",
    dim2: str = "",
    extra_msg: str = "",
) -> None:
    # Rust raises with a single pre-formatted message string; mark it so __str__
    # can pass it through unchanged.
    is_raw = (
        isinstance(units1, str)
        and not units2
        and not dim1
        and not dim2
        and not extra_msg
    )
    if is_raw:
        self._raw_msg = units1  # type: ignore[attr-defined]
    else:
        self._raw_msg = None  # type: ignore[attr-defined]
    self.units1 = units1  # type: ignore[attr-defined]
    self.units2 = units2  # type: ignore[attr-defined]
    self.dim1 = dim1  # type: ignore[attr-defined]
    self.dim2 = dim2  # type: ignore[attr-defined]
    self.extra_msg = extra_msg  # type: ignore[attr-defined]


def _dim_error_str(self: _RustDimensionalityError) -> str:
    raw = getattr(self, "_raw_msg", None)
    if raw is not None:
        return raw
    dim1 = getattr(self, "dim1", "")
    dim2 = getattr(self, "dim2", "")
    if dim1 or dim2:
        d1 = f" ({dim1})"
        d2 = f" ({dim2})"
    else:
        d1 = ""
        d2 = ""
    return (
        f"Cannot convert from '{getattr(self, 'units1', '')}'{d1} to "
        f"'{getattr(self, 'units2', '')}'{d2}{getattr(self, 'extra_msg', '')}"
    )


_RustDimensionalityError.__init__ = _dim_error_init  # type: ignore[assignment]
_RustDimensionalityError.__str__ = _dim_error_str  # type: ignore[assignment]
DimensionalityError = _RustDimensionalityError
from pintrs._core import (  # noqa: E402
    Quantity as _RustQuantity,
)
from pintrs.context import ActiveContexts, Context  # noqa: E402


class _QuantityMeta(type):
    """Metaclass that makes isinstance(array_quantity, Quantity) return True."""

    def __instancecheck__(cls, instance: object) -> bool:
        if isinstance(instance, _RustQuantity):
            return True
        try:
            from pintrs.numpy_support import ArrayQuantity  # noqa: PLC0415

            if type.__instancecheck__(ArrayQuantity, instance):
                return True
        except ImportError:
            pass
        try:
            from pintrs._core import RustArrayQuantity  # noqa: PLC0415

            return isinstance(instance, RustArrayQuantity)
        except ImportError:
            return False

    def __subclasscheck__(cls, subclass: type) -> bool:
        if issubclass(subclass, _RustQuantity):
            return True
        try:
            from pintrs.numpy_support import ArrayQuantity  # noqa: PLC0415

            if issubclass(subclass, ArrayQuantity):
                return True
        except (ImportError, TypeError):
            pass
        try:
            from pintrs._core import RustArrayQuantity  # noqa: PLC0415

            return issubclass(subclass, RustArrayQuantity)
        except (ImportError, TypeError):
            return False

    def __getattr__(cls, name: str) -> Any:
        return getattr(_RustQuantity, name)


class Quantity(metaclass=_QuantityMeta):  # type: ignore[misc]
    """Proxy for isinstance checks that includes both scalar and array quantities.

    Do not instantiate directly; use UnitRegistry.Quantity() instead.
    Delegates attribute access to _RustQuantity for compatibility.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        # Array-like and complex magnitudes need array dispatch (the registry
        # handles both); real scalars/strings build the Rust scalar quantity.
        if args and (_is_array_like(args[0]) or isinstance(args[0], complex)):
            return get_application_registry().Quantity(*args, **kwargs)
        return _RustQuantity(*args, **kwargs)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        pass

    def __class_getitem__(cls, item: Any) -> Any:
        return cls


from pintrs.definitions import (  # noqa: E402
    build_groups_from_definitions,
    build_systems_from_definitions,
)
from pintrs.group import Group, _build_builtin_groups  # noqa: E402
from pintrs.logarithmic import LogarithmicQuantity  # noqa: E402
from pintrs.numpy_support import ArrayQuantity as _PyArrayQuantity  # noqa: E402
from pintrs.pandas_support import PintArray, PintDtype  # noqa: E402
from pintrs.system import System  # noqa: E402

try:
    from pintrs._core import RustArrayQuantity as _RustArrayQuantity
except ImportError:
    _RustArrayQuantity = None  # type: ignore[assignment,misc]

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any


def _make_array_quantity(
    magnitude: Any,
    units: str,
    registry: Any = None,
) -> Any:
    """Use Rust for 1D float64 arrays, preserving all other dtypes in Python."""
    if _RustArrayQuantity is not None:
        try:
            import numpy as np  # noqa: PLC0415

            arr = np.asarray(magnitude)
            if arr.ndim == 1 and arr.dtype == np.float64:
                return _RustArrayQuantity(arr, units, registry)
        except (TypeError, ValueError):
            pass
    return _PyArrayQuantity(magnitude, units, registry)


ArrayQuantity = _PyArrayQuantity  # public name for isinstance checks

__all__ = [
    "ArrayQuantity",
    "Context",
    "DefinitionSyntaxError",
    "DimensionalityError",
    "Group",
    "LogarithmicQuantity",
    "Measurement",
    "OffsetUnitCalculusError",
    "PintArray",
    "PintDtype",
    "PintError",
    "Quantity",
    "RedefinitionError",
    "System",
    "UndefinedUnitError",
    "Unit",
    "UnitRegistry",
    "check",
    "get_application_registry",
    "make_quantity",
    "set_application_registry",
    "wraps",
]
from importlib.metadata import version as _metadata_version  # noqa: E402

__version__ = _metadata_version("pintrs")
sys.modules.setdefault("_core", _core_module)

# --- Application registry singleton ---

_application_registry: UnitRegistry | None = None
_original_define = UnitRegistry.define


def set_application_registry(ureg: UnitRegistry) -> None:
    """Set the application-wide default registry."""
    global _application_registry  # noqa: PLW0603
    _application_registry = ureg


def get_application_registry() -> UnitRegistry:
    """Get the application-wide default registry, creating one if needed."""
    global _application_registry  # noqa: PLW0603
    if _application_registry is None:
        _application_registry = UnitRegistry()
        _ensure_registry_initialized(_application_registry)
    return _application_registry


# --- UnitRegistry.__call__ and parse_expression with preprocessors ---


_original_parse_expression = UnitRegistry.parse_expression
_original_parse_units = UnitRegistry.parse_units


def _ureg_parse_expression_with_preprocessors(self: Any, expr: str) -> Any:
    """Apply preprocessors before parsing."""
    cfg = _get_config(self)
    for preprocessor in cfg.get("preprocessors", []):
        expr = preprocessor(expr)
    return _original_parse_expression(self, expr)


def _ureg_parse_units_with_preprocessors(self: Any, expr: str) -> Any:
    """Apply preprocessors before parsing units."""
    cfg = _get_config(self)
    for preprocessor in cfg.get("preprocessors", []):
        expr = preprocessor(expr)
    return _original_parse_units(self, expr)


UnitRegistry.parse_expression = _ureg_parse_expression_with_preprocessors  # type: ignore[attr-defined,assignment]
UnitRegistry.parse_units = _ureg_parse_units_with_preprocessors  # type: ignore[attr-defined,assignment]


def _ureg_call(self: Any, input_string: str, **kwargs: Any) -> Any:
    """Make UnitRegistry callable: ureg('m/s') -> parse_expression('m/s')."""
    return self.parse_expression(input_string, **kwargs)


UnitRegistry.__call__ = _ureg_call  # type: ignore[attr-defined]


# --- Decorators ---


def wraps(
    ureg: UnitRegistry,
    ret: str | Unit | None,
    args: tuple[str | Unit | None, ...] | None = None,
    strict: bool = True,  # noqa: ARG001
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to wrap a function for automatic unit conversion.

    Args:
        ureg: The unit registry to use.
        ret: The return unit (or None for dimensionless).
        args: Tuple of expected argument units (or None for no conversion).
        strict: If True, raise on incompatible units. Currently ignored.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*values: Any) -> Any:
            new_args: list[Any] = []
            if args is not None:
                for val, unit_spec in zip(values, args, strict=False):
                    if unit_spec is None:
                        if isinstance(val, Quantity):
                            new_args.append(val.magnitude)
                        else:
                            new_args.append(val)
                    else:
                        unit_str = str(unit_spec)
                        if isinstance(val, Quantity):
                            new_args.append(val.m_as(unit_str))
                        else:
                            new_args.append(val)
                new_args.extend(values[len(args) :])
            else:
                new_args = list(values)

            result = func(*new_args)

            if ret is not None:
                return ureg.Quantity(result, str(ret))
            return result

        return wrapper

    return decorator


def check(
    ureg: UnitRegistry,  # noqa: ARG001
    *args: str | None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to check argument dimensions before calling.

    Args:
        ureg: The unit registry to use.
        args: Expected dimensionality strings for each argument (or None to skip).
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*values: Any) -> Any:
            for val, expected_dim in zip(values, args, strict=False):
                if expected_dim is None:
                    continue
                if not isinstance(val, Quantity):
                    msg = f"Expected Quantity, got {type(val).__name__}"
                    raise DimensionalityError(msg)
                if not val.check(expected_dim):
                    msg = (
                        f"Argument has dimensionality {val.dimensionality}, "
                        f"expected {expected_dim}"
                    )
                    raise DimensionalityError(msg)
            return func(*values)

        return wrapper

    return decorator


# --- GenericQuantity (for Decimal, Fraction, and other non-float magnitudes) ---


class GenericQuantity:
    """A Quantity whose magnitude is a non-float type (Decimal, Fraction, etc.).

    Uses Rust-backed Unit for unit tracking, but keeps magnitude in Python
    to preserve the original type.
    """

    def __init__(
        self,
        magnitude: Any,
        units: str,
        registry: UnitRegistry | None = None,
    ) -> None:
        self._magnitude = magnitude
        self._units_str = units
        self._registry: UnitRegistry = registry or UnitRegistry()
        self._unit_obj: Unit = self._registry.Unit(units)

    @property
    def magnitude(self) -> Any:
        return self._magnitude

    @property
    def m(self) -> Any:
        return self._magnitude

    @property
    def units(self) -> Unit:
        return self._unit_obj

    @property
    def u(self) -> Unit:
        return self._unit_obj

    @property
    def dimensionality(self) -> str:
        return str(self._unit_obj.dimensionality)

    @property
    def dimensionless(self) -> bool:
        return bool(self._unit_obj.dimensionless)

    def to(self, units: str) -> GenericQuantity:
        if self._units_str == units:
            return GenericQuantity(self._magnitude, units, self._registry)
        mag_type = type(self._magnitude)
        if self._registry._is_log_unit(self._units_str) or self._registry._is_log_unit(
            units
        ):
            value = self._registry.convert(
                float(self._magnitude), self._units_str, units
            )
            return GenericQuantity(mag_type(str(value)), units, self._registry)
        factor = self._registry._get_conversion_factor(self._units_str, units)
        new_mag = self._magnitude * mag_type(str(factor))
        if self._registry._is_non_multiplicative(
            self._units_str
        ) or self._registry._is_non_multiplicative(units):
            # Keep the reading in its native type, even for an affine change of origin.
            offset = self._registry.convert(0.0, self._units_str, units)
            new_mag = new_mag + mag_type(str(offset))
        return GenericQuantity(new_mag, units, self._registry)

    def to_base_units(self) -> GenericQuantity:
        _, unit_str = self._registry._get_root_units(self._units_str)
        return self.to(unit_str)

    def to_root_units(self) -> GenericQuantity:
        return self.to_base_units()

    def is_compatible_with(self, other: str | GenericQuantity | Quantity) -> bool:
        scalar = self._registry._scalar_quantity(1.0, self._units_str)
        if isinstance(other, str):
            return bool(scalar.is_compatible_with(other))
        if isinstance(other, GenericQuantity):
            return bool(scalar.is_compatible_with(other._units_str))
        return bool(scalar.is_compatible_with(other))  # pyright: ignore[reportArgumentType]

    def __add__(self, other: Any) -> GenericQuantity:
        if isinstance(other, GenericQuantity):
            if other._units_str != self._units_str:
                other = other.to(self._units_str)
            return GenericQuantity(
                self._magnitude + other._magnitude,
                self._units_str,
                self._registry,
            )
        return GenericQuantity(
            self._magnitude + other,
            self._units_str,
            self._registry,
        )

    def __radd__(self, other: Any) -> GenericQuantity:
        return self.__add__(other)

    def __sub__(self, other: Any) -> GenericQuantity:
        if isinstance(other, GenericQuantity):
            if other._units_str != self._units_str:
                other = other.to(self._units_str)
            return GenericQuantity(
                self._magnitude - other._magnitude,
                self._units_str,
                self._registry,
            )
        return GenericQuantity(
            self._magnitude - other,
            self._units_str,
            self._registry,
        )

    def __rsub__(self, other: Any) -> GenericQuantity:
        result = self.__sub__(other)
        return GenericQuantity(
            -result._magnitude,
            result._units_str,
            result._registry,
        )

    def __mul__(self, other: Any) -> GenericQuantity:
        if isinstance(other, GenericQuantity):
            new_units = str(self._unit_obj * other._unit_obj)
            return GenericQuantity(
                self._magnitude * other._magnitude,
                new_units,
                self._registry,
            )
        return GenericQuantity(
            self._magnitude * other,
            self._units_str,
            self._registry,
        )

    def __rmul__(self, other: Any) -> GenericQuantity:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> GenericQuantity:
        if isinstance(other, GenericQuantity):
            new_units = str(self._unit_obj / other._unit_obj)
            return GenericQuantity(
                self._magnitude / other._magnitude,
                new_units,
                self._registry,
            )
        return GenericQuantity(
            self._magnitude / other,
            self._units_str,
            self._registry,
        )

    def __rtruediv__(self, other: Any) -> GenericQuantity:
        inv_units = str(
            self._registry.Unit("dimensionless") / self._unit_obj,
        )
        return GenericQuantity(
            other / self._magnitude,
            inv_units,
            self._registry,
        )

    def __pow__(self, exp: Any) -> GenericQuantity:
        new_units = str(self._unit_obj ** float(exp))
        return GenericQuantity(
            self._magnitude**exp,
            new_units,
            self._registry,
        )

    def __neg__(self) -> GenericQuantity:
        return GenericQuantity(-self._magnitude, self._units_str, self._registry)

    def __abs__(self) -> GenericQuantity:
        return GenericQuantity(abs(self._magnitude), self._units_str, self._registry)

    def _comparison_key(self) -> tuple[Unit, Any]:
        base = self.to_base_units()
        return base._unit_obj, base._magnitude

    def __eq__(self, other: object) -> bool:
        if isinstance(other, GenericQuantity):
            return self._comparison_key() == other._comparison_key()
        return False

    def _compare(self, other: Any, op: Callable[[Any, Any], bool]) -> bool:
        if isinstance(other, GenericQuantity):
            unit, x = self._comparison_key()
            other_unit, y = other._comparison_key()
            if unit != other_unit:
                raise DimensionalityError(self._units_str, other._units_str)
            return op(x, y)
        return op(self._magnitude, other)

    def __lt__(self, other: Any) -> bool:
        return self._compare(other, operator.lt)

    def __le__(self, other: Any) -> bool:
        return self._compare(other, operator.le)

    def __gt__(self, other: Any) -> bool:
        return self._compare(other, operator.gt)

    def __ge__(self, other: Any) -> bool:
        return self._compare(other, operator.ge)

    def __float__(self) -> float:
        return float(self._magnitude)

    def __int__(self) -> int:
        return int(self._magnitude)

    def __bool__(self) -> bool:
        return bool(self._magnitude)

    def __repr__(self) -> str:
        return f"<Quantity({self._magnitude}, '{self._units_str}')>"

    def __str__(self) -> str:
        return f"{self._magnitude} {self._units_str}"

    def __format__(self, spec: str) -> str:
        if not spec:
            return str(self)
        # Delegate unit formatting to the Rust Unit
        q = self._registry._scalar_quantity(float(self._magnitude), self._units_str)
        return format(q, spec)

    def __hash__(self) -> int:
        return hash(self._comparison_key())

    def __reduce__(self) -> tuple[Any, ...]:
        return (GenericQuantity, (self._magnitude, self._units_str))

    def check(self, dimension: str) -> bool:
        return bool(
            self._registry._scalar_quantity(1.0, self._units_str).check(dimension),
        )


# --- Measurement ---


class Measurement:
    """A quantity with an associated uncertainty.

    This provides basic pint.Measurement compatibility.
    """

    def __init__(
        self,
        value: Quantity | float,
        error: Quantity | float,
        units: str | None = None,
    ) -> None:
        if isinstance(value, Quantity):
            self._value = value
        elif units is not None:
            self._value = Quantity(float(value), units)
        else:
            self._value = Quantity(float(value), "dimensionless")

        if isinstance(error, Quantity):
            src = str(error.units)
            dst = str(self._value.units)
            registry = self._value._registry
            if registry._is_log_unit(src) or registry._is_log_unit(dst):
                self._error = abs(error.to(dst).magnitude)
            else:
                self._error = abs(
                    error.magnitude * registry._get_conversion_factor(src, dst)
                )
        else:
            self._error = abs(float(error))

    @property
    def value(self) -> Quantity:
        """The central value."""
        return self._value

    @property
    def error(self) -> Quantity:
        """The uncertainty as a Quantity."""
        return self._value._registry.Quantity(self._error, str(self._value.units))

    @property
    def magnitude(self) -> float:
        """The magnitude of the central value."""
        return self._value.magnitude

    @property
    def units(self) -> Unit:
        """The units."""
        return self._value.units

    @property
    def rel(self) -> float:
        """Relative error."""
        if self._value.magnitude == 0:
            return float("inf")
        return abs(self._error / self._value.magnitude)

    def __repr__(self) -> str:
        mag = self._value.magnitude
        units = self._value.units
        return f"<Measurement({mag}, {self._error}, '{units}')>"

    def __str__(self) -> str:
        return f"{self._value.magnitude} +/- {self._error} {self._value.units}"

    def __add__(self, other: Measurement | Quantity | float) -> Measurement:
        if isinstance(other, Measurement):
            new_val = self._value + other._value  # pyright: ignore[reportOperatorIssue]
            new_err = math.hypot(
                self._convert_error(new_val.units), other._convert_error(new_val.units)
            )
            return Measurement(new_val, new_err)
        if isinstance(other, Quantity):
            return Measurement(self._value + other, self._error)  # pyright: ignore[reportOperatorIssue]
        if isinstance(other, (int, float)):
            return Measurement(self._value + other, self._error)  # pyright: ignore[reportOperatorIssue]
        return NotImplemented

    def __radd__(self, other: Quantity | float) -> Measurement:
        return self.__add__(other)

    def __sub__(self, other: Measurement | Quantity | float) -> Measurement:
        if isinstance(other, Measurement):
            new_val = self._value - other._value  # pyright: ignore[reportOperatorIssue]
            new_err = math.hypot(
                self._convert_error(new_val.units), other._convert_error(new_val.units)
            )
            return Measurement(new_val, new_err)
        if isinstance(other, Quantity):
            return Measurement(self._value - other, self._error)  # pyright: ignore[reportOperatorIssue]
        if isinstance(other, (int, float)):
            return Measurement(self._value - other, self._error)  # pyright: ignore[reportOperatorIssue]
        return NotImplemented

    def __rsub__(self, other: Quantity | float) -> Measurement:
        if isinstance(other, Quantity):
            new_val = other - self._value  # pyright: ignore[reportOperatorIssue]
            return Measurement(new_val, self._convert_error(new_val.units))
        if isinstance(other, (int, float)):
            return Measurement(other - self._value, self._error)  # pyright: ignore[reportOperatorIssue]
        return NotImplemented

    def _convert_error(self, target: str | Unit) -> float:
        """Transform a difference without translating it by an affine offset."""
        src = str(self._value.units)
        dst = str(target)
        if src == dst:
            return self._error
        registry = self._value._registry
        if registry._is_log_unit(src) or registry._is_log_unit(dst):
            # A nonlinear scale needs both endpoints of the interval.
            base = self._value.magnitude
            hi = registry.Quantity(base + self._error, src).to(dst).magnitude
            lo = self._value.to(dst).magnitude
            return abs(hi - lo)
        return abs(self._error * registry._get_conversion_factor(src, dst))

    def to(self, units: str | Unit) -> Measurement:
        """Convert the measurement to other (compatible) units."""
        return Measurement(self._value.to(units), self._convert_error(units))

    def to_base_units(self) -> Measurement:
        """Convert the measurement to base units."""
        new_val = self._value.to_base_units()
        return Measurement(new_val, self._convert_error(str(new_val.units)))

    def to_root_units(self) -> Measurement:
        """Convert the measurement to root units."""
        new_val = self._value.to_root_units()
        return Measurement(new_val, self._convert_error(str(new_val.units)))

    def __mul__(self, other: Measurement | Quantity | float) -> Measurement:
        if isinstance(other, Measurement):
            new_val = self._value * other._value  # pyright: ignore[reportOperatorIssue]
            new_err = math.hypot(
                self._error * other.magnitude, self.magnitude * other._error
            )
            return Measurement(new_val, new_err)
        if isinstance(other, Quantity):
            new_val = self._value * other  # pyright: ignore[reportOperatorIssue]
            return Measurement(new_val, self._error * abs(other.magnitude))
        if isinstance(other, (int, float)):
            return Measurement(self._value * other, self._error * abs(other))  # pyright: ignore[reportOperatorIssue]
        return NotImplemented

    def __rmul__(self, other: float) -> Measurement:
        return self.__mul__(other)

    def __truediv__(self, other: Measurement | Quantity | float) -> Measurement:
        if isinstance(other, Measurement):
            new_val = self._value / other._value  # pyright: ignore[reportOperatorIssue]
            new_err = math.hypot(self._error, new_val.magnitude * other._error) / abs(
                other.magnitude
            )
            return Measurement(new_val, new_err)
        if isinstance(other, Quantity):
            new_val = self._value / other  # pyright: ignore[reportOperatorIssue]
            return Measurement(new_val, self._error / abs(other.magnitude))
        if isinstance(other, (int, float)):
            return Measurement(self._value / other, self._error / abs(other))  # pyright: ignore[reportOperatorIssue]
        return NotImplemented

    def __rtruediv__(self, other: float) -> Measurement:
        if isinstance(other, (int, float)):
            new_val = other / self._value  # pyright: ignore[reportOperatorIssue]
            new_err = abs(new_val.magnitude) * self.rel
            return Measurement(new_val, new_err)
        return NotImplemented


# --- Delta temperature units ---
# These are temperature differences, not absolute temperatures.
# In pint, adding two absolute temperatures is an error;
# only delta + absolute or delta + delta is valid.

_DELTA_UNIT_DEFS = [
    "delta_degree_Celsius = kelvin; offset: 0 = delta_degC = delta_°C",
    "delta_degree_Fahrenheit = 5 / 9 * kelvin; offset: 0 = delta_degF = delta_°F",
    "delta_degree_Rankine = 5 / 9 * kelvin; offset: 0 = delta_degR",
    "delta_degree_Reaumur = 5 / 4 * kelvin; offset: 0 = delta_degRe",
    # Delta (difference) forms of logarithmic units, so e.g. `dB - dB` is a
    # delta rather than mislabelled as an absolute decibel.
    "delta_decibel = 1 = delta_dB",
    "delta_neper = 1 = delta_Np",
]

_OFFSET_UNITS = frozenset(
    {
        "degree_Celsius",
        "degree_Fahrenheit",
        "degree_Rankine",
        "degree_Reaumur",
    }
)


def _register_delta_units(ureg: UnitRegistry) -> None:
    """Register delta temperature units on a registry."""
    for defn in _DELTA_UNIT_DEFS:
        with contextlib.suppress(RedefinitionError, DefinitionSyntaxError):
            ureg.define(defn)


# --- Group & System ---
# Imported from pintrs.group and pintrs.system


def _is_array_like(value: Any) -> bool:
    """Check if value is a numpy array or array-like (not a scalar/string)."""
    try:
        import numpy as np  # noqa: PLC0415

        return isinstance(value, (np.ndarray, list)) and not isinstance(value, str)
    except ImportError:
        return False


def make_quantity(
    ureg: UnitRegistry,
    value: Any,
    units: str | None = None,
) -> Any:
    """Create a Quantity, using ArrayQuantity for numpy arrays."""
    if _is_array_like(value) and ArrayQuantity is not None:
        units_str = units if units is not None else "dimensionless"
        return _make_array_quantity(value, units_str, ureg)
    return ureg.Quantity(value, units)


# --- Monkey-patch UnitRegistry with Python-level methods ---


def _denominator_parts(denominator: str) -> list[str]:
    # The Rust formatter repeats "/" before each denominator factor.
    return denominator.replace("/", "*").split("*")


class _Dimensionality(dict):  # type: ignore[type-arg]
    """Dict-like dimensionality object for pint compatibility.

    Pint returns UnitsContainer({'[length]': 1, '[time]': -1}) from
    .dimensionality. This class parses pintrs's string representation
    into the same dict-like interface.
    """

    def __init__(self, dim_string: str) -> None:
        super().__init__()
        self._string = dim_string
        if dim_string in ("dimensionless", "[]", "") or not dim_string:
            return
        normalized = dim_string.replace(" ", "").replace("**", "^")
        if "/" in normalized:
            num, den = normalized.split("/", 1)
        else:
            num, den = normalized, ""
        for part in num.split("*"):
            if not part or part in ("1", "[]"):
                continue
            if "^" in part:
                name, exp = part.split("^", 1)
                self[name] = float(exp)
            else:
                self[part] = 1.0
        for part in _denominator_parts(den):
            if not part or part == "1":
                continue
            if "^" in part:
                name, exp = part.split("^", 1)
                self[name] = -float(exp)
            else:
                self[part] = -1.0

    def __str__(self) -> str:
        return self._string

    def __repr__(self) -> str:
        return self._string

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(frozenset(self.items()))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self._string == other
        return super().__eq__(other)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str) and item not in dict.keys(self):
            return item in self._string
        return super().__contains__(item)

    def __bool__(self) -> bool:
        return len(self) > 0


def _parse_dimensionality(dim_string: str) -> _Dimensionality:
    """Parse a dimensionality string into a dict-like object."""
    return _Dimensionality(dim_string)


def _make_dimensionality_property(original: Any) -> property:
    """Wrap a Rust `dimensionality` (a string) as a `_Dimensionality` property.

    The three Rust classes (`Quantity`, `Unit`, `RustArrayQuantity`) share the
    identical compat shim; this builds it from each one's original descriptor.
    """

    def _getter(self: Any) -> _Dimensionality:
        return _parse_dimensionality(original.__get__(self))

    return property(_getter)


_RustQuantity.dimensionality = _make_dimensionality_property(  # type: ignore[attr-defined,assignment]
    _RustQuantity.dimensionality  # type: ignore[attr-defined]
)
Unit.dimensionality = _make_dimensionality_property(  # type: ignore[attr-defined,assignment]
    Unit.dimensionality  # type: ignore[attr-defined]
)

if _RustArrayQuantity is not None:
    _RustArrayQuantity.dimensionality = _make_dimensionality_property(  # type: ignore[attr-defined,union-attr]
        _RustArrayQuantity.dimensionality  # type: ignore[attr-defined,union-attr]
    )
    _RustArrayQuantity.__array_priority__ = 21  # type: ignore[attr-defined,union-attr]

    def _raq_array_ufunc(
        self: Any,  # noqa: ARG001  # self is in *inputs
        ufunc: Any,
        method: str,
        *inputs: Any,
        **kwargs: Any,
    ) -> Any:
        """Handle numpy ufuncs on RustArrayQuantity."""
        if method != "__call__":
            return NotImplemented
        import numpy as _np  # noqa: PLC0415

        # Convert RustArrayQuantity inputs to Python ArrayQuantity
        converted = []
        for inp in inputs:
            if _RustArrayQuantity is not None and isinstance(inp, _RustArrayQuantity):
                converted.append(
                    _PyArrayQuantity(_np.asarray(inp.m), inp._units_str, inp._REGISTRY)
                )
            else:
                converted.append(inp)
        # Dispatch on the first operand that implements the ufunc protocol; a
        # bare scalar (e.g. the base in ``power(2, array_quantity)``) does not,
        # so converted[0] is not always a valid handler.
        handler = next((c for c in converted if isinstance(c, _PyArrayQuantity)), None)
        if handler is None:
            return NotImplemented
        return handler.__array_ufunc__(ufunc, method, *converted, **kwargs)

    _RustArrayQuantity.__array_ufunc__ = _raq_array_ufunc  # type: ignore[attr-defined,union-attr]

    def _raq_to_py(obj: Any) -> Any:
        """Wrap a RustArrayQuantity as the Python ArrayQuantity for shared op logic."""
        import numpy as _np  # noqa: PLC0415

        if _RustArrayQuantity is not None and isinstance(obj, _RustArrayQuantity):
            return _PyArrayQuantity(_np.asarray(obj.m), obj._units_str, obj._REGISTRY)
        return obj

    def _make_raq_binop(method_name: str) -> Any:
        # Route operators the Rust array type lacks (bare scalar +/-, %, //, **,
        # divmod, ordered comparisons) and the ones that previously used raw
        # scaled magnitudes through the Python ArrayQuantity, which converts
        # dimensionless-scaled values to base units (issue #5 parity).
        def _binop(self: Any, other: Any) -> Any:
            return getattr(_raq_to_py(self), method_name)(_raq_to_py(other))

        _binop.__name__ = method_name
        return _binop

    for _raq_method in (
        "__radd__",
        "__rsub__",
        "__mod__",
        "__rmod__",
        "__floordiv__",
        "__rfloordiv__",
        "__divmod__",
        "__rdivmod__",
        "__pow__",
        "__rpow__",
        "__matmul__",
        "__rmatmul__",
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
    ):
        setattr(_RustArrayQuantity, _raq_method, _make_raq_binop(_raq_method))

    def _make_raq_additive(orig: Any, method_name: str) -> Any:
        def _binop(self: Any, other: Any) -> Any:
            result = orig(self, other)
            if result is NotImplemented:
                return getattr(_raq_to_py(self), method_name)(_raq_to_py(other))
            # Preserve the Python ArrayQuantity result and its full array API.
            # Only the input wrappers are eliminated on the native path.
            return _PyArrayQuantity(result.m, self._units_str, self._REGISTRY)

        _binop.__name__ = method_name
        return _binop

    for _raq_additive in ("__add__", "__sub__"):
        setattr(
            _RustArrayQuantity,
            _raq_additive,
            _make_raq_additive(
                getattr(_RustArrayQuantity, _raq_additive), _raq_additive
            ),
        )

    def _make_raq_binop_fast(orig: Any, method_name: str) -> Any:
        # mul/div have a fast Rust path for scalar/ndarray/quantity operands; only
        # bare lists/tuples (which the Rust path rejects) fall back to Python.
        def _binop(self: Any, other: Any) -> Any:
            if isinstance(other, (list, tuple)):
                return getattr(_raq_to_py(self), method_name)(other)
            result = orig(self, other)
            if result is NotImplemented:
                return getattr(_raq_to_py(self), method_name)(_raq_to_py(other))
            return result

        _binop.__name__ = method_name
        return _binop

    for _raq_fast in ("__mul__", "__rmul__", "__truediv__", "__rtruediv__"):
        _raq_orig = getattr(_RustArrayQuantity, _raq_fast, None)
        if _raq_orig is not None:
            setattr(
                _RustArrayQuantity,
                _raq_fast,
                _make_raq_binop_fast(_raq_orig, _raq_fast),
            )

    def _make_raq_method(method_name: str) -> Any:
        # Delegate (non-mutating) array methods the Rust array type lacks to the
        # Python ArrayQuantity, coercing array-quantity arguments to keep units.
        def _method(self: Any, *args: Any, **kwargs: Any) -> Any:
            coerced = tuple(_raq_to_py(a) for a in args)
            return getattr(_raq_to_py(self), method_name)(*coerced, **kwargs)

        _method.__name__ = method_name
        return _method

    for _raq_named in ("clip", "dot", "searchsorted", "conjugate", "conj", "prod"):
        if not hasattr(_RustArrayQuantity, _raq_named):
            setattr(_RustArrayQuantity, _raq_named, _make_raq_method(_raq_named))

    try:
        from pintrs.numpy_support import (
            _dispatch_array_function as _numpy_dispatch,
        )
    except ImportError:
        _numpy_dispatch = None  # type: ignore[assignment]

    if _numpy_dispatch is not None:

        def _raq_array_function(
            self: Any,  # noqa: ARG001
            func: Any,
            types: tuple[type, ...],
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            assert _numpy_dispatch is not None
            return _numpy_dispatch(func, types, args, kwargs)

        _RustArrayQuantity.__array_function__ = _raq_array_function  # type: ignore[attr-defined,union-attr]
        _RustQuantity.__array_function__ = _raq_array_function  # type: ignore[attr-defined]


def _rq_array_ufunc(
    self: Any,
    ufunc: Any,
    method: str,
    *inputs: Any,
    **kwargs: Any,
) -> Any:
    """Handle numpy ufuncs (np.sin, np.exp, np.log, ...) on a scalar Quantity.

    The scalar Rust ``Quantity`` does not implement the ufunc protocol itself,
    so without this numpy falls back to looking for a ``.sin()``/``.exp()``
    method on the object and raises ``TypeError``. We delegate to the
    ``ArrayQuantity`` ufunc machinery, which already handles ``ScalarQuantity``
    inputs and unit checking and returns a scalar ``Quantity`` for scalar
    results.
    """
    if method != "__call__":
        return NotImplemented
    import numpy as _np  # noqa: PLC0415

    host = _PyArrayQuantity(
        _np.asarray(self.magnitude),
        str(self.units),
        self._registry,
    )
    return host.__array_ufunc__(ufunc, method, *inputs, **kwargs)


_RustQuantity.__array_ufunc__ = _rq_array_ufunc  # type: ignore[attr-defined]


def _q_REGISTRY(self: Any) -> UnitRegistry:  # noqa: N802
    return self._registry  # type: ignore[no-any-return]


_RustQuantity._REGISTRY = property(_q_REGISTRY)  # type: ignore[attr-defined]


def _u_REGISTRY(self: Any) -> UnitRegistry:  # noqa: N802
    return self._registry  # type: ignore[no-any-return]


Unit._REGISTRY = property(_u_REGISTRY)  # type: ignore[attr-defined]

_original_unit_mul = Unit.__mul__
_original_unit_rmul = Unit.__rmul__


def _unit_array_mul(self: Any, other: Any) -> Any:
    """Unit * array -> ArrayQuantity."""
    arr = _to_arr(other) if _np_cached is not None else None
    if arr is not None:
        _ensure_multiplicative(self._registry, str(self))
        return _make_array_quantity(arr, str(self), self._registry)
    return _original_unit_mul(self, other)


def _unit_array_rmul(self: Any, other: Any) -> Any:
    """array * Unit -> ArrayQuantity."""
    arr = _to_arr(other) if _np_cached is not None else None
    if arr is not None:
        _guard_reflected_operand(self._registry, str(self), other)
        return _make_array_quantity(arr, str(self), self._registry)
    return _original_unit_rmul(self, other)


_original_unit_truediv = Unit.__truediv__
_original_unit_rtruediv = Unit.__rtruediv__


def _unit_array_truediv(self: Any, other: Any) -> Any:
    """Unit / array -> ArrayQuantity."""
    arr = _to_arr(other) if _np_cached is not None else None
    if arr is not None:
        return _make_array_quantity(1.0 / arr, str(self), self._registry)
    return _original_unit_truediv(self, other)


def _unit_array_rtruediv(self: Any, other: Any) -> Any:
    """number / Unit -> Quantity, array / Unit -> ArrayQuantity."""
    if isinstance(other, (int, float)):
        inv_units = self**-1
        return _RustQuantity(other, str(inv_units))
    arr = _to_arr(other) if _np_cached is not None else None
    if arr is not None:
        inv_u = self**-1
        return _make_array_quantity(arr, str(inv_u), self._registry)
    return _original_unit_rtruediv(self, other)


Unit.__mul__ = _unit_array_mul  # type: ignore[attr-defined,assignment]
Unit.__rmul__ = _unit_array_rmul  # type: ignore[attr-defined,assignment]
Unit.__truediv__ = _unit_array_truediv  # type: ignore[attr-defined,assignment]
Unit.__rtruediv__ = _unit_array_rtruediv  # type: ignore[attr-defined,assignment]
Unit.__array_priority__ = 22  # type: ignore[attr-defined]  # higher than ndarray (0) and Quantity (21)


_original_get_dimensionality = UnitRegistry.get_dimensionality


def _ureg_get_dimensionality_compat(self: Any, unit: str) -> _Dimensionality:
    dim_str: str = _original_get_dimensionality(self, unit)
    return _parse_dimensionality(dim_str)


UnitRegistry.get_dimensionality = _ureg_get_dimensionality_compat  # type: ignore[attr-defined,assignment]


def _ureg_wraps(
    self: UnitRegistry,
    ret: str | Unit | None,
    args: tuple[str | Unit | None, ...] | None = None,
    strict: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to wrap a function for automatic unit conversion."""
    return wraps(self, ret, args, strict)


def _ureg_check(
    self: UnitRegistry,
    *args: str | None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to check argument dimensions before calling."""
    return check(self, *args)


def _ureg_measurement(
    self: UnitRegistry,
    value: float,
    error: float,
    units: str | None = None,
) -> Measurement:
    """Create a Measurement."""
    if units is not None:
        q = self.Quantity(value, units)
    else:
        q = self.Quantity(value, "dimensionless")
    return Measurement(q, error)  # pyright: ignore[reportArgumentType]


def _ureg_setup_matplotlib(
    self: UnitRegistry,  # noqa: ARG001
    enable: bool = True,
) -> None:
    """Enable or disable matplotlib integration for pintrs Quantities."""
    from pintrs.matplotlib_support import setup_matplotlib  # noqa: PLC0415

    setup_matplotlib(enable)


def _ensure_registry_initialized(ureg: UnitRegistry) -> None:
    """Lazily register delta units and other extras on a registry."""
    if not ureg._initialized:
        _register_delta_units(ureg)
        ureg._initialized = True


def _get_active_contexts(ureg: UnitRegistry) -> ActiveContexts:
    """Get or create the ActiveContexts for a registry."""
    ctx = ureg._contexts
    if ctx is None:
        ctx = ActiveContexts()
        ureg._contexts = ctx
    return ctx


@contextlib.contextmanager
def _ureg_context(
    self: UnitRegistry,
    *contexts: str | Context,
    **kwargs: Any,  # noqa: ARG001
) -> Any:
    """Context manager that temporarily enables contexts."""
    _ensure_registry_initialized(self)
    active = _get_active_contexts(self)
    prev_state = getattr(_context_state, "current", None)
    with active(*contexts):
        _context_state.current = (self, active)
        try:
            yield
        finally:
            _context_state.current = prev_state


def _ureg_add_context(
    self: UnitRegistry,  # noqa: ARG001
    context: Context,
) -> None:
    """Register a context with the registry."""
    if isinstance(context, Context):
        Context._REGISTRY[context.name] = context


def _ureg_remove_context(
    self: UnitRegistry,  # noqa: ARG001
    name: str,
) -> None:
    """Remove a context from the registry."""
    Context._REGISTRY.pop(name, None)


def _ureg_enable_contexts(
    self: UnitRegistry,
    *names: str,
    **kwargs: Any,  # noqa: ARG001
) -> None:
    """Enable contexts on the registry."""
    active = _get_active_contexts(self)
    active.enable(*names)
    _context_state.current = (self, active)


def _ureg_disable_contexts(
    self: UnitRegistry,
    *names: str,
) -> None:
    """Disable contexts on the registry."""
    active = _get_active_contexts(self)
    active.disable(*names)
    if active.active:
        _context_state.current = (self, active)
    elif getattr(_context_state, "current", None) == (self, active):
        _context_state.current = None


def _ureg_with_context(
    self: UnitRegistry,
    *names: str,
    **kwargs: Any,  # noqa: ARG001
) -> Any:
    """Context manager that temporarily enables contexts."""
    return _ureg_context(self, *names)


def _ureg_get_group(self: UnitRegistry, name: str) -> Group:
    """Get a unit group by name, building built-in groups if needed."""
    _ensure_registry_initialized(self)
    build_groups_from_definitions(self)
    _build_builtin_groups(self)
    grp = Group.get(name)
    if grp is None:
        grp = Group(name)
    return grp


def _ureg_get_system(self: UnitRegistry, name: str) -> System:
    """Get a unit system by name."""
    _ensure_registry_initialized(self)
    build_systems_from_definitions(self)
    sys = System.get(name)
    if sys is None:
        sys = System(name)
    return sys


def _ureg_parse_units_as_container(
    self: UnitRegistry,
    units: str,
) -> dict[str, float]:
    """Parse units into a container-like dict."""
    u = self.parse_units(units)
    return dict(u._units_dict())


def _ureg_parse_pattern(
    self: UnitRegistry,  # noqa: ARG001
    pattern: str,
    input_string: str,
) -> Any:
    """Stub for parse_pattern."""
    import re  # noqa: PLC0415

    return re.findall(pattern, input_string)


_EPSILON = 1e-10


def _ureg_pi_theorem(  # noqa: PLR0912
    self: UnitRegistry,
    quantities: dict[str, str | Any],
) -> list[dict[str, float]]:
    """Apply the Buckingham Pi theorem to find dimensionless groups.

    Args:
        quantities: Mapping of variable names to unit strings or Quantity objects.

    Returns:
        List of dicts mapping variable names to exponents forming
        dimensionless combinations.
    """
    if not quantities:
        return []

    names = list(quantities.keys())
    all_dims: set[str] = set()
    dim_maps: list[dict[str, float]] = []

    for val in quantities.values():
        if isinstance(val, str):
            unit_str = val
        elif hasattr(val, "units"):
            unit_str = str(val.units)
        else:
            unit_str = str(val)
        _factor, base_unit = self.get_base_units(unit_str)
        base_d = dict(base_unit._units_dict())
        dim_maps.append(base_d)
        all_dims.update(base_d.keys())

    if not all_dims:
        return [{name: 1.0} for name in names]

    dim_list = sorted(all_dims)
    n_vars = len(names)
    n_dims = len(dim_list)

    # Build the dimension matrix: rows = dimensions, cols = variables
    matrix = []
    for dim in dim_list:
        row = [dim_maps[j].get(dim, 0.0) for j in range(n_vars)]
        matrix.append(row)

    # Find null space using Gaussian elimination
    null_vectors = _null_space(matrix, n_dims, n_vars)

    result = []
    for vec in null_vectors:
        normalized_vec = vec
        for entry in normalized_vec:
            if abs(entry) > _EPSILON:
                if entry < 0:
                    normalized_vec = [-x for x in normalized_vec]
                break
        group = {}
        for i, name in enumerate(names):
            if abs(normalized_vec[i]) > _EPSILON:
                group[name] = normalized_vec[i]
        if group:
            result.append(group)

    return result


def _null_space(
    matrix: list[list[float]],
    n_rows: int,
    n_cols: int,
) -> list[list[float]]:
    """Compute null space of a matrix via Gaussian elimination.

    Args:
        matrix: n_rows x n_cols matrix.
        n_rows: Number of rows.
        n_cols: Number of columns.

    Returns:
        List of null space vectors (each of length n_cols).
    """
    # Augmented matrix for row reduction
    aug = [row[:] for row in matrix]

    pivot_cols: list[int] = []
    row_idx = 0

    for col in range(n_cols):
        # Find pivot
        pivot = None
        for r in range(row_idx, n_rows):
            if abs(aug[r][col]) > _EPSILON:
                pivot = r
                break
        if pivot is None:
            continue

        # Swap rows
        aug[row_idx], aug[pivot] = aug[pivot], aug[row_idx]

        # Scale pivot row
        scale = aug[row_idx][col]
        aug[row_idx] = [x / scale for x in aug[row_idx]]

        # Eliminate column
        for r in range(n_rows):
            if r != row_idx and abs(aug[r][col]) > _EPSILON:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[row_idx][c] for c in range(n_cols)]

        pivot_cols.append(col)
        row_idx += 1

    # Free variables are columns not in pivot_cols
    free_cols = [c for c in range(n_cols) if c not in pivot_cols]
    rank = len(pivot_cols)

    vectors = []
    for free_col in free_cols:
        vec = [0.0] * n_cols
        vec[free_col] = 1.0
        for i, pc in enumerate(pivot_cols):
            if i < rank:
                vec[pc] = -aug[i][free_col]
        vectors.append(vec)

    return vectors


# --- Context-aware conversion on Quantity ---

_original_quantity_to = _RustQuantity.to

# Thread-local storage for the active registry+contexts during context blocks
import threading  # noqa: E402

_context_state = threading.local()


def _get_context_registry() -> tuple[UnitRegistry, ActiveContexts] | None:
    """Get the currently active registry and contexts, if any."""
    return getattr(_context_state, "current", None)


def _quantity_to_with_context(self: Any, units: Any, *contexts: Any) -> Any:
    """Quantity.to() that supports contexts passed as positional args, and falls
    back to any contexts active from a ``with ureg.context(...)`` block."""
    if contexts:
        # `.to(target, "spectroscopy", ...)` — enable those contexts and retry.
        ureg = getattr(self, "_registry", None) or get_application_registry()
        with _ureg_context(ureg, *contexts):
            return _quantity_to_with_context(self, units)
    try:
        return _original_quantity_to(self, units)
    except DimensionalityError:
        state = _get_context_registry()
        if state is None:
            raise
        ureg, active = state
        if not active.active:
            raise
        src_dim = self.dimensionality
        dst_dim = ureg.get_dimensionality(units)
        result = active.find_transform(ureg, self, src_dim, dst_dim)
        if result is None:
            raise
        if hasattr(result, "to"):
            return result.to(units)
        _, base_unit = ureg.get_base_units(units)
        base_q = ureg.Quantity(float(result), base_unit)
        return _original_quantity_to(base_q, units)


_RustQuantity.to = _quantity_to_with_context  # type: ignore[attr-defined,assignment]

# Attach methods to UnitRegistry
UnitRegistry.wraps = _ureg_wraps  # type: ignore[attr-defined]
UnitRegistry.check = _ureg_check  # type: ignore[attr-defined]
UnitRegistry.Measurement = _ureg_measurement  # type: ignore[attr-defined]
UnitRegistry.setup_matplotlib = _ureg_setup_matplotlib  # type: ignore[attr-defined]
UnitRegistry.context = _ureg_context  # type: ignore[attr-defined]
UnitRegistry.add_context = _ureg_add_context  # type: ignore[attr-defined]
UnitRegistry.remove_context = _ureg_remove_context  # type: ignore[attr-defined]
UnitRegistry.enable_contexts = _ureg_enable_contexts  # type: ignore[attr-defined]
UnitRegistry.disable_contexts = _ureg_disable_contexts  # type: ignore[attr-defined]
UnitRegistry.with_context = _ureg_with_context  # type: ignore[attr-defined]
UnitRegistry.get_group = _ureg_get_group  # type: ignore[attr-defined]
UnitRegistry.get_system = _ureg_get_system  # type: ignore[attr-defined]
UnitRegistry.parse_units_as_container = _ureg_parse_units_as_container  # type: ignore[attr-defined]
UnitRegistry.parse_pattern = _ureg_parse_pattern  # type: ignore[attr-defined]
UnitRegistry.pi_theorem = _ureg_pi_theorem  # type: ignore[attr-defined]

# --- Per-registry configuration ---

_DEFAULT_CONFIG: dict[str, Any] = {
    "autoconvert_offset_to_baseunit": False,
    "autoconvert_to_preferred": False,
    "cache_folder": None,
    "case_sensitive": True,
    "default_as_delta": True,
    "default_system": "mks",
    "fmt_locale": None,
    "force_ndarray": False,
    "force_ndarray_like": False,
    "non_int_type": float,
    "separate_format_defaults": None,
    "preprocessors": [],
    "mpl_formatter": "{:P}",
}

_CONFIG_KEYS = frozenset(_DEFAULT_CONFIG)


def _initial_config(options: dict[str, Any]) -> dict[str, Any]:
    """Each registry gets its own default list of preprocessors."""
    return dict(_DEFAULT_CONFIG, preprocessors=[]) | options


def _get_config(ureg: UnitRegistry) -> dict[str, Any]:
    cfg = ureg._config
    if cfg is None:
        cfg = _initial_config(ureg._init_kwargs or {})
        ureg._config = cfg
    return cfg


def _make_config_property(name: str) -> property:
    def getter(self: UnitRegistry) -> Any:
        return _get_config(self)[name]

    def setter(self: UnitRegistry, value: Any) -> None:
        cfg = _get_config(self)
        cfg[name] = value

    return property(getter, setter)


for _cfg_name in _CONFIG_KEYS:
    setattr(UnitRegistry, _cfg_name, _make_config_property(_cfg_name))


def _ureg_set_fmt_locale(self: UnitRegistry, locale: str | None) -> None:
    """Set the locale for formatting."""
    _get_config(self)["fmt_locale"] = locale


UnitRegistry.set_fmt_locale = _ureg_set_fmt_locale  # type: ignore[attr-defined]


# --- Smart Quantity constructor (dispatches to ArrayQuantity for arrays) ---


def _is_duck_array(value: Any) -> bool:
    """Check if value is an array-like that should become ArrayQuantity."""
    try:
        import numpy as np  # noqa: PLC0415

        if isinstance(value, np.ndarray):
            return True
    except ImportError:
        pass
    if isinstance(value, (list, tuple)):
        return True
    if isinstance(value, _RustQuantity):
        return False
    return hasattr(value, "__array_function__") or hasattr(value, "__array_ufunc__")


def _ureg_quantity(self: UnitRegistry, value: Any, units: Any = None) -> Any:  # noqa: PLR0911
    """Create a Quantity, dispatching to ArrayQuantity for array-like inputs."""
    # Fast path: float/int scalar (most common case) -> straight to Rust
    vtype = type(value)
    cfg = _get_config(self)
    if (
        (vtype is float or vtype is int)
        and not cfg.get("force_ndarray")
        and cfg.get("non_int_type", float) is float
    ):
        return self._f64_quantity(
            float(value),
            str(units) if units is not None else None,
        )

    # Quantity(Quantity, new_units) -> convert (delegate to Rust)
    if vtype is Quantity:
        return self._scalar_quantity(value, str(units) if units is not None else None)

    # String parsing -> delegate to Rust
    if vtype is str:
        return self._scalar_quantity(value, None)

    # Complex scalar: the Rust scalar Quantity stores f64 only, so keep complex
    # magnitudes on the complex-capable (0-d) Python array backend.
    if isinstance(value, complex):
        import numpy as np  # noqa: PLC0415

        units_str = str(units) if units is not None else "dimensionless"
        return _make_array_quantity(np.asarray(value), units_str, self)

    from pintrs.numpy_support import ArrayQuantity as _PyAQ  # noqa: PLC0415

    # Quantity(ArrayQuantity/RustArrayQuantity, new_units) -> convert
    if isinstance(value, (_PyAQ,)) or (
        _RustArrayQuantity is not None and isinstance(value, _RustArrayQuantity)
    ):
        if units is not None:
            return value.to(str(units))
        return value

    # Quantity(Unit) -> Quantity(1, unit)
    if isinstance(value, Unit):
        return self._scalar_quantity(1.0, str(value))

    # Array-like -> ArrayQuantity
    if _is_duck_array(value):
        try:
            import numpy as np  # noqa: PLC0415

            units_str = str(units) if units is not None else "dimensionless"
            arr = np.asarray(value) if not isinstance(value, np.ndarray) else value
            return _make_array_quantity(arr, units_str, self)
        except ImportError:
            pass

    # force_ndarray: wrap scalar in 0-d array
    if cfg.get("force_ndarray"):
        try:
            import numpy as np  # noqa: PLC0415

            units_str = str(units) if units is not None else "dimensionless"
            return _make_array_quantity(np.asarray(value), units_str, self)
        except ImportError:
            pass

    # non_int_type: preserve Decimal/Fraction magnitudes
    non_int = cfg.get("non_int_type", float)
    if non_int is not float and isinstance(value, non_int):
        units_str = str(units) if units is not None else "dimensionless"
        return GenericQuantity(value, units_str, self)

    # Scalar -> Rust Quantity
    return self._scalar_quantity(value, str(units) if units is not None else None)


UnitRegistry.Quantity = _ureg_quantity  # type: ignore[attr-defined]

# --- Class references on UnitRegistry ---

UnitRegistry.Context = Context  # type: ignore[attr-defined]
UnitRegistry.Group = Group  # type: ignore[attr-defined]
UnitRegistry.System = System  # type: ignore[attr-defined]
UnitRegistry.UnitsContainer = _ureg_parse_units_as_container  # type: ignore[attr-defined]


# --- System lister (ureg.sys) ---


class _SystemLister:
    """Attribute-access lister for unit systems, matching pint's ureg.sys."""

    def __init__(self, ureg: UnitRegistry) -> None:
        self._ureg = ureg

    def __dir__(self) -> list[str]:
        return list(System._REGISTRY.keys())

    def __getattr__(self, name: str) -> System:
        return _ureg_get_system(self._ureg, name)

    def __repr__(self) -> str:
        return f"<SystemLister({list(System._REGISTRY.keys())})>"


def _ureg_sys_getter(self: UnitRegistry) -> _SystemLister:
    _ensure_registry_initialized(self)
    build_systems_from_definitions(self)
    return _SystemLister(self)


UnitRegistry.sys = property(_ureg_sys_getter)  # type: ignore[attr-defined,assignment]

# --- Formatter stub ---


class _Formatter:
    """Minimal formatter stub matching pint's Formatter interface."""

    def __init__(self) -> None:
        self.default_format: str = ""
        self.fmt_locale: str | None = None


def _ureg_formatter_getter(self: UnitRegistry) -> _Formatter:
    cfg = _get_config(self)
    f = _Formatter()
    f.fmt_locale = cfg["fmt_locale"]
    return f


UnitRegistry.formatter = property(_ureg_formatter_getter)  # type: ignore[attr-defined,assignment]


# --- Quantity: numpy-like properties and methods ---


def _q_ndim(self: Any) -> int:
    """Number of dimensions of the magnitude."""
    m = self.magnitude
    if hasattr(m, "ndim"):
        return m.ndim  # type: ignore[no-any-return]
    return 0


def _q_shape(self: Any) -> tuple[int, ...]:
    """Shape of the magnitude."""
    m = self.magnitude
    if hasattr(m, "shape"):
        return m.shape  # type: ignore[no-any-return]
    return ()


def _q_dtype(self: Any) -> Any:
    """Dtype of the magnitude."""
    m = self.magnitude
    if hasattr(m, "dtype"):
        return m.dtype
    try:
        import numpy as np  # noqa: PLC0415

        return np.dtype(type(m))
    except ImportError:
        return type(m)


def _q_real(self: Any) -> Any:
    """Real part of the quantity."""
    m = self.magnitude
    real_m = m.real if hasattr(m, "real") else m
    return self.__class__(real_m, str(self.units))


def _q_imag(self: Any) -> Any:
    """Imaginary part of the quantity."""
    m = self.magnitude
    imag_m = m.imag if hasattr(m, "imag") else 0
    return self.__class__(imag_m, str(self.units))


def _q_transpose(self: Any) -> Any:
    """Transpose of the magnitude."""
    m = self.magnitude
    if hasattr(m, "T"):
        return self.__class__(m.T, str(self.units))
    return self


_RustQuantity.ndim = property(_q_ndim)  # type: ignore[attr-defined,assignment]
_RustQuantity.shape = property(_q_shape)  # type: ignore[attr-defined,assignment]
_RustQuantity.dtype = property(_q_dtype)  # type: ignore[attr-defined,assignment]
_RustQuantity.real = property(_q_real)  # type: ignore[attr-defined,assignment]
_RustQuantity.imag = property(_q_imag)  # type: ignore[attr-defined,assignment]
_RustQuantity.T = property(_q_transpose)  # type: ignore[attr-defined,assignment]
_RustQuantity.force_ndarray = False  # type: ignore[attr-defined]
_RustQuantity.force_ndarray_like = False  # type: ignore[attr-defined]
_RustQuantity.__array_priority__ = 21  # type: ignore[attr-defined]  # higher than ndarray (0)


def _q_clip(self: Any, min: Any = None, max: Any = None) -> Any:  # noqa: A002
    """Clip magnitude values.

    A bare numeric bound on a dimensionless quantity is treated as a
    dimensionless value, so the quantity is compared in base units (issue #5).
    """
    units_str = str(self.units)
    factor = 1.0
    if (
        (min is not None or max is not None)
        and self.dimensionless
        and units_str not in ("", "dimensionless")
    ):
        factor = self._registry._get_conversion_factor(units_str, "dimensionless")
    if factor != 1.0:
        # Operate on the base value, then express the result back in self's units.
        base = self.magnitude * factor
        if hasattr(base, "clip"):
            clipped = base.clip(min, max)
        else:
            clipped = base
            if min is not None and clipped < min:
                clipped = min
            if max is not None and clipped > max:
                clipped = max
        return self.__class__(clipped / factor, units_str)
    m = self.magnitude
    if hasattr(m, "clip"):
        return self.__class__(m.clip(min, max), units_str)
    clipped = m
    if min is not None and clipped < min:
        clipped = min
    if max is not None and clipped > max:
        clipped = max
    return self.__class__(clipped, units_str)


def _q_dot(self: Any, other: Any) -> Any:
    """Dot product."""
    if hasattr(self.magnitude, "dot"):
        if hasattr(other, "magnitude"):
            return self.__class__(
                self.magnitude.dot(other.magnitude),
                str(self.units * other.units),
            )
        return self.__class__(self.magnitude.dot(other), str(self.units))
    msg = "Scalar quantities do not support dot product"
    raise AttributeError(msg)


def _q_prod(self: Any, axis: Any = None) -> Any:
    """Product of magnitude elements."""
    m = self.magnitude
    if hasattr(m, "prod"):
        return self.__class__(m.prod(axis=axis), str(self.units))
    return self


def _q_fill(self: Any, value: Any) -> None:
    """Fill magnitude with a scalar value."""
    m = self.magnitude
    if hasattr(m, "fill"):
        m.fill(value)
    else:
        msg = "Scalar quantities do not support fill"
        raise AttributeError(msg)


def _q_flat(self: Any) -> Any:
    """Flat iterator over magnitude values."""
    m = self.magnitude
    if hasattr(m, "flat"):
        for val in m.flat:
            yield self.__class__(val, str(self.units))
    else:
        yield self


def _q_put(self: Any, indices: Any, values: Any) -> None:
    """Set magnitude values at indices."""
    m = self.magnitude
    if hasattr(m, "put"):
        if hasattr(values, "magnitude"):
            values = values.magnitude
        m.put(indices, values)
    else:
        msg = "Scalar quantities do not support put"
        raise AttributeError(msg)


def _q_searchsorted(self: Any, v: Any, side: str = "left") -> Any:
    """Find indices for inserting values."""
    m = self.magnitude
    if hasattr(m, "searchsorted"):
        if hasattr(v, "magnitude"):
            v = v.to(str(self.units)).magnitude
        return m.searchsorted(v, side=side)
    msg = "Scalar quantities do not support searchsorted"
    raise AttributeError(msg)


def _q_tolist(self: Any) -> Any:
    """Convert magnitude to a Python list."""
    m = self.magnitude
    if hasattr(m, "tolist"):
        return m.tolist()
    return m


def _q_from_list(_cls: Any, lst: list[Any], units: str | None = None) -> Any:
    """Create a Quantity from a list of Quantities."""
    try:
        import numpy as np  # noqa: PLC0415
    except ImportError as e:
        msg = "from_list requires numpy"
        raise ImportError(msg) from e
    if not lst:
        return _make_array_quantity(np.array([]), units or "dimensionless")
    if units is None and hasattr(lst[0], "units"):
        units = str(lst[0].units)
    magnitudes = [q.to(units).magnitude if hasattr(q, "magnitude") else q for q in lst]
    return _make_array_quantity(np.array(magnitudes), units or "dimensionless")


def _q_from_sequence(cls: Any, seq: Any, units: str | None = None) -> Any:
    """Create a Quantity from a sequence of Quantities."""
    return _q_from_list(cls, list(seq), units)


_RustQuantity.clip = _q_clip  # type: ignore[attr-defined]
_RustQuantity.dot = _q_dot  # type: ignore[attr-defined]
_RustQuantity.prod = _q_prod  # type: ignore[attr-defined]
_RustQuantity.fill = _q_fill  # type: ignore[attr-defined]
_RustQuantity.flat = property(_q_flat)  # type: ignore[attr-defined,assignment]
_RustQuantity.put = _q_put  # type: ignore[attr-defined]
_RustQuantity.searchsorted = _q_searchsorted  # type: ignore[attr-defined]
_RustQuantity.tolist = _q_tolist  # type: ignore[attr-defined]
_RustQuantity.from_list = classmethod(_q_from_list)  # type: ignore[attr-defined,arg-type]
_RustQuantity.from_sequence = classmethod(_q_from_sequence)  # type: ignore[attr-defined,arg-type]


# --- Quantity: dask stubs ---


def _q_compute(self: Any, **kwargs: Any) -> Any:  # noqa: ARG001
    """Compute dask arrays. Returns self for non-dask magnitudes."""
    m = self.magnitude
    if hasattr(m, "compute"):
        return self.__class__(m.compute(), str(self.units))
    return self


def _q_persist(self: Any, **kwargs: Any) -> Any:  # noqa: ARG001
    """Persist dask arrays. Returns self for non-dask magnitudes."""
    m = self.magnitude
    if hasattr(m, "persist"):
        return self.__class__(m.persist(), str(self.units))
    return self


def _q_visualize(self: Any, **kwargs: Any) -> Any:
    """Visualize dask task graph."""
    m = self.magnitude
    if hasattr(m, "visualize"):
        return m.visualize(**kwargs)
    msg = "Magnitude does not support visualization (not a dask array)"
    raise AttributeError(msg)


_RustQuantity.UnitsContainer = _ureg_parse_units_as_container  # type: ignore[attr-defined]
_RustQuantity.compute = _q_compute  # type: ignore[attr-defined]
_RustQuantity.persist = _q_persist  # type: ignore[attr-defined]
_RustQuantity.visualize = _q_visualize  # type: ignore[attr-defined]


def _ureg_define(self: UnitRegistry, definition: str) -> None:
    """Define a unit, tolerating redefinition like pint does."""
    stripped = definition.strip()
    if not stripped or stripped.startswith("="):
        msg = f"Invalid definition syntax: {definition!r}"
        raise DefinitionSyntaxError(msg)

    # Handle @alias directives
    if stripped.startswith("@alias"):
        _ureg_define_alias(self, stripped)
        return

    name, sep, _rest = stripped.partition("=")
    if not sep:
        msg = f"Invalid definition syntax: {definition!r}"
        raise DefinitionSyntaxError(msg)
    unit_name = name.strip()
    if not unit_name:
        msg = f"Invalid definition syntax: {definition!r}"
        raise DefinitionSyntaxError(msg)
    if unit_name in self:
        return  # silently skip redefinition (pint compat)
    _original_define(self, definition)


def _ureg_define_alias(self: UnitRegistry, definition: str) -> None:
    """Handle @alias directives like '@alias meter = gpm'."""
    parts = definition.replace("@alias", "").strip().split("=")
    if len(parts) < 2:  # noqa: PLR2004
        return
    base_name = parts[0].strip()
    for raw_alias in parts[1:]:
        alias = raw_alias.strip()
        if alias and base_name in self:
            with contextlib.suppress(RedefinitionError, Exception):
                _original_define(self, f"{alias} = {base_name}")


UnitRegistry.define = _ureg_define  # type: ignore[attr-defined,assignment]

# --- Babel/locale formatting ---


def _quantity_format_babel(self: Any, locale: str = "en") -> str:
    """Format a Quantity using Babel for locale-aware output.

    Args:
        locale: Babel locale string (e.g. "en_US", "fr_FR", "de_DE").

    Returns:
        Locale-formatted string like "1.000,5 Meter" (de_DE).
    """
    try:
        from babel.numbers import format_decimal  # noqa: PLC0415
    except ImportError:
        return str(self)
    mag_str = format_decimal(self.magnitude, locale=locale)
    return f"{mag_str} {self.units}"


def _unit_format_babel(self: Any, locale: str = "en") -> str:  # noqa: ARG001
    """Format a Unit using Babel for locale-aware output.

    Args:
        locale: Babel locale string.

    Returns:
        Locale-formatted unit string.
    """
    return str(self)


_RustQuantity.format_babel = _quantity_format_babel  # type: ignore[attr-defined]
Unit.format_babel = _unit_format_babel  # type: ignore[attr-defined]

# --- Formatting modes ---

from pintrs.formatting import format_quantity as _format_quantity  # noqa: E402
from pintrs.formatting import format_unit as _format_unit  # noqa: E402


def _quantity_format(self: Any, spec: str) -> str:
    if not spec:
        return str(self)
    return _format_quantity(self, spec)


def _unit_format(self: Any, spec: str) -> str:
    if not spec:
        return str(self)
    return _format_unit(self, spec)


_RustQuantity.__format__ = _quantity_format  # type: ignore[attr-defined,assignment]
Unit.__format__ = _unit_format  # type: ignore[attr-defined,assignment]


def _unit_systems(self: Unit) -> frozenset[str]:
    """Return the set of system names this unit belongs to."""
    from pintrs.system import System  # noqa: PLC0415

    # Use canonical names from the units dict
    unit_names = {name for name, _ in self._units_dict()}
    result: set[str] = set()
    for sys_name, system in System._REGISTRY.items():
        if unit_names & set(system.rules.values()):
            result.add(sys_name)
    return frozenset(result)


Unit.systems = property(_unit_systems)  # type: ignore[attr-defined,assignment]

# --- Wrap Quantity arithmetic to handle array operands ---
# Fast scalar types that should go straight to Rust
_SCALAR_TYPES = (int, float, Quantity)

_original_q_mul = _RustQuantity.__mul__
_original_q_rmul = _RustQuantity.__rmul__
_original_q_add = _RustQuantity.__add__
_original_q_radd = _RustQuantity.__radd__
_original_q_sub = _RustQuantity.__sub__
_original_q_rsub = _RustQuantity.__rsub__
_original_q_truediv = _RustQuantity.__truediv__
_original_q_rtruediv = _RustQuantity.__rtruediv__

# Cache numpy at module level
try:
    import numpy as _np_cached
except ImportError:
    _np_cached = None  # type: ignore[assignment]


def _to_arr(other: Any) -> Any:
    """Convert array-like to ndarray. Returns None if not array-like."""
    if _np_cached is not None and isinstance(other, _np_cached.ndarray):
        return other
    if isinstance(other, (list, tuple)):
        return _np_cached.asarray(other) if _np_cached is not None else None
    # ScalarQuantity now exposes __array_function__ for numpy dispatch, but
    # it is not array-like for Python arithmetic — skip it here.
    if isinstance(other, _RustQuantity):
        return None
    if hasattr(other, "__array_function__"):
        return _np_cached.asarray(other) if _np_cached is not None else None
    return None


def _is_array_quantity(obj: Any) -> bool:
    return isinstance(obj, (_PyArrayQuantity,)) or (
        _RustArrayQuantity is not None and isinstance(obj, _RustArrayQuantity)
    )


def _ensure_multiplicative(registry: Any, units_str: str) -> None:
    """Raise OffsetUnitCalculusError if ``units_str`` is non-multiplicative.

    A non-multiplicative (offset/log) unit cannot take part in `*`, `/` or a
    power other than 0/1. This is the single module-level check the array/Unit
    fast paths share (mirroring the Rust ``ensure_multiplicative`` and the
    ``ArrayQuantity._ensure_multiplicative`` method), since those paths build a
    result directly instead of going through a guarded operator.
    """
    if registry._is_non_multiplicative(units_str):
        msg = "Ambiguous operation with offset unit."
        raise OffsetUnitCalculusError(msg)


def _guard_reflected_operand(registry: Any, units_str: str, other: Any) -> None:
    """Apply the non-multiplicative guard to a *reflected* operand.

    pint is asymmetric: a bare ndarray on the left uses the numpy ufunc
    protocol and is left elementwise (allowed), but a list/tuple on the left
    goes through ordinary operator dispatch, so the offset rule applies and the
    operation raises. Centralised so every reflected operator shares one rule.
    """
    if isinstance(other, (list, tuple)):
        _ensure_multiplicative(registry, units_str)


def _is_nan(v: Any) -> bool:
    try:
        return v != v  # NaN != NaN  # noqa: PLR0124
    except Exception:
        return False


def _q_host_array(self: Any) -> Any:
    """Wrap a scalar Quantity's magnitude as a host ArrayQuantity.

    Used for `Quantity (+|-) ndarray`, so additive ops with a bare array reuse
    the ArrayQuantity logic that converts a dimensionless-scaled quantity to base
    units before combining (issue #5).
    """
    assert _np_cached is not None
    return _PyArrayQuantity(
        _np_cached.asarray(self.magnitude), str(self.units), self._registry
    )


def _make_q_array_router(
    original: Any,
    reflected: str,
    array_body: Any,
    *,
    scalar_body: Any = None,
) -> Any:
    """Build a scalar-Quantity operator that broadcasts over ndarray/list operands.

    The dispatch is uniform across `*`/`/`/`+`/`-`: a Python scalar uses
    `scalar_body` (default `original`); an array quantity delegates to its
    `reflected` method (preserving its units); a bare ndarray/list is handled by
    `array_body(self, arr, other)`; anything else falls back to `original`.
    """

    def _op(self: Any, other: Any) -> Any:
        if type(other) in _SCALAR_TYPES:
            return (scalar_body or original)(self, other)
        if _is_array_quantity(other):
            return getattr(other, reflected)(self)
        arr = _to_arr(other)
        if arr is not None:
            return array_body(self, arr, other)
        return original(self, other)

    return _op


def _q_nan_aware_scalar(original: Any) -> Any:
    """Scalar branch for `+`/`-`: a bare NaN keeps the quantity's units."""

    def _scalar(self: Any, other: Any) -> Any:
        if _is_nan(other):
            return _RustQuantity(float("nan"), str(self.units))
        return original(self, other)

    return _scalar


def _q_arr_mul_body(self: Any, arr: Any, other: Any) -> Any:  # noqa: ARG001
    _ensure_multiplicative(self._registry, str(self.units))
    return _make_array_quantity(arr * self.magnitude, str(self.units), self._registry)


def _q_arr_rmul_body(self: Any, arr: Any, other: Any) -> Any:
    _guard_reflected_operand(self._registry, str(self.units), other)
    return _make_array_quantity(arr * self.magnitude, str(self.units), self._registry)


def _q_arr_truediv_body(self: Any, arr: Any, other: Any) -> Any:  # noqa: ARG001
    _ensure_multiplicative(self._registry, str(self.units))
    return _make_array_quantity(self.magnitude / arr, str(self.units), self._registry)


def _q_arr_rtruediv_body(self: Any, arr: Any, other: Any) -> Any:
    _guard_reflected_operand(self._registry, str(self.units), other)
    inv_units = str(self._registry.Unit("dimensionless") / self.units)
    return _make_array_quantity(arr / self.magnitude, inv_units, self._registry)


def _q_arr_host(method: str) -> Any:
    """Additive array body: combine through the host ArrayQuantity (issue #5)."""

    def _body(self: Any, arr: Any, other: Any) -> Any:  # noqa: ARG001
        return getattr(_q_host_array(self), method)(arr)

    return _body


_RustQuantity.__mul__ = _make_q_array_router(
    _original_q_mul, "__rmul__", _q_arr_mul_body
)  # type: ignore[attr-defined,assignment]
_RustQuantity.__rmul__ = _make_q_array_router(
    _original_q_rmul, "__mul__", _q_arr_rmul_body
)  # type: ignore[attr-defined,assignment]
_RustQuantity.__add__ = _make_q_array_router(  # type: ignore[attr-defined,assignment]
    _original_q_add,
    "__radd__",
    _q_arr_host("__add__"),
    scalar_body=_q_nan_aware_scalar(_original_q_add),
)
_RustQuantity.__radd__ = _make_q_array_router(  # type: ignore[attr-defined,assignment]
    _original_q_radd,
    "__add__",
    _q_arr_host("__radd__"),
    scalar_body=_q_nan_aware_scalar(_original_q_radd),
)
_RustQuantity.__sub__ = _make_q_array_router(
    _original_q_sub, "__rsub__", _q_arr_host("__sub__")
)  # type: ignore[attr-defined,assignment]
_RustQuantity.__rsub__ = _make_q_array_router(
    _original_q_rsub, "__sub__", _q_arr_host("__rsub__")
)  # type: ignore[attr-defined,assignment]
_RustQuantity.__truediv__ = _make_q_array_router(  # type: ignore[attr-defined,assignment]
    _original_q_truediv, "__rtruediv__", _q_arr_truediv_body
)
_RustQuantity.__rtruediv__ = _make_q_array_router(  # type: ignore[attr-defined,assignment]
    _original_q_rtruediv, "__truediv__", _q_arr_rtruediv_body
)


def _make_q_array_op(orig: Any, method: str) -> Any:
    """Route a scalar Quantity op against an ndarray/list through the host array
    quantity so it broadcasts elementwise like pint; scalars/quantities use the
    original Rust operator."""

    def _op(self: Any, other: Any) -> Any:
        # Array quantities first (preserve their units); then bare ndarrays/lists.
        if _is_array_quantity(other):
            return getattr(_q_host_array(self), method)(other)
        arr = _to_arr(other)
        if arr is not None:
            return getattr(_q_host_array(self), method)(arr)
        return orig(self, other)

    _op.__name__ = method
    return _op


for _q_arr_method in (
    "__eq__",
    "__ne__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
    "__floordiv__",
    "__rfloordiv__",
    "__mod__",
    "__rmod__",
    "__divmod__",
    "__rdivmod__",
):
    setattr(
        _RustQuantity,
        _q_arr_method,
        _make_q_array_op(getattr(_RustQuantity, _q_arr_method), _q_arr_method),
    )
