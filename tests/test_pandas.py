"""Tests for pandas ExtensionArray integration."""

from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from pintrs import DimensionalityError, UnitRegistry
from pintrs.pandas_support import PintArray, PintDtype


@pytest.fixture
def ureg() -> UnitRegistry:
    return UnitRegistry()


class TestPintDtype:
    def test_name(self) -> None:
        dtype = PintDtype("meter")
        assert dtype.name == "pint[meter]"

    def test_from_string(self) -> None:
        dtype = PintDtype.construct_from_string("pint[meter]")
        assert dtype.units == "meter"

    def test_invalid_string(self) -> None:
        with pytest.raises(TypeError):
            PintDtype.construct_from_string("int64")

    def test_eq(self) -> None:
        assert PintDtype("meter") == PintDtype("meter")
        assert PintDtype("meter") != PintDtype("second")

    def test_repr(self) -> None:
        dtype = PintDtype("meter")
        assert "meter" in repr(dtype)


class TestPintArray:
    def test_create(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        arr = PintArray([1.0, 2.0, 3.0], dtype=dtype)
        assert len(arr) == 3

    def test_getitem_scalar(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        arr = PintArray([1.0, 2.0, 3.0], dtype=dtype)
        item = arr[0]
        assert item.magnitude == 1.0

    def test_getitem_slice(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        arr = PintArray([1.0, 2.0, 3.0], dtype=dtype)
        sliced = arr[0:2]
        assert isinstance(sliced, PintArray)
        assert len(sliced) == 2

    def test_setitem(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        arr = PintArray([1.0, 2.0, 3.0], dtype=dtype)
        arr[1] = 5.0
        assert arr[1].magnitude == 5.0

    @pytest.mark.parametrize(
        ("target", "source", "magnitude", "expected"),
        [("meter", "kilometer", 1.0, 1000.0), ("degC", "degF", 32.0, 0.0)],
    )
    def test_setitem_converts_units(
        self,
        ureg: UnitRegistry,
        target: str,
        source: str,
        magnitude: float,
        expected: float,
    ) -> None:
        arr = PintArray([0.0], dtype=PintDtype(target, ureg))
        arr[0] = ureg.Quantity(magnitude, source)
        assert arr[0].magnitude == pytest.approx(expected)

    def test_setitem_rejects_incompatible_units(self, ureg: UnitRegistry) -> None:
        arr = PintArray([7.0], dtype=PintDtype("meter", ureg))
        with pytest.raises(DimensionalityError):
            arr[0] = ureg.Quantity(1.0, "second")
        assert arr[0].magnitude == 7.0

    def test_slice_assignment_converts_units(self, ureg: UnitRegistry) -> None:
        arr = PintArray([0.0, 0.0], dtype=PintDtype("meter", ureg))
        arr[:] = [ureg.Quantity(1.0, "meter"), ureg.Quantity(1.0, "kilometer")]
        np.testing.assert_array_equal(np.asarray(arr), [1.0, 1000.0])

    @pytest.mark.parametrize("explicit_dtype", [True, False])
    def test_from_sequence_converts_units(
        self, ureg: UnitRegistry, explicit_dtype: bool
    ) -> None:
        ureg.define("review_length = 2 * meter")
        values = [ureg.Quantity(1.0, "review_length"), ureg.Quantity(6.0, "meter")]
        dtype = PintDtype("meter", ureg) if explicit_dtype else None
        arr = PintArray._from_sequence(values, dtype=dtype)
        assert arr.registry is ureg
        np.testing.assert_allclose(
            np.asarray(arr), [2.0, 6.0] if explicit_dtype else [1.0, 3.0]
        )

    def test_from_sequence_rejects_incompatible_units(self, ureg: UnitRegistry) -> None:
        with pytest.raises(DimensionalityError):
            PintArray._from_sequence(
                [ureg.Quantity(1, "meter"), ureg.Quantity(1, "second")]
            )

    def test_empty_conversion_checks_dimensions(self, ureg: UnitRegistry) -> None:
        arr = PintArray([], dtype=PintDtype("degC", ureg))
        with pytest.raises(DimensionalityError):
            arr.to("meter")
        assert len(arr.to("kelvin")) == 0

    def test_isna(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        arr = PintArray([1.0, float("nan"), 3.0], dtype=dtype)
        na_mask = arr.isna()
        assert not na_mask[0]
        assert na_mask[1]
        assert not na_mask[2]

    def test_to_conversion(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("kilometer", ureg)
        arr = PintArray([1.0, 2.0], dtype=dtype)
        result = arr.to("meter")
        assert abs(result[0].magnitude - 1000.0) < 1e-10
        assert result.units == "meter"

    def test_copy(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        arr = PintArray([1.0, 2.0], dtype=dtype)
        arr2 = arr.copy()
        arr2[0] = 99.0
        assert arr[0].magnitude == 1.0

    def test_concat(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        a = PintArray([1.0, 2.0], dtype=dtype)
        b = PintArray([3.0, 4.0], dtype=dtype)
        result = PintArray._concat_same_type([a, b])
        assert len(result) == 4


class TestPandasIntegration:
    def test_series_creation(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        s = pd.Series(PintArray([1.0, 2.0, 3.0], dtype=dtype))
        assert len(s) == 3

    def test_dataframe_column(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        df = pd.DataFrame({"distance": PintArray([1.0, 2.0], dtype=dtype)})
        assert len(df) == 2
        assert df["distance"].dtype == dtype

    def test_series_sum(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        s = pd.Series(PintArray([1.0, 2.0, 3.0], dtype=dtype))
        total = s.sum()
        assert abs(total.magnitude - 6.0) < 1e-10

    def test_series_mean(self, ureg: UnitRegistry) -> None:
        dtype = PintDtype("meter", ureg)
        s = pd.Series(PintArray([1.0, 2.0, 3.0], dtype=dtype))
        avg = s.mean()
        assert abs(avg.magnitude - 2.0) < 1e-10


class TestPintArrayVarianceUnits:
    def test_var_squares_units(self, ureg: UnitRegistry) -> None:
        s = pd.Series(PintArray([1.0, 2.0, 3.0], dtype=PintDtype("meter", ureg)))
        v = s.var()
        assert v.magnitude == pytest.approx(1.0)
        assert str(v.units) == "meter ** 2"

    def test_std_keeps_units(self, ureg: UnitRegistry) -> None:
        s = pd.Series(PintArray([1.0, 2.0, 3.0], dtype=PintDtype("meter", ureg)))
        assert str(s.std().units) == "meter"


class TestPintArrayOffsetLogConversion:
    """PintArray.to applies the offset/log transform, not a bare factor."""

    def test_to_offset(self, ureg: UnitRegistry) -> None:
        arr = PintArray([0.0, 10.0], dtype=PintDtype("degC", ureg)).to("kelvin")
        np.testing.assert_allclose(np.asarray(arr._data, dtype=float), [273.15, 283.15])
        assert arr._dtype.units == "kelvin"

    def test_to_log(self, ureg: UnitRegistry) -> None:
        arr = PintArray([0.0, 10.0], dtype=PintDtype("dBW", ureg)).to("watt")
        np.testing.assert_allclose(np.asarray(arr._data, dtype=float), [1.0, 10.0])

    def test_to_ordinary_unaffected(self, ureg: UnitRegistry) -> None:
        arr = PintArray([1.0, 2.0], dtype=PintDtype("km", ureg)).to("m")
        np.testing.assert_allclose(np.asarray(arr._data, dtype=float), [1000.0, 2000.0])


@pytest.mark.parametrize(
    ("source", "target", "value", "expected"),
    [
        ("centimeter", "meter", 150.0, 1.5),
        ("degC", "kelvin", 0.0, 273.15),
        ("dBm", "watt", 30.0, 1.0),
    ],
)
def test_reindex_converts_quantity_fill(
    ureg: UnitRegistry, source: str, target: str, value: float, expected: float
) -> None:
    """Filling a missing label converts the supplied quantity to column units."""
    data = PintArray([2.0, 3.0], dtype=PintDtype(target, ureg))
    result = pd.Series(data).reindex(
        [1, 3, 0, 4], fill_value=ureg.Quantity(value, source)
    )
    np.testing.assert_allclose(np.asarray(result.array), [3.0, expected, 2.0, expected])
    assert result.dtype == data.dtype
    assert result.dtype.registry is ureg


def test_take_distinguishes_fill_from_negative_indices(ureg: UnitRegistry) -> None:
    """Only -1 denotes a missing entry in fill mode."""
    data = PintArray([2.0, 3.0], dtype=PintDtype("meter", ureg))
    np.testing.assert_array_equal(np.asarray(data.take([-2, -1])), [2.0, 3.0])
    with pytest.raises(ValueError, match="indices"):
        data.take([-2], allow_fill=True)


def test_reindex_rejects_incompatible_fill(ureg: UnitRegistry) -> None:
    """A failed fill must leave the existing records unchanged."""
    data = PintArray([2.0], dtype=PintDtype("meter", ureg))
    with pytest.raises(DimensionalityError):
        pd.Series(data).reindex([0, 1], fill_value=ureg.Quantity(5, "second"))
    np.testing.assert_array_equal(np.asarray(data), [2.0])
