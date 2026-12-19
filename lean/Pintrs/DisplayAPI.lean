import Pintrs.Rendering
import Pintrs.Division

namespace Pintrs.DisplayAPI
open Bindings Rendering Catalog
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 600000

variable [Numbers]
export Bindings (field_magnitude field_units field_registry method_lock method_unwrap
  field_inner method_to_py method_get_dimensionality method_parse_unit_expr)

abbrev method_to_string (u : Units) := display u ()
def method__get_dimensionality : Snapshot → String → Result String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::_get_dimensionality" using DisplayAPI
def dimensions : Snapshot → String → Result String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::get_dimensionality" using DisplayAPI
def unitDim : Public.UnitObject → Result String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::dimensionality" using DisplayAPI
def arrayDim : ArrayQuantity → Result String :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::dimensionality" using DisplayAPI

variable [Data]
abbrev method_format_units (r : Snapshot) := long (Data.catalog r)
abbrev method_format_units_compact (r : Snapshot) := short (Data.catalog r)
abbrev method_contains (s : String) (c : Char) := c ∈ s.toList
abbrev macro_format_2 (fmt name : String) :=
  if fmt = "<Unit('{}')>" then "<Unit('" ++ name ++ "')>" else ""

def reprUnit : Public.UnitObject → String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__repr__" using DisplayAPI
def strUnit : Public.UnitObject → String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__str__" using DisplayAPI
def fmtUnit : Public.UnitObject → String → Result String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__format__" using DisplayAPI

abbrev renderer (cache : ScalarQuantity → Option String) : Labels.Format :=
  ⟨cache, method_to_string, method_format_units_compact⟩

theorem dimension_api (q : ScalarQuantity) (a : List ℝ) (s : String) (d : Units)
    (parse : q.registry.parse s = .ok q.units)
    (hd : method_get_dimensionality q.registry q.units = .ok d)
    (cache : ScalarQuantity → Option String)
    (hc : ∀ t, cache q = some t → t = display d ()) :
    let label := notationFor d id
    dimensions q.registry s = .ok label ∧
    unitDim ⟨(), q.units, q.registry⟩ = .ok label ∧
    arrayDim ⟨a, q.units, q.registry⟩ = .ok label ∧
    @Labels.method_dimensionality (renderer cache) q = .ok label := by
  have printed := (formats d (Data.catalog q.registry)).1
  dsimp only
  rw [← printed]
  refine ⟨?_,?_,?_,?_⟩
  · simp [dimensions, method__get_dimensionality, method_parse_unit_expr,
      field_inner, method_lock, method_unwrap, method_to_py, parse, Except.bind, hd,
      method_to_string]
  · simp [unitDim, method_lock, method_unwrap, method_to_py, field_units, field_registry,
      hd, Except.bind, method_to_string]
  · simp [arrayDim, method_lock, method_unwrap, method_to_py, field_units, field_registry,
      hd, Except.bind, method_to_string]
  · exact @Labels.render_label (renderer cache) q d hd hc

theorem unit_formats (u : Public.UnitObject) (s : String) :
    let t := Data.catalog u.registry
    strUnit u = notationFor u.units id ∧
    reprUnit u = "<Unit('" ++ strUnit u ++ "')>" ∧
    fmtUnit u s = .ok (if '~' ∈ s.toList then
      notationFor u.units (fun k => (t.symbol k).getD k) else strUnit u) := by
  have f := formats u.units (Data.catalog u.registry)
  simp [strUnit, reprUnit, fmtUnit, field_units, field_registry, method_lock, method_unwrap,
    method_format_units, method_format_units_compact, method_contains, f.2.1, f.2.2, macro_format_2]
  split <;> rfl

class DebugText where
  fixedNine : ℝ → String
  array : List ℝ → String

namespace Reading
variable [DebugText]
abbrev Scalar := ℝ
abbrev literal_f64_bits := Division.literal_f64_bits
abbrev variant_f64_EPSILON : ℝ := 1 / 2^52
export DisplayAPI (field_registry field_magnitude field_units method_lock method_unwrap
  method_format_units method_format_units_compact method_contains)
export ScalarOps (method_abs method_round)
abbrev macro_format_3 (fmt : String) (x : ℝ) (u : String) :=
  if fmt = "{} {}" then Numbers.decimal x ++ " " ++ u
  else if fmt = "<Quantity({}, '{}')>" then "<Quantity(" ++ Numbers.decimal x ++ ", '" ++ u ++ "')>"
  else if fmt = "<Quantity({:.9}, '{}')>" then "<Quantity(" ++ DebugText.fixedNine x ++ ", '" ++ u ++ "')>"
  else ""
def repr : ScalarQuantity → String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__repr__" using Reading
def str : ScalarQuantity → String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__str__" using Reading

def fmt : ScalarQuantity → String → Result String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__format__" using Reading

theorem format (q : ScalarQuantity) (s : String) :
    fmt q s = .ok (Numbers.decimal q.magnitude ++ " " ++
      (if '~' ∈ s.toList then method_format_units_compact q.registry q.units
       else method_format_units q.registry q.units)) := by
  simp only [fmt, method_lock, method_unwrap, field_registry, field_units, method_contains, id_eq]
  split <;> rfl

theorem text (q : ScalarQuantity) :
    str q = Numbers.decimal q.magnitude ++ " " ++ notationFor q.units id ∧
    ∃ number, (number = Numbers.decimal q.magnitude ∨ number = DebugText.fixedNine q.magnitude) ∧
      repr q = "<Quantity(" ++ number ++ ", '" ++ notationFor q.units id ++ "')>" := by
  have f := (formats q.units (Data.catalog q.registry)).2.1
  rw [← f]
  refine ⟨rfl,?_⟩
  unfold repr
  split
  · split
    · exact ⟨_, Or.inl rfl, rfl⟩
    · exact ⟨_, Or.inr rfl, rfl⟩
  · exact ⟨_, Or.inr rfl, rfl⟩
end Reading

namespace Vector
variable [DebugText]
export DisplayAPI (field_registry field_magnitude field_units method_lock method_unwrap
  method_format_units)
abbrev method_bind (v : List ℝ) (_ : Unit) := v
abbrev macro_format_3 (fmt : String) (x : List ℝ) (u : String) :=
  if fmt = "{:?} {}" then DebugText.array x ++ " " ++ u
  else if fmt = "<ArrayQuantity({:?}, '{}')>" then
    "<ArrayQuantity(" ++ DebugText.array x ++ ", '" ++ u ++ "')>"
  else ""
def repr : ArrayQuantity → Unit → String :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__repr__" using Vector
def str : ArrayQuantity → Unit → String :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__str__" using Vector

theorem text (q : ArrayQuantity) :
    str q () = DebugText.array q.magnitude ++ " " ++ notationFor q.units id ∧
    repr q () = "<ArrayQuantity(" ++ DebugText.array q.magnitude ++ ", '" ++
      notationFor q.units id ++ "')>" := by
  rw [← (formats q.units (Data.catalog q.registry)).2.1]
  exact ⟨rfl,rfl⟩
end Vector
end
end Pintrs.DisplayAPI
