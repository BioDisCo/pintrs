import Pintrs.Public

namespace Pintrs.UnitAPI
open Bindings Public RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

namespace Keys
open Identity
structure Object where
  data : WordMap
local instance : PartialEq WordMap := ⟨same⟩
abbrev field_units := Object.data
abbrev method_extract_PyUnit := @id (Except Unit Object)
abbrev call_std_collections_hash_map_DefaultHasher_new : Trace := []
abbrev method_hash := Identity.hash
abbrev method_finish := @id Trace
abbrev cast_isize := @id Trace

def writes : Object → Trace :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__hash__" using Keys
def eq : Object → Except Unit Object → Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__eq__" using Keys

theorem consistent (a b : Object) (ha : UniqueKeys a.data) (hb : UniqueKeys b.data)
    (h : eq a (.ok b)) (finish : Trace → Int) : finish (writes a) = finish (writes b) :=
  congrArg finish (Identity.equal_hash ha hb h [])

end Keys

export Bindings (field_units field_registry field_magnitude method_to_py method_lock method_unwrap
  method_parse_unit_expr method_get_dimensionality call_Arc_clone call_OnceCell_new method_convert)
export Public (record_PyUnit_units_registry_cached_registry_obj)
abbrev call_PyQuantity_from_parts := call_Self_from_parts
abbrev method_iter := Units.entries
abbrev method_map (l : Entries ℝ) (f : String × ℝ → String × ℝ) := l.map f
abbrev method_collect := @id (Entries ℝ)
abbrev method_is_empty := Units.isEmpty
abbrev method_pow := Units.pow
abbrev method_clone {α : Type} := @id α
abbrev method_to_string := @id Units
abbrev method_format_units_compact (_ : Snapshot) := @id Units
abbrev method_extract := @id (Result ScalarQuantity)
abbrev call_PyTypeError_new_err := ScalarOps.call_PyTypeError_new_err
abbrev call_PyValueError_new_err := ScalarOps.call_PyValueError_new_err
abbrev macro_format_2 := ScalarOps.macro_format_2

inductive Arg where
  | unit (u : UnitObject)
  | text (s : String)
  | quantity (q : ScalarQuantity)
  | other

abbrev method_extract_PyUnit : Arg → ScalarOps.Py UnitObject
  | .unit u => .ok u
  | _ => .error .typeError
abbrev method_extract_String : Arg → ScalarOps.Py String
  | .text s => .ok s
  | _ => .error .typeError
abbrev method_extract_PyQuantity : Arg → ScalarOps.Py ScalarQuantity
  | .quantity q => .ok q
  | _ => .error .typeError

def dimensionless : UnitObject → Result Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::dimensionless" using UnitAPI
def dim : UnitObject → Result Units :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::dimensionality" using UnitAPI
def compatible : UnitObject → Arg → Result Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::is_compatible_with" using UnitAPI
def unitsStr : UnitObject → Units :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::_units_str" using UnitAPI
def dictionary : UnitObject → Entries ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::_units_dict" using UnitAPI
def divide : UnitObject → Arg → ScalarOps.Py UnitObject :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__truediv__" using UnitAPI
def power : UnitObject → ℝ → Option Nat → UnitObject :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__pow__" using UnitAPI
def method___eq__ : UnitObject → Arg → Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__eq__" using UnitAPI
def compareBy : UnitObject → Arg → String → ScalarOps.Py Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::compare" using UnitAPI
def convert : UnitObject → Result ScalarQuantity → Result ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::from_" using UnitAPI
def magnitude : UnitObject → Result ScalarQuantity → Result ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::m_from" using UnitAPI
def copy : UnitObject → UnitObject :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__copy__" using UnitAPI
def deepcopy : UnitObject → Unit → UnitObject :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__deepcopy__" using UnitAPI

def method_units : ScalarQuantity → UnitObject :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::units" using UnitAPI
def shortUnit : ScalarQuantity → UnitObject :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::u" using UnitAPI
def parts : ScalarQuantity → Entries ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::_units_dict" using UnitAPI
def accepts : ScalarQuantity → Arg → Result Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::is_compatible_with" using UnitAPI
def copyQ : ScalarQuantity → ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__copy__" using UnitAPI
def deepcopyQ : ScalarQuantity → Unit → ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__deepcopy__" using UnitAPI

theorem access (q : ScalarQuantity) :
    let u := method_units q
    shortUnit q = u ∧ u.registry = q.registry ∧ unitsStr u = q.units ∧
    dictionary u = q.units.entries ∧ parts q = q.units.entries ∧
    copy u = u ∧ deepcopy u () = u ∧ copyQ q = q ∧ deepcopyQ q () = q := by
  refine ⟨rfl,rfl,rfl,?_,?_,rfl,rfl,rfl,rfl⟩ <;>
    change List.map id q.units.entries = _ <;> simp

theorem algebra (u v : UnitObject) (n : ℝ) (m : Option Nat) :
    divide u (.unit v) = .ok ⟨(),u.units / v.units,u.registry⟩ ∧
    power u n m = ⟨(),u.units.pow n,u.registry⟩ ∧
    compareBy u (.unit v) "==" = .ok (equal u.units v.units) ∧
    compareBy u (.unit v) "!=" = .ok (¬equal u.units v.units) :=
  ⟨rfl,rfl,rfl,rfl⟩

theorem from_quantity (u : UnitObject) (q : ScalarQuantity) :
    let result := Rust.convert u.registry.registry q.magnitude q.units u.units
    convert u (.ok q) = result.map (fun v => ⟨v,u.units,u.registry⟩) ∧
    magnitude u (.ok q) = result := by
  simp only [convert, magnitude, method_extract, method_lock, method_unwrap, field_registry,
    field_magnitude, field_units, id_eq, method_convert, method_to_py,
    Exceptions.outcome_preserved, Except.bind]
  cases Rust.convert u.registry.registry q.magnitude q.units u.units <;> exact ⟨rfl,trivial⟩

theorem dimension_spec (u : UnitObject) :
    ∃ d, dim u = .ok d ∧ d.Valid ∧ d.get = dimension u.registry.registry u.units ∧
      dimensionless u = .ok (∀ k, dimension u.registry.registry u.units k = 0) := by
  obtain ⟨d,h,v,e⟩ := dimensions u.registry.registry u.units
  refine ⟨d, ?_, v, e, ?_⟩ <;>
    simp [dim, dimensionless, method_lock, method_unwrap, field_registry, field_units,
      method_get_dimensionality, method_to_py, Except.bind, h, method_is_empty, method_to_string,
      Units.empty_iff d v, e]

theorem agrees (q : ScalarQuantity) (v : UnitObject) :
    let test := dimension q.registry.registry q.units = dimension q.registry.registry v.units
    accepts q (.unit v) = .ok test ∧ compatible (method_units q) (.unit v) = .ok test := by
  obtain ⟨du,eu,vu,gu⟩ := dimensions q.registry.registry q.units
  obtain ⟨dv,ev,vv,gv⟩ := dimensions q.registry.registry v.units
  have eq : equal du dv ↔ dimension q.registry.registry q.units =
      dimension q.registry.registry v.units := by
    rw [Units.equal_iff vu vv, ← gu, ← gv, funext_iff]
  simp [accepts, compatible, method_units, method_lock, method_unwrap, field_registry,
    field_units, method_get_dimensionality, record_PyUnit_units_registry_cached_registry_obj,
    call_Arc_clone, method_clone, method_to_py, Except.bind, eu, ev, eq]

end
end Pintrs.UnitAPI
