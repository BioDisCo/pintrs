import Pintrs.UnitAPI

namespace Pintrs.UnitProducts
open Bindings Public ScalarOps
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

inductive Arg where
  | unit (u : UnitObject)
  | number (v : ℝ)
  | integer (v : Int)
  | other
inductive Out where
  | unit (u : UnitObject)
  | quantity (q : ScalarQuantity)
  | unsupported

export Bindings (field_units field_registry method_lock method_unwrap call_Arc_clone
  call_OnceCell_new record_PyQuantity_magnitude_units_registry_cached_dim_cached_registry_obj)
export Public (record_PyUnit_units_registry_cached_registry_obj)
export ScalarOps (call_ensure_units_multiplicative method_clone)
abbrev method_extract_PyUnit : Arg → Py UnitObject
  | .unit u => .ok u
  | _ => .error .typeError
abbrev method_extract_f64 : Arg → Py ℝ
  | .number v => .ok v
  | _ => .error .typeError
abbrev method_extract_i64 : Arg → Py Int
  | .integer v => .ok v
  | _ => .error .typeError
abbrev cast_f64 (v : Int) := (v : ℝ)
abbrev method_py (_ : Arg) := ()
abbrev method_NotImplemented (_ : Unit) := Out.unsupported
abbrev method_into_any := @id Out
abbrev method_unbind := @id Out
class Encode (α : Type) where
  run : α → Out
instance : Encode UnitObject := ⟨Out.unit⟩
instance : Encode ScalarQuantity := ⟨Out.quantity⟩
abbrev method_into_pyobject {α : Type} [Encode α] (q : α) (_ : Unit) : Py Out :=
  .ok (Encode.run q)
abbrev field_cached_registry_obj (_ : UnitObject) : Option Unit := none
abbrev method_get := @id (Option Unit)
abbrev method_set (_ _ : Unit) := ()
abbrev method_clone_ref (_ _ : Unit) := ()
def method_propagated_registry : UnitObject → Unit → Unit :=
  rustFoldFromFile% "../../src/lib.rs" "PyUnit::propagated_registry" using UnitProducts
def method_ensure_multiplicative : UnitObject → Py Unit :=
  rustFoldFromFile% "../../src/lib.rs" "PyUnit::ensure_multiplicative" using UnitProducts
def method___mul__ : UnitObject → Arg → Py Out :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__mul__" using UnitProducts
def reverse : UnitObject → Arg → Py Out :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__rmul__" using UnitProducts

theorem product (u v : UnitObject) (arg : Arg) :
    method___mul__ u (.unit v) = .ok (.unit ⟨(),u.units*v.units,u.registry⟩) ∧
    method___mul__ u .other = .ok .unsupported ∧
    reverse u arg = method___mul__ u arg := ⟨rfl,rfl,rfl⟩

theorem scale (u : UnitObject) (v : ℝ) (i : Int) :
    let out := fun a => if Special u.registry.registry u.units then
      Except.error (.domain .ambiguous : Failure)
      else Except.ok (Out.quantity ⟨a,u.units,u.registry⟩)
    method___mul__ u (.number v) = out v ∧ method___mul__ u (.integer i) = out i := by
  have guard : method_ensure_multiplicative u =
      if Special u.registry.registry u.units then .error (.domain .ambiguous) else .ok () := by
    simp [method_ensure_multiplicative, call_ensure_units_multiplicative, method_lock,
      method_unwrap, field_units, field_registry, ScalarOps.method_is_non_multiplicative,
      special_iff, ScalarOps.call_OffsetUnitCalculusError_new_err]
  simp only [method___mul__, guard, Except.bind]
  by_cases h : Special u.registry.registry u.units <;> simp [h]
  exact ⟨rfl,rfl⟩

end
end Pintrs.UnitProducts
