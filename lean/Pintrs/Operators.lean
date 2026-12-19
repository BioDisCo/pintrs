import Pintrs.NativeOps

namespace Pintrs.Operators
open Bindings
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

inductive Arg where
  | scalar (n : ℝ)
  | arrayQuantity (q : ArrayQuantity)
  | bare (xs : List ℝ)
  | other

abbrev Op (α : Type) := ScalarQuantity → Arg → α
abbrev ArrayOp (α : Type) := ScalarQuantity → Option (List ℝ) → Arg → α
abbrev Reflected (α : Type) := Arg → ScalarQuantity → α
abbrev call_type := @id Arg
abbrev global__SCALAR_TYPES (x : Arg) := ∃ n, x = .scalar n
abbrev contains (x : Arg) (s : Arg → Prop) := s x
abbrev call__is_array_quantity (x : Arg) := ∃ q, x = .arrayQuantity q
abbrev call__to_arr : Arg → Option (List ℝ)
  | .bare xs => some xs
  | _ => none
abbrev isNone (x : Option (List ℝ)) := x = none
abbrev call_getattr (x : Arg) (f : Reflected α) := f x
abbrev orElse (x : Option (Op α)) (y : Unit → Op α) := x.getD (y ())

def route {α : Type} : Op α → Reflected α → ArrayOp α → Option (Op α) → Op α :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "_make_q_array_router._op@original,reflected,array_body,scalar_body" using Operators

theorem scalar_or_reflected (op : Op α) (reflected : Reflected α) (arrays : ArrayOp α)
    (scalar : Option (Op α)) (x : ScalarQuantity) (v : Arg) :
    route op reflected arrays scalar x v =
      match v with
      | .scalar n => (scalar.getD op) x (.scalar n)
      | .arrayQuantity q => reflected (.arrayQuantity q) x
      | .bare xs => arrays x (some xs) (.bare xs)
      | .other => op x .other := by
  cases v <;> simp [route, call_type, global__SCALAR_TYPES, contains, call__is_array_quantity,
    call_getattr, call__to_arr, isNone, orElse]

namespace Fast
open NativeOps
abbrev global_list := ()
abbrev global_tuple := ()
abbrev call_isinstance (a : Argument) (_ : Unit × Unit) := a = .other
export NativeOps.Router (call_getattr call__raq_to_py identical global_NotImplemented)
def route : Router.Fallback → Router.Fallback → Router.Fallback :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "_make_raq_binop_fast._binop@orig,method_name" using Fast

theorem dispatch (f g : Router.Fallback) (q : Q) (v : Argument) :
    route f g q v =
      if v = .other ∨ f q v = .ok none then g q v else f q v := by
  simp only [route, call_isinstance, call_getattr, call__raq_to_py, identical,
    global_NotImplemented, id_eq]
  by_cases h : v = .other <;> simp [h]
end Fast

namespace Number
open ScalarOps

theorem reverse_division (q : ScalarQuantity) (v : ℝ) :
    rightDiv q (.number v) =
      if Special q.registry.registry q.units then .error (.domain .ambiguous)
      else if q.magnitude = 0 then .error .zero
      else .ok ⟨v/q.magnitude,q.units.inv,q.registry⟩ := by
  simp [rightDiv, guard, field_units, field_magnitude, method_inv,
    Except.bind, rebuilt, call_PyZeroDivisionError_new_err]
  by_cases h : Special q.registry.registry q.units <;> simp [h]

theorem exponent (q : ScalarQuantity) (v : ℝ) (m : Option Nat) :
    basePower q v m = (method_dimensionless_value q).map (fun y => v ^ y) := by
  unfold basePower
  cases method_dimensionless_value q <;> rfl

open QuantityKeys in
theorem comparisons (q : ScalarQuantity) (v : Operand) :
    compareBy q v "==" = method___eq__ q v ∧
    compareBy q v "!=" = (method___eq__ q v).map Not ∧
    compareBy q v "lt" = method___lt__ q v ∧
    compareBy q v "le" = method___le__ q v ∧
    compareBy q v "gt" = method___gt__ q v ∧
    compareBy q v "ge" = method___ge__ q v := ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩
end Number
end
end Pintrs.Operators
