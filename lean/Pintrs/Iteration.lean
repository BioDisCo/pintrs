import Pintrs.Objects

namespace Pintrs.Iteration
open Bindings RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 600000

/-! A Python exception is observed by an arbitrary token. NumPy subclasses
can fail on any read. Conversion to a float and boxing can also fail. -/
abbrev Attempt := Except String
class Access where
  read : List ℝ → Nat → Attempt (Attempt ℝ)
  box : ScalarQuantity → Attempt ScalarQuantity
variable [Access]

export Bindings (field_magnitude field_units field_registry call_Arc_clone)
export NativeOps (call_PyQuantity_from_parts method_bind method_len method_into_any
  method_unbind method_clone)
abbrev method_borrow := @id ArrayQuantity
abbrev call_Vec_with_capacity (_ : Nat) : List ScalarQuantity := []
abbrev method_call_method1 (xs : List ℝ) (op : String) (key : SingletonTuple Nat) :
    Attempt (Attempt ℝ) :=
  if op = "__getitem__" then Access.read xs key.value else .error "unknown method"
abbrev method_extract := @id (Attempt ℝ)
abbrev method_into_pyobject (q : ScalarQuantity) (_ : Unit) := Access.box q
abbrev call_pyo3_types_PyList_new (_ : Unit) (xs : List ScalarQuantity) :
    Attempt (List ScalarQuantity) := .ok xs
abbrev method_call_method0 (xs : List ScalarQuantity) (op : String) :
    Attempt (List ScalarQuantity) :=
  if op = "__iter__" then .ok xs else .error "unknown method"

def iterate : ArrayQuantity → Unit → Attempt (List ScalarQuantity) :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__iter__" using Iteration

def item (q : ArrayQuantity) (i : Nat) : Attempt ScalarQuantity := do
  let value ← Access.read q.magnitude i
  let v ← value
  Access.box ⟨v,q.units,q.registry⟩

omit [Access] in
private theorem append_map (f : Nat → Attempt α) (is : List Nat) (acc : List α) :
    is.foldlM (fun acc i => do
      let x ← f i
      pure (acc ++ [x])) acc = (is.mapM f).map (acc ++ ·) := by
  induction is generalizing acc with
  | nil => simp [pure, Except.pure, Except.map]
  | cons i is ih =>
    rw [List.foldlM_cons, List.mapM_cons]
    cases h : f i with
    | error => rfl
    | ok x =>
      simp only [ih]
      cases is.mapM f <;> simp [bind, pure, Except.pure, Except.map, Except.bind]

theorem ordered (q : ArrayQuantity) :
    iterate q () = (List.range q.magnitude.length).mapM (item q) := by
  let ids := List.range q.magnitude.length
  have eq := append_map (item q) ids []
  have bind_eq {α β : Type} (x : Attempt α) (f : α → Attempt β) :
      Except.bind x f = (x >>= f) := rfl
  simp only [iterate, bind_eq, method_borrow, method_bind, field_magnitude, method_len,
    method_call_method1, ite_true, method_extract, method_into_pyobject, method_clone,
    method_into_any, method_unbind, call_Vec_with_capacity, id_eq]
  simp only [item, bind_assoc] at eq
  let wrap (xs : List ScalarQuantity) : Attempt (List ScalarQuantity) := .ok xs
  erw [eq]
  change Except.bind (((ids.mapM (item q)).map ([] ++ ·))) wrap = ids.mapM (item q)
  cases ids.mapM (item q) <;> rfl

theorem first_error (q : ArrayQuantity) (before after : List Nat) (i : Nat)
    (indices : List.range q.magnitude.length = before ++ i :: after)
    (values : List ScalarQuantity) (ok : before.mapM (item q) = .ok values)
    (err : String) (failure : item q i = .error err) :
    iterate q () = .error err := by
  rw [ordered, indices, List.mapM_append, ok, List.mapM_cons, failure]
  rfl

theorem read_error (q : ArrayQuantity) (i : Nat) (err : String)
    (failure : Access.read q.magnitude i = .error err) : item q i = .error err := by
  rw [item, failure]
  rfl

end
end Pintrs.Iteration
