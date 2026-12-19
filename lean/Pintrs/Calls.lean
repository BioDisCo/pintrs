import Pintrs.Objects

namespace Pintrs.Calls
open Bindings RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 550000

export Bindings (field_magnitude field_units field_registry method_lock method_unwrap
  method_to_py method_convert method_parse_unit_expr field_inner)
export Objects (call_Python_with_gil method_unbind)
export ScalarOps (method_abs)
abbrev method_import (_ : Unit) (name : String) : Result String := .ok name
abbrev method_getattr (name key : String) : Result (String × String) := .ok (name,key)

namespace Duration
export Calls (call_Python_with_gil field_magnitude field_units field_registry method_lock
  method_unwrap method_to_py method_convert method_parse_unit_expr method_import method_getattr
  method_unbind)
abbrev method_call1 (name : String × String) (args : Nat × ℝ) :
    Result ((String × String) × Nat × ℝ) := .ok (name,args)
def duration : ScalarQuantity → Result ((String × String) × Nat × ℝ) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::to_timedelta" using Duration

theorem seconds (q : ScalarQuantity) (v : Units) (h : q.registry.parse "second" = .ok v)
    {s : Scale} (hu : Denotes q.registry.registry q.units s)
    (hv : Denotes q.registry.registry v (.linear 1)) (hs : s.Valid)
    (eq : dimension q.registry.registry q.units = dimension q.registry.registry v) :
    duration q = .ok (("datetime","timedelta"),0,s.physical q.magnitude) := by
  obtain ⟨y,hy,phys⟩ := convert_physical hu hv hs (by simp [Scale.Valid]) eq q.magnitude trivial
  simp [Scale.physical] at phys
  simp only [duration, method_parse_unit_expr, field_magnitude, field_units, field_registry,
    method_lock, method_unwrap, method_to_py, method_convert, id_eq, h, Except.bind,
    Exceptions.outcome_preserved, hy, phys]
  rfl
end Duration

abbrev method_clone := Objects.cloneScalar
abbrev method_into_pyobject (q : ScalarQuantity) (_ : Unit) : Result ScalarQuantity := .ok q
abbrev method_call1 (name : String × String) (args : ScalarQuantity × ℝ) :
    Result ((String × String) × ScalarQuantity × ℝ) := .ok (name,args)
def uncertainty : ScalarQuantity → ℝ → Prop → Result ((String × String) × ScalarQuantity × ℝ) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::plus_minus" using Calls

theorem measurement (q : ScalarQuantity) (error : ℝ) (relative : Prop) :
    uncertainty q error relative =
      .ok (("pintrs","Measurement"),q,if relative then |q.magnitude| * error else error) := by
  by_cases h : relative <;> simp only [uncertainty, h, ite_false, ite_true] <;> rfl

namespace Names
variable [Catalog.Data]
export Calls (field_inner method_lock method_unwrap method_unbind method_to_py)
export Catalog (method_get_canonical_name)
abbrev method_get_all_unit_names (r : Snapshot) := Catalog.Index.names (Catalog.Data.catalog r)
abbrev method_sort (xs : List String) := xs.mergeSort (fun a b => decide (a ≤ b))
abbrev call_pyo3_types_PyList_new (_ : Unit) (xs : List String) : Result (List String) := .ok xs
abbrev method_call_method0 (xs : List String) (op : String) : Result (List String) :=
  if op = "__iter__" then .ok xs else .error .undefined
def names : Snapshot → Unit → Result (List String) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::__iter__" using Names

theorem sorted (r : Snapshot) :
    ∃ xs, names r () = .ok xs ∧ xs.Perm (method_get_all_unit_names r) ∧ xs.Pairwise (· ≤ ·) := by
  refine ⟨method_sort (method_get_all_unit_names r),rfl,List.mergeSort_perm _ _,?_⟩
  have tr : ∀ a b c : String, decide (a ≤ b) = true → decide (b ≤ c) = true →
      decide (a ≤ c) = true := by simp; exact fun _ _ _ => String.le_trans
  have tot : ∀ a b : String, (decide (a ≤ b) || decide (b ≤ a)) = true := by
    simp; exact String.le_total
  simpa [method_sort] using List.pairwise_mergeSort tr tot (method_get_all_unit_names r)

abbrev Parts := List (String × String × String)
class Prefixes where
  split : Snapshot → String → Parts
variable [Prefixes]
abbrev method_parse_prefix_and_unit := Prefixes.split
def parts : Snapshot → String → Result Parts :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::parse_unit_name" using Names

theorem checked (r : Snapshot) (s : String) :
    parts r s = (Catalog.name r s).map (fun _ => Prefixes.split r s) := by
  simp only [parts,Catalog.name,field_inner,method_lock,method_unwrap,method_to_py,
    id_eq,Exceptions.outcome_preserved,method_parse_prefix_and_unit]
  cases method_get_canonical_name r s <;> rfl
end Names

end
end Pintrs.Calls
