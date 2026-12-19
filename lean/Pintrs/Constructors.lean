import Pintrs.Factory
import Pintrs.UnitAPI

namespace Pintrs.Constructors
open Bindings Factory ScalarOps RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

class DefaultRegistry where
  make : Result Snapshot
variable [DefaultRegistry]

export Factory (Scalar method_extract_PyQuantity method_extract_String method_extract
  method_parse method_map_err call_parse_quantity_string method_is_some method_unwrap_or
  macro_format_2 call_PyValueError_new_err)
export Bindings (field_magnitude field_units field_registry method_lock method_unwrap
  method_convert method_parse_unit_expr call_OnceCell_new call_Arc_clone
  record_PyQuantity_magnitude_units_registry_cached_dim_cached_registry_obj)
export UnitAPI (method_iter method_collect method_map)
export ScalarOps (method_clone method_to_py call_UnitsContainer_new)
export Public (record_PyUnit_units_registry_cached_registry_obj)
abbrev call_RustRegistry_new := DefaultRegistry.make
abbrev call_Mutex_new := @id Snapshot
abbrev call_Arc_new := @id Snapshot
abbrev method_add := Units.add

def unit : String → Py Public.UnitObject :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::new" using Constructors
def quantity [Parser] : Input → Option String → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::new" using Constructors

def items : ScalarQuantity → Entries ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::unit_items" using Constructors
def encode : ScalarQuantity → ℝ × Entries ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::to_tuple" using Constructors
def decode : ℝ × Entries ℝ → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::from_tuple" using Constructors

omit [DefaultRegistry] in
theorem encoded (q : ScalarQuantity) :
    encode q = (q.magnitude,q.units.entries) ∧ items q = q.units.entries := by
  simp [encode, items, method_map, method_iter, method_collect, method_clone,
    field_magnitude, field_units]

theorem fresh [Parser] (r : Snapshot) (hr : DefaultRegistry.make = .ok r)
    (x : Input) (s : Option String) (h : x.tag = .float ∨ x.tag = .int) :
    quantity x s = fast r x.value s := by
  rcases h with h | h <;> simp [quantity, fast, method_extract_PyQuantity, method_extract_String,
    method_extract, h, method_to_py, call_RustRegistry_new, hr, Except.mapError, Except.bind]

theorem parsed (r : Snapshot) (hr : DefaultRegistry.make = .ok r) (s : String) :
    unit s = ((r.parse s).mapError Failure.domain).map fun u => ⟨(),u,r⟩ := by
  simp only [unit, call_RustRegistry_new, hr, method_to_py, Exceptions.outcome_preserved,
    method_parse_unit_expr, Except.mapError, Except.bind]
  cases r.parse s <;> rfl


omit [DefaultRegistry] in
private theorem reconstruct (xs : Entries ℝ) (unique : UniqueKeys xs) (u : Units) :
    ∃ v, xs.foldlM (fun (t : Units) p => Except.ok (ε := Failure) (t.add p.1 p.2)) u = .ok v ∧
      ∀ k, v.get k = u.get k + getD xs k 0 := by
  induction xs generalizing u with
  | nil => exact ⟨u,rfl,fun k => by simp [getD,lookup]⟩
  | cons p xs ih =>
    obtain ⟨j,x⟩ := p
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp unique
    obtain ⟨v,hv,he⟩ := ih tail (u.add j x)
    refine ⟨v,hv,fun k => ?_⟩
    rw [he, Units.get_add]
    by_cases h : k = j
    · subst k
      simp [getD, lookup, lookup_absent xs j fresh]
    · simp [getD, lookup, h]

theorem tuple_round_trip (q : ScalarQuantity) (hq : q.units.Valid)
    (r : Snapshot) (hr : DefaultRegistry.make = .ok r) :
    ∃ u, decode (encode q) = .ok ⟨q.magnitude,u,r⟩ ∧ u.get = q.units.get := by
  obtain ⟨v,hv,he⟩ := reconstruct q.units.entries hq.1 call_UnitsContainer_new
  refine ⟨v,?_,?_⟩
  · rw [(encoded q).1]
    simp only [decode, method_add, hv, Except.bind, call_RustRegistry_new,
      hr, method_to_py, Exceptions.outcome_preserved, Except.mapError]
    rfl
  · funext k
    rw [he]
    change 0 + q.units.get k = q.units.get k
    exact zero_add _

end
end Pintrs.Constructors
