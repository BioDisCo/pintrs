import Pintrs.Bindings

namespace Pintrs.Bindings
open RustFragment.Fold
open scoped Classical
noncomputable section

abbrev method_is_empty (xs : List String) : Prop := xs = []
abbrev method_unwrap_or_default (xs : Option (List String)) := xs.getD []
abbrev call_Some := @some Units
abbrev call_drop (_ : Snapshot) := ()
abbrev method_get_dimensionality (r : Snapshot) := Rust.method_get_dimensionality r.registry

def method_to_preferred : ScalarQuantity → Option (List String) → Result ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::to_preferred" using Bindings
def preferInPlace : ScalarQuantity → Option (List String) → Result Unit × ScalarQuantity :=
  rustPyO3StateFromFile% "../../src/lib.rs" "PyQuantity::ito_preferred" using Bindings

def method_to_unprefixed : ScalarQuantity → Result ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::to_unprefixed" using Bindings
def unprefixInPlace : ScalarQuantity → Result Unit × ScalarQuantity :=
  rustPyO3StateFromFile% "../../src/lib.rs" "PyQuantity::ito_unprefixed" using Bindings
def reduced : ScalarQuantity → Result ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::to_reduced_units" using Bindings
def reduceInPlace : ScalarQuantity → Result Unit × ScalarQuantity :=
  rustPyO3StateFromFile% "../../src/lib.rs" "PyQuantity::ito_reduced_units" using Bindings

/-- All four paths return the same reading and the same root expression. -/
theorem fallbacks (q : ScalarQuantity) :
    method_to_preferred q none = method_to_base_units q ∧
    method_to_preferred q (some []) = method_to_base_units q ∧
    method_to_unprefixed q = method_to_base_units q ∧ reduced q = method_to_base_units q ∧
    unprefixInPlace q = method_ito_base_units q ∧ reduceInPlace q = method_ito_base_units q := by
  simp [method_to_preferred, method_is_empty, method_unwrap_or_default, method_to_unprefixed,
    reduced, unprefixInPlace, reduceInPlace, method_ito_base_units]

theorem preferred_atomic (q : ScalarQuantity) (names : Option (List String)) :
    preferInPlace q names = match method_to_preferred q names with
      | .error e => (.error e, q)
      | .ok q' => (.ok (), ⟨q'.magnitude,q'.units,q.registry⟩) := by
  unfold preferInPlace
  cases method_to_preferred q names <;> rfl

/-- Each position is checked only after all preceding incompatible entries. -/
def firstCompatible (r : Snapshot) (u : Units) : List String → Result (Option Units)
  | [] => .ok none
  | name :: more =>
    match r.parse name with
    | .error e => .error e
    | .ok w => if dimension r.registry w = dimension r.registry u then .ok (some w)
      else firstCompatible r u more

theorem preference (q : ScalarQuantity) (names : List String) :
    method_to_preferred q (some names) =
      match firstCompatible q.registry q.units names with
      | .error e => .error e
      | .ok none => method_to_base_units q
      | .ok (some dst) =>
        (Rust.convert q.registry.registry q.magnitude q.units dst).map
          (fun m => ⟨m,dst,q.registry⟩) := by
  obtain ⟨d,hd,hv,he⟩ := dimensions q.registry.registry q.units
  simp only [method_to_preferred, method_is_empty, method_unwrap_or_default, Option.getD_some,
    method_lock, method_unwrap, method_to_py, Exceptions.outcome_preserved, method_parse_unit_expr,
    method_get_dimensionality, field_registry, field_units, field_magnitude, method_convert,
    id_eq, hd, Except.bind, call_Some]
  split
  · subst names
    rfl
  · rename_i hn
    clear hn
    induction names with
    | nil => rfl
    | cons name tail ih =>
      rw [foldUntilM, firstCompatible]
      cases hp : q.registry.parse name with
      | error => rfl
      | ok w =>
        obtain ⟨dw,hw,hvw,hew⟩ := dimensions q.registry.registry w
        have eq : equal dw d ↔ dimension q.registry.registry w =
            dimension q.registry.registry q.units := by
          rw [Units.equal_iff hvw hv, ← hew, ← he, funext_iff]
        by_cases h : dimension q.registry.registry w = dimension q.registry.registry q.units <;>
          simp only [hw, eq, h, ite_false, ite_true]
        · dsimp [bind, Except.bind, pure, Except.pure, Option.elim]
          cases Rust.convert q.registry.registry q.magnitude q.units w <;> rfl
        · exact ih
end
end Pintrs.Bindings
