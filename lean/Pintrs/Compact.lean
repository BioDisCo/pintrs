import Pintrs.Scalar

/-! No correctness hypothesis on prefix selection. Even a colliding name or
an unparseable suggestion must not create an unvalidated unit. -/
namespace Pintrs.Compact
open Bindings
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 600000

class Suggestion where
  name : Snapshot → ℝ → Units → Option String
variable [Suggestion]
abbrev method_compact_candidate := Suggestion.name
export Bindings (field_magnitude field_units field_registry method_lock method_unwrap
  method_parse_unit_expr method_convert method_to_py method_rebuild)
export ScalarOps (method_clone method_is_non_multiplicative)

def compact : ScalarQuantity → Option String → Result ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::to_compact" using Compact

theorem requested (q : ScalarQuantity) (s : String) :
    compact q (some s) = Except.bind (method__to q s) (fun p => compact p none) := by
  cases h : q.registry.parse s with
  | error =>
    simp [compact, method__to, method_to_py, method_parse_unit_expr,
      method_lock, method_unwrap, field_registry, h, Except.bind]
  | ok v =>
    cases hc : Rust.convert q.registry.registry q.magnitude q.units v <;>
      simp only [compact, method__to, method_to_py, method_parse_unit_expr, field_magnitude,
        field_units, method_lock, method_unwrap, field_registry, id_eq, h, method_convert,
        Exceptions.outcome_preserved, Except.bind, hc]
    rfl

theorem special (q : ScalarQuantity) (h : Special q.registry.registry q.units) :
    compact q none = .ok q := by
  simp [compact, method_lock, method_unwrap, method_clone, field_registry, field_units,
    method_is_non_multiplicative, special_iff, h, Except.bind]
  rfl

theorem validated (q : ScalarQuantity) :
    compact q none = .ok q ∨
    ∃ name v y, q.registry.parse name = .ok v ∧
      Rust.convert q.registry.registry q.magnitude q.units v = .ok y ∧
      compact q none = .ok ⟨y,v,q.registry⟩ := by
  by_cases hs : Special q.registry.registry q.units
  · exact Or.inl (special q hs)
  simp only [compact, method_lock, method_unwrap, method_clone, field_registry, field_units,
    field_magnitude, id_eq, method_is_non_multiplicative, special_iff, hs, ite_false, Except.bind,
    method_parse_unit_expr, method_convert, method_compact_candidate]
  cases Suggestion.name q.registry q.magnitude q.units with
  | none => exact Or.inl rfl
  | some s =>
    cases hp : q.registry.parse s with
    | error => simp [hp, Option.elim]; exact Or.inl rfl
    | ok v =>
      cases hc : Rust.convert q.registry.registry q.magnitude q.units v with
      | error => simp [hp, hc, Option.elim]; exact Or.inl rfl
      | ok y =>
        right
        refine ⟨s,v,y,hp,hc,?_⟩
        simp [hp,hc,Option.elim]
        rfl

theorem conservation (q : ScalarQuantity) (s : Scale)
    (hu : Denotes q.registry.registry q.units s) (hs : s.Valid)
    (valid : ∀ name v, q.registry.parse name = .ok v →
      dimension q.registry.registry q.units = dimension q.registry.registry v →
      ∃ d, Denotes q.registry.registry v d ∧ d.Valid ∧ d.accepts (s.physical q.magnitude)) :
    ∃ p d, compact q none = .ok p ∧ p.registry = q.registry ∧
      Denotes q.registry.registry p.units d ∧ d.Valid ∧
      d.physical p.magnitude = s.physical q.magnitude := by
  rcases validated q with h | ⟨name,v,y,hp,hc,ho⟩
  · exact ⟨q,s,h,rfl,hu,hs,rfl⟩
  have eq : dimension q.registry.registry q.units = dimension q.registry.registry v := by
    by_contra h
    rw [reject_incompatible h] at hc
    contradiction
  obtain ⟨d,hv,hd,hx⟩ := valid name v hp eq
  obtain ⟨z,hz,hphys⟩ := convert_physical hu hv hs hd eq q.magnitude hx
  rw [hc] at hz
  cases hz
  exact ⟨_,d,ho,rfl,hv,hd,hphys⟩

end
end Pintrs.Compact
