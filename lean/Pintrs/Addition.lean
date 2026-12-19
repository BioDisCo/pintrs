import Pintrs.Scalar

namespace Pintrs
open RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 900000

class Names where
  resolve : Registry → String → Option String

variable [Names]

namespace Delta
export Rust (Scalar method_next method_iter method_len)
abbrev field_name_map := Names.resolve
abbrev method_get := @id (String → Option String)
abbrev method_contains_key (f : String → Option String) (s : String) := f s ≠ none
abbrev method_is_some_and (x : Option String) (test : String → Prop) := ∃ s, x = some s ∧ test s
abbrev method_starts_with (s t : String) := s.startsWith t = true
abbrev macro_format_2 (s t : String) := match s.toList.reverse with
  | '}' :: '{' :: xs => String.ofList xs.reverse ++ t
  | _ => s.replace "{}" t
abbrev call_Some := @some Units
abbrev call_UnitsContainer_from_single := Units.singleton

def isDelta : Registry → Units → Prop :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::is_delta_unit" using Delta
def delta : Registry → Units → Option Units :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::delta_units_of" using Delta

theorem recognize (r : Registry) (s k : String) (h : Names.resolve r k = some s)
    (u : Units) (hu : u.entries = [(k,1)]) :
    isDelta r u ↔ s.startsWith "delta_" = true := by
  simp [isDelta, method_len, method_iter, hu, method_next, method_is_some_and,
    field_name_map, method_get, h, method_starts_with]

theorem registered (r : Registry) (s k : String) (h : Names.resolve r k = some s)
    (u : Units) (hu : u.entries = [(k,1)]) (hd : Names.resolve r ("delta_" ++ s) ≠ none) :
    delta r u = some (Units.singleton ("delta_" ++ s) 1) := by
  have format : macro_format_2 "delta_{}" s = "delta_" ++ s := by rfl
  simp [delta, method_len, method_iter, hu, method_next, field_name_map, method_get,
    h, method_contains_key, format, hd, call_Some, call_UnitsContainer_from_single]
end Delta

namespace Rust
abbrev method_convert := convert
abbrev method_is_delta_unit := Delta.isDelta
abbrev method_delta_units_of := Delta.delta
abbrev method_unwrap_or_else (x : Option Units) (f : Unit → Units) := x.getD (f ())

def combine : Registry → Units → ℝ → Units → ℝ → Prop → Result (ℝ × Units) :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::offset_log_add_sub" using Rust


theorem difference (r : Registry) (u v : Units) (a b : ℝ)
    (hu : Special r u) (hv : ¬Delta.isDelta r v)
    (hd : dimension r u = dimension r v) :
    combine r u a v b True =
      (if equal u v then .ok (a-b,(Delta.delta r u).getD u) else
        (method_get_root_units r u).bind fun root =>
          (convert r a u root.2).bind fun x =>
          (convert r b v root.2).bind fun y =>
          .ok ((x-y) / factor r u, (Delta.delta r u).getD u)) := by
  obtain ⟨du,eu,vu,gu⟩ := dimensions r u
  obtain ⟨dv,ev,vv,gv⟩ := dimensions r v
  obtain ⟨su,sfu,_⟩ := root_units r u
  obtain ⟨sv,sfv,_⟩ := root_units r v
  have eq : equal du dv := (Units.equal_iff vu vv).mpr (by rw [gu, gv, hd]; exact fun _ => rfl)
  simp only [combine, eu, ev, sfu, sfv, Except.bind, unequal, eq, not_true,
    ite_false, ite_true, special_iff, hu, method_is_delta_unit, hv,
    method_convert, method_delta_units_of, method_unwrap_or_else, method_clone, id_eq]
  by_cases same : equal u v <;> simp only [same, ite_false, ite_true]
  cases convert r a u su <;> first | rfl | cases convert r b v su <;> rfl

theorem delta_step (r : Registry) (u v : Units) (a b : ℝ)
    (hu : Special r u) (hv : Delta.isDelta r v)
    (hd : dimension r u = dimension r v) :
    combine r u a v b False = .ok (a + b * (factor r v / factor r u), u) ∧
    combine r u a v b True = .ok (a - b * (factor r v / factor r u), u) := by
  obtain ⟨du,eu,vu,gu⟩ := dimensions r u
  obtain ⟨dv,ev,vv,gv⟩ := dimensions r v
  obtain ⟨su,sfu,_⟩ := root_units r u
  obtain ⟨sv,sfv,_⟩ := root_units r v
  have eq : equal du dv := (Units.equal_iff vu vv).mpr (by rw [gu, gv, hd]; exact fun _ => rfl)
  simp [combine, eu, ev, sfu, sfv, Except.bind, unequal, eq, special_iff, hu,
    method_is_delta_unit, hv, method_clone]

theorem reject_absolute_sum (r : Registry) (u v : Units) (a b : ℝ)
    (hu : Special r u) (hv : ¬Delta.isDelta r v) :
    combine r u a v b False = .error
      (if dimension r u = dimension r v then .ambiguous else .dimension) := by
  obtain ⟨du,eu,vu,gu⟩ := dimensions r u
  obtain ⟨dv,ev,vv,gv⟩ := dimensions r v
  obtain ⟨su,sfu,_⟩ := root_units r u
  obtain ⟨sv,sfv,_⟩ := root_units r v
  have eq : equal du dv ↔ dimension r u = dimension r v := by
    rw [Units.equal_iff vu vv, ← gu, ← gv, funext_iff]
  simp [combine, eu, ev, sfu, sfv, Except.bind, unequal, eq, special_iff, hu,
    method_is_delta_unit, hv]
  split <;> rfl

end Rust

namespace ScalarOps
open Bindings
export Bindings (call_OnceCell_new record_PyQuantity_magnitude_units_registry_cached_dim_cached_registry_obj)
abbrev method_offset_log_add_sub (r : Snapshot) := Rust.combine r.registry

def method___add__ : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__add__" using ScalarOps
def rightAdd : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__radd__" using ScalarOps
def method___sub__ : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__sub__" using ScalarOps
def rightSub : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__rsub__" using ScalarOps

theorem linear (q p : ScalarQuantity)
    (hq : ¬ Special q.registry.registry q.units)
    (hp : ¬ Special q.registry.registry p.units) (hne : ¬ equal q.units p.units)
    (hd : dimension q.registry.registry p.units = dimension q.registry.registry q.units) :
    let scaled := p.magnitude * (factor q.registry.registry p.units / factor q.registry.registry q.units)
    method___add__ q (.quantity p) = .ok ⟨q.magnitude + scaled,q.units,q.registry⟩ ∧
    method___sub__ q (.quantity p) = .ok ⟨q.magnitude - scaled,q.units,q.registry⟩ := by
  simp [method___add__, method___sub__, method_is_non_multiplicative, method_lock,
    field_registry, method_unwrap, field_units, field_magnitude, method_get_conversion_factor,
    special_iff, conversion_factor, method_to_py, hp, hq, hd, hne, Except.bind, rebuilt]
  exact ⟨rfl,rfl⟩


theorem special_addition (q p : ScalarQuantity)
    (h : Special q.registry.registry q.units ∨ Special q.registry.registry p.units) :
    let op := fun subtract => (method_to_py (Rust.combine q.registry.registry q.units
      q.magnitude p.units p.magnitude subtract)).map fun (v,u) =>
        (⟨v,u,q.registry⟩ : ScalarQuantity)
    method___add__ q (.quantity p) = op False ∧ method___sub__ q (.quantity p) = op True := by
  simp only [method___add__, method___sub__, method_is_non_multiplicative,
    method_lock, field_registry, method_unwrap, field_units, field_magnitude, id_eq, special_iff,
    method_offset_log_add_sub, ite_prop_iff_or, rebuilt]
  by_cases hh : Special q.registry.registry q.units
  · simp [hh]
    constructor <;> unfold Except.bind Except.map <;> split <;> rfl
  · simp [hh, h.resolve_left hh]
    constructor <;> unfold Except.bind Except.map <;> split <;> rfl

theorem reverse (q : ScalarQuantity) (v : Operand) :
    rightAdd q v = method___add__ q v ∧
    rightSub q v = (method___sub__ q v).map negate := by
  refine ⟨rfl, ?_⟩
  unfold rightSub
  cases method___sub__ q v <;> rfl

end ScalarOps

end
end Pintrs
