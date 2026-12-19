import Pintrs.Units
import Pintrs.Conversion

/-! A registry snapshot supplies resolved definitions. Cache population is
transparent and successful for every referenced name. -/
namespace Pintrs
open RustFragment.Fold
open scoped Classical
noncomputable section

structure Entry where
  factor : ℝ
  root : Units
  rootValid : root.Valid
  dim : Units
  valid : dim.Valid
  offset : ℝ
  log : Option (ℝ × ℝ)

abbrev Registry := String → Entry

/-- Coordinate of the physical dimension in a chosen base dimension. -/
def dimension (r : Registry) (u : Units) (k : String) : ℝ :=
  (u.entries.map fun (name, p) => (r name).dim.get k * p).sum

/-- Reference scale of a product of powers of multiplicative units. -/
def factor (r : Registry) (u : Units) : ℝ :=
  (u.entries.map fun (name, p) => (r name).factor ^ p).prod

namespace Cache

structure State where
  resolve : String → Result Entry
  data : Entries Entry

abbrev field_unit_info_cache := State.data
abbrev set_unit_info_cache (s : State) (xs : Entries Entry) := {s with data := xs}
abbrev method_to_string := @id String
abbrev method_contains_key (xs : Entries Entry) (k : String) := (lookup xs k).isSome = true
abbrev method_resolve_unit_ref := State.resolve

def populate : State → String → Result Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::ensure_unit_info_cached" using Cache

def Coherent (s : State) := UniqueKeys s.data ∧
  ∀ k v, lookup s.data k = some v → s.resolve k = .ok v

/-- Hits and misses expose exactly the resolved entry, without changing any
other key. Failed resolution leaves the cache unchanged. -/
theorem populate_correct (s : State) (h : Coherent s) (k : String) :
    match s.resolve k with
    | .error e => populate s k = (.error e, s)
    | .ok v => ∃ t, populate s k = (.ok (), t) ∧ Coherent t ∧ t.resolve = s.resolve ∧
        lookup t.data k = some v ∧ ∀ j, j ≠ k → lookup t.data j = lookup s.data j := by
  cases hk : lookup s.data k with
  | some v =>
    rw [h.2 k v hk]
    exact ⟨s, by simp [populate, field_unit_info_cache, method_contains_key, hk],
      h, rfl, hk, fun _ _ => rfl⟩
  | none =>
    cases hr : s.resolve k with
    | error e =>
      simp [populate, field_unit_info_cache, method_contains_key, hk, bindStateResult,
        method_resolve_unit_ref, hr]
    | ok v =>
      refine ⟨{s with data := insert s.data k v}, ?_, ?_, rfl, by simp, ?_⟩
      · simp [populate, field_unit_info_cache, method_contains_key, hk, bindStateResult,
          method_resolve_unit_ref, hr, set_unit_info_cache, method_to_string]
      · refine ⟨unique_insert _ _ _ h.1, ?_⟩
        intro j w hw
        by_cases hj : j = k
        · subst j
          simp only [lookup_insert, ite_true, Option.some.injEq] at hw
          exact hw ▸ hr
        · exact h.2 j w (by simpa [hj] using hw)
      · intro j hj
        simp [hj]

end Cache

namespace Rust
abbrev Scalar := ℝ
abbrev method_iter := Units.entries
abbrev method_next := @List.head? (String × ℝ)
abbrev method_len (u : Units) := u.entries.length
abbrev method_pow := Units.pow
abbrev method_powf := Real.rpow
abbrev call_UnitsContainer_new : Units := ⟨[]⟩
abbrev method_clone := @id Units
abbrev method_to_string {α : Type} (_ : α) := ()
abbrev call_Some := @some Units
abbrev call_Box_new := @id Error
abbrev record_PintError_DimensionalityError_src_units_dst_units_src_dim_dst_dim
    (_ _ : Unit) (_ _ : Option Units) := Error.dimension
abbrev record_PintError_UndefinedUnitError_unit_name (_ : Unit) := Error.undefined
-- By populate_correct, any coherent starting cache has the same observation.
abbrev method_ensure_unit_info_cached (r : Registry) (k : String) :=
  (Cache.populate ⟨fun name => .ok (r name), []⟩ k).1
abbrev field_unit_info_cache := @id Registry
abbrev method_get (r : Registry) (k : String) := some (r k)
abbrev index (r : Registry) (k : String) := r k
abbrev field_0 := Entry.factor
abbrev field_1 := Entry.root
abbrev field_2 := Entry.dim

-- Each unwrap occurs after cache population or a singleton length check.
local instance : Inhabited Entry :=
  ⟨⟨1, ⟨[]⟩, Units.empty_valid, ⟨[]⟩, Units.empty_valid, 0, none⟩⟩
abbrev method_unwrap {α : Type} [Inhabited α] (v : Option α) := v.getD default

namespace Single
export Rust (Scalar method_iter method_next method_len)
abbrev call_Some := @some String
abbrev method_as_str := @id String
end Single

def method_single_name : Units → Option String :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::single_name" using Single

theorem single_name {u : Units} {k : String} (h : method_single_name u = some k) :
    u.entries = [(k,1)] := by
  by_cases len : u.entries.length = 1
  · obtain ⟨⟨a,p⟩,hp⟩ := List.length_eq_one_iff.mp len
    simp [method_single_name, method_len, method_iter, method_next, hp, Single.call_Some,
      Single.method_as_str] at h
    rw [hp,h.1,h.2]
  · simp [method_single_name, method_len, len] at h

def method_get_unit_dimensionality : Registry → String → Result Units :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_unit_dimensionality" using Rust
def method_get_unit_factor : Registry → String → Result ℝ :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_unit_factor" using Rust
def method_get_dimensionality : Registry → Units → Result Units :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_dimensionality" using Rust
def method_get_root_factor : Registry → Units → Result ℝ :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_root_factor" using Rust
def method_get_unit_root_units : Registry → String → Result (ℝ × Units) :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_unit_root_units" using Rust
def method_get_root_units : Registry → Units → Result (ℝ × Units) :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_root_units" using Rust
def method_get_conversion_factor : Registry → Units → Units → Result ℝ :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_conversion_factor" using Rust
end Rust

open Rust

@[simp] theorem cached (r : Registry) (k : String) :
    method_ensure_unit_info_cached r k = .ok () := rfl
@[simp] theorem cached_dimension (r : Registry) (k : String) :
    method_get_unit_dimensionality r k = .ok (r k).dim := rfl
@[simp] theorem cached_factor (r : Registry) (k : String) :
    method_get_unit_factor r k = .ok (r k).factor := rfl
@[simp] theorem cached_root (r : Registry) (k : String) :
    method_get_unit_root_units r k = .ok ((r k).factor, (r k).root) := rfl

private theorem fold_ok (f : α → β → α) (init : α) (xs : List β) :
    xs.foldlM (fun acc x => Except.ok (ε := Error) (f acc x)) init =
      .ok (xs.foldl f init) := List.foldlM_pure (m := Result) (f := f)

private theorem accumulate (step : Units → String × ℝ → Units) (r : Registry)
    (pres : ∀ acc k v, acc.Valid → (step acc (k,v)).Valid)
    (effect : ∀ acc k v q, (step acc (k,v)).get q =
      acc.get q + (r k).dim.get q * v)
    (xs : Entries ℝ) (init : Units) (hi : init.Valid) :
    (xs.foldl step init).Valid ∧
    ∀ q, (xs.foldl step init).get q = init.get q + dimension r ⟨xs⟩ q := by
  induction xs generalizing init with
  | nil => simp [hi, dimension]
  | cons p tail ih =>
    obtain ⟨k,v⟩ := p
    obtain ⟨h, e⟩ := ih _ (pres init k v hi)
    exact ⟨h, fun q => by simp [e, effect, dimension, add_assoc]⟩

/-- The dimensionality loop produces a normalized map and the sum of all
weighted contributions, even when several units share base dimensions. -/
theorem dimensions (r : Registry) (u : Units) :
    ∃ d, method_get_dimensionality r u = .ok d ∧ d.Valid ∧ d.get = dimension r u := by
  simp only [method_get_dimensionality, method_iter, cached_dimension, Except.bind, fold_ok]
  cases hname : method_single_name u
  case some k =>
    refine ⟨(r k).dim,rfl,(r k).valid,funext fun j => ?_⟩
    simp [dimension, single_name hname]
  refine ⟨_, rfl, ?_⟩
  have h := accumulate (fun acc p => acc * (r p.1).dim.pow p.2) r
    (fun a _ _ => Units.valid_mul a _)
    (fun a k v q => by rw [Units.get_mul _ _ (Units.valid_pow _ _),
      Units.get_pow _ (r k).valid]) u.entries _ Units.empty_valid
  refine ⟨h.1, funext fun q => ?_⟩
  simpa [Units.get_eq, getD, lookup] using h.2 q

theorem root_factor (r : Registry) (u : Units) :
    method_get_root_factor r u = .ok (factor r u) := by
  simp only [method_get_root_factor, method_iter, cached_factor, Except.bind, fold_ok]
  simp [factor, List.prod_eq_foldl, List.foldl_map, method_powf]

def rootPower (r : Registry) (u : Units) (k : String) : ℝ :=
  (u.entries.map fun (name, p) => (r name).root.get k * p).sum

private theorem collect_roots (r : Registry) (xs : Entries ℝ) (init : ℝ × Units)
    (hi : init.2.Valid) :
    let result := xs.foldl (fun (t : ℝ × Units) p =>
      (t.1 * (r p.1).factor ^ p.2, t.2 * (r p.1).root.pow p.2)) init
    result.1 = init.1 * factor r ⟨xs⟩ ∧ result.2.Valid ∧
      ∀ k, result.2.get k = init.2.get k + rootPower r ⟨xs⟩ k := by
  induction xs generalizing init with
  | nil => simp [hi, factor, rootPower]
  | cons p tail ih =>
    obtain ⟨j,v⟩ := p
    obtain ⟨hf,hv,hk⟩ := ih (init.1 * (r j).factor ^ v, init.2 * (r j).root.pow v)
      (Units.valid_mul _ _ hi)
    refine ⟨hf.trans (by simp [factor, mul_assoc]), hv, fun k => (hk k).trans ?_⟩
    simp [Units.get_mul _ _ (Units.valid_pow _ _), Units.get_pow _ (r j).rootValid,
      rootPower, add_assoc]

/-- The two accumulators produce the reference factor and all root powers
in a single pass, even when some contributions cancel. -/
theorem root_units (r : Registry) (u : Units) :
    ∃ w, method_get_root_units r u = .ok (factor r u, w) ∧ w.Valid ∧
      w.get = rootPower r u := by
  simp only [method_get_root_units, method_iter, cached_root, Except.bind, fold_ok]
  cases hname : method_single_name u
  case some k =>
    refine ⟨(r k).root,?_,(r k).rootValid,funext fun j => ?_⟩
    · simp [factor, single_name hname]
    · simp [rootPower, single_name hname]
  obtain ⟨hf,hv,hk⟩ := collect_roots r u.entries (1,⟨[]⟩) Units.empty_valid
  refine ⟨_, ?_, hv, funext fun k => ?_⟩
  · rw [show factor r u = _ from (one_mul _).symm.trans hf.symm]
    rfl
  · simpa [Units.get_eq, getD, lookup] using hk k

/-- Cached first-power singletons and arbitrary compound expressions are
subject to precisely the same dimensional criterion. -/
theorem conversion_factor (r : Registry) (u v : Units) :
    method_get_conversion_factor r u v =
      if dimension r u = dimension r v then .ok (factor r u / factor r v)
      else .error .dimension := by
  obtain ⟨du,eu,hu,gu⟩ := dimensions r u
  obtain ⟨dv,ev,hv,gv⟩ := dimensions r v
  have eq : equal du dv ↔ dimension r u = dimension r v := by
    rw [Units.equal_iff hu hv, ← gu, ← gv, funext_iff]
  simp only [method_get_conversion_factor, eu, ev, cached, root_factor, Except.bind, unequal, eq,
    method_len, equal_structural, field_0, field_2,
    field_unit_info_cache, index, id_eq, call_Box_new,
    record_PintError_DimensionalityError_src_units_dst_units_src_dim_dst_dim, ite_not]
  split <;> try rfl
  split <;> try rfl
  rename_i h₁ h₂
  obtain ⟨⟨a,p⟩, ha⟩ := List.length_eq_one_iff.mp h₁
  obtain ⟨⟨b,q⟩, hb⟩ := List.length_eq_one_iff.mp h₂
  simp only [method_iter, method_unwrap, method_next, ha, hb, List.head?_cons,
    Option.getD_some, ite_prop_iff_or, and_false, or_false]
  split <;> try rfl
  rename_i powers
  obtain ⟨rfl,rfl⟩ := powers
  split <;> try rfl
  rename_i he
  have sameDim := (Units.equal_iff (r a).valid (r b).valid).mp he
  have hd : dimension r u = dimension r v := by
    funext k
    simp [dimension, ha, hb, sameDim]
  simp [hd, factor, ha, hb]

end
end Pintrs
