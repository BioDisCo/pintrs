import Pintrs.Units

namespace Pintrs.Units
open RustFragment.Fold
noncomputable section

abbrev method_is_empty (xs : Entries ℝ) := xs = []
abbrev method_iter := @id (Entries ℝ)
abbrev method_keys (xs : Entries ℝ) := xs.map Prod.fst
abbrev method_len := @List.length (String × ℝ)
abbrev method_contains_key (xs : Entries ℝ) (key : String) := lookup xs key ≠ none

def call_Self_new : Units :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::new" using Units
def defaultUnits : Units :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::Default::default" using Units
def singleton : String → ℝ → Units :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::from_single" using Units
def normalize : Entries ℝ → Units :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::from_map" using Units
def rename : Units → String → String → Units :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::rename" using Units
def map : Units → Entries ℝ :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::inner_map" using Units
def keys : Units → List String :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::keys" using Units
def iter : Units → Entries ℝ :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::iter" using Units
def size : Units → Nat :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::len" using Units
def isEmpty : Units → Prop :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::is_empty" using Units
def contains : Units → String → Prop :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::contains" using Units

theorem default_empty : defaultUnits.Valid ∧ defaultUnits.isEmpty := ⟨empty_valid,rfl⟩

theorem views (u : Units) :
    u.iter = u.map ∧ u.keys = u.iter.map Prod.fst ∧ u.size = u.keys.length ∧
    (u.isEmpty ↔ u.size = 0) := by
  simp [iter, map, keys, size, isEmpty, method_is_empty, method_len, method_keys, method_iter]

theorem empty_iff (u : Units) (hu : u.Valid) :
    u.isEmpty ↔ ∀ k, u.get k = 0 := by
  constructor
  · intro h k
    change u.entries = [] at h
    simp [get_eq, h, getD, lookup]
  · intro h
    apply List.eq_nil_iff_forall_not_mem.mpr
    rintro ⟨k,v⟩ e
    have hm := (lookup_mem hu.1 k v).mpr e
    have hv := h k
    rw [get_eq, getD, hm] at hv
    exact hu.2 k (by simpa [show v = 0 from hv] using hm)

theorem contains_iff (u : Units) (hu : u.Valid) (k : String) :
    u.contains k ↔ u.get k ≠ 0 := by
  have hn := hu.2 k
  simp only [contains, field_inner, method_contains_key, get_eq, getD]
  cases he : lookup u.entries k <;> simp_all

theorem singleton_spec (name : String) (p : ℝ) (k : String) :
    (singleton name p).Valid ∧ (singleton name p).get k = if k = name then p else 0 := by
  by_cases h : p = 0 <;> simp [singleton, h, record_UnitsContainer_inner, RustFragment.Fold.insert,
    Valid, UniqueKeys, get_eq, getD, lookup]
  all_goals split <;> simp_all

theorem normalize_lookup (xs : Entries ℝ) (h : UniqueKeys xs) (k : String) :
    lookup (normalize xs).entries k = (lookup xs k).filter (· != 0) := by
  unfold normalize
  rw [observe_writes (fun u : Units => lookup u.entries k)
    (fun p : ℝ => if p ≠ 0 then some p else none) _ k _ _ h]
  · cases e : lookup xs k with
    | none => rfl
    | some p => by_cases hp : p = 0 <;> simp [hp, Option.filter,lookup]
  · intro u j p
    by_cases hj : k = j <;> by_cases hp : p = 0 <;>
      simp [hj, Ne.symm, hp, set_inner, field_inner]

/-- Renaming moves exactly one exponent, replacing an existing destination.
The old key vanishes unless both names coincide. -/
theorem rename_lookup (u : Units) (old new k : String) :
    lookup (u.rename old new).entries k =
      if k = new ∧ lookup u.entries old ≠ none then lookup u.entries old
      else if k = old then none else lookup u.entries k := by
  simp only [rename, method_clone, method_get, method_to_string, set_inner, field_inner, id_eq]
  cases e : lookup u.entries old <;> simp [Option.elim]

end
end Pintrs.Units
