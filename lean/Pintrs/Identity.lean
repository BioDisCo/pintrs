import RustFragment
import Mathlib.Data.List.Perm.Subperm
import Mathlib.Data.List.Nodup

/-! IndexMap keys are unique. Exponents here can be raw UInt64 words, including
NaN payloads, or exact numbers in the arithmetic model of the other modules. -/
namespace Pintrs
open RustFragment.Fold

namespace Identity
abbrev field_inner {α : Type} := @id (Entries α)
abbrev method_len {α : Type} := @List.length α
abbrev method_iter {α : Type} := @id (List α)
abbrev method_all {α : Type} (xs : List α) (test : α → Prop) := ∀ x ∈ xs, test x
abbrev method_get {α : Type} := @lookup α
abbrev method_is_some_and {α : Type} (x : Option α) (test : α → Prop) :=
  ∃ v, x = some v ∧ test v
abbrev method_to_bits {α : Type} := @id α
end Identity

def same {α : Type} : Entries α → Entries α → Prop :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::PartialEq::eq" using Identity

theorem lookup_mem {xs : Entries α} (hu : UniqueKeys xs) (k : String) (v : α) :
    lookup xs k = some v ↔ (k, v) ∈ xs := by
  induction xs with
  | nil => simp [lookup]
  | cons p xs ih =>
    obtain ⟨j, x⟩ := p
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp hu
    by_cases h : k = j
    · subst j
      have hn : (k,v) ∉ xs := fun m => fresh (List.mem_map.mpr ⟨(k,v), m, rfl⟩)
      simp [lookup, hn, eq_comm]
    · simp [lookup, h, ih tail]

/-- Equality of containers is exactly equality of their entries up to order. -/
theorem same_iff_perm {xs ys : Entries α} (hx : UniqueKeys xs) (hy : UniqueKeys ys) :
    same xs ys ↔ xs.Perm ys := by
  simp only [same, Identity.field_inner, Identity.method_len, Identity.method_iter,
    Identity.method_all, Identity.method_get, Identity.method_is_some_and,
    Identity.method_to_bits, id_eq, equal_structural, lookup_mem hy, Prod.forall, ite_prop_iff_or]
  constructor
  · intro h
    have sub : xs ⊆ ys := by
      rintro ⟨k,v⟩ hm
      obtain ⟨w, hw, rfl⟩ := h.elim (fun h => h.2 k v hm) (fun h => h.2.elim)
      exact hw
    exact ((List.Nodup.of_map Prod.fst hx).subperm sub).perm_of_length_le
      (h.elim (fun h => Nat.le_of_eq h.1.symm) (fun h => h.2.elim))
  · intro p
    exact Or.inl ⟨p.length_eq, fun k v hm => ⟨v, p.subset hm, rfl⟩⟩

namespace Identity
abbrev WordMap := Entries UInt64
abbrev method_collect := @id WordMap
abbrev field_0 := @Prod.fst String UInt64
abbrev method_cmp (a b : String) := decide (a ≤ b)
abbrev method_sort_by := @List.mergeSort (String × UInt64)

-- Record the typed writes, so the result holds for any deterministic hasher.
abbrev Trace := List (String ⊕ UInt64)
class Token (α : Type) where
  encode : α → String ⊕ UInt64
instance : Token String := ⟨Sum.inl⟩
instance : Token UInt64 := ⟨Sum.inr⟩
abbrev method_hash {α : Type} [Token α] (v : α) (s : Trace) := Token.encode v :: s

def hash : WordMap → Trace → Trace :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::Hash::hash" using Identity

private abbrev byKey (a b : String × UInt64) := method_cmp a.1 b.1

private theorem ordered (xs : WordMap) :
    (xs.mergeSort byKey).Pairwise (fun a b => byKey a b = true) := by
  apply List.pairwise_mergeSort
  · simp only [byKey, method_cmp, decide_eq_true_eq]
    exact fun _ _ _ => String.le_trans
  · simp only [byKey, method_cmp, Bool.or_eq_true, decide_eq_true_eq]
    exact fun _ _ => String.le_total _ _

/-- All insertion histories of the same word map feed identical writes to Hash. -/
theorem equal_hash {xs ys : WordMap} (hx : UniqueKeys xs) (hy : UniqueKeys ys)
    (h : same xs ys) (state : Trace) : hash xs state = hash ys state := by
  have p := (same_iff_perm hx hy).mp h
  have sorted : xs.mergeSort byKey = ys.mergeSort byKey := by
    refine List.Perm.eq_of_pairwise ?_ (ordered xs) (ordered ys)
      ((List.mergeSort_perm xs _).trans (p.trans (List.mergeSort_perm ys _).symm))
    intro a b ha hb hab hba
    exact (List.nodup_map_iff_inj_on (List.Nodup.of_map Prod.fst hy)).mp hy a
      (p.subset (List.mem_mergeSort.mp ha)) b (List.mem_mergeSort.mp hb)
      (String.le_antisymm (of_decide_eq_true hab) (of_decide_eq_true hba))
  unfold hash
  dsimp only [field_inner, method_collect, method_iter, method_sort_by, field_0, id_eq]
  unfold byKey at sorted
  rw [sorted]

end Identity
end Pintrs
