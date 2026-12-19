import Pintrs.Identity
import Mathlib.Basic.Real.Basic

/-! Exact real exponents. A missing key represents exponent zero. -/
namespace Pintrs
open RustFragment.Fold
noncomputable section

structure Units where
  entries : Entries ℝ

namespace Units
abbrev Scalar := ℝ
abbrev field_inner := Units.entries
abbrev record_UnitsContainer_inner := Units.mk
abbrev set_inner (_ : Units) := Units.mk
abbrev method_clone {α : Type} := @id α
abbrev method_get := @lookup ℝ
abbrev method_copied := @id (Option ℝ)
abbrev method_unwrap_or := @Option.getD ℝ
abbrev method_to_string := @id String
abbrev method_abs := @abs ℝ _
abbrev call_Some := @some ℝ

def displayPower : ℝ → Option ℝ :=
  rustFoldFromFile% "../../src/units_container.rs" "display_power" using Units

/-- Every power has its exact magnitude in the display, with one implicit. -/
theorem display_power_exact (e : ℝ) : (displayPower e).getD 1 = |e| := by
  simp only [displayPower, method_abs, call_Some, equal_structural]
  split <;> simp_all

def get : Units → String → ℝ :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::get" using Units
def add : Units → String → ℝ → Units :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::add" using Units
def mul : Units → Units → Units :=
  rustFoldFromFile% "../../src/units_container.rs" "&UnitsContainer::Mul::mul" using Units
def div : Units → Units → Units :=
  rustFoldFromFile% "../../src/units_container.rs" "&UnitsContainer::Div::div" using Units
def pow : Units → ℝ → Units :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::pow" using Units
abbrev method_pow := pow
def inv : Units → Units :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::inv" using Units

instance : Mul Units := ⟨mul⟩
instance : Div Units := ⟨div⟩
instance : PartialEq Units := ⟨fun x y => same x.entries y.entries⟩

def Valid (u : Units) := UniqueKeys u.entries ∧ ∀ k, lookup u.entries k ≠ some 0

theorem empty_valid : Valid ⟨[]⟩ := by simp [Valid, UniqueKeys, lookup]

theorem get_eq (u : Units) (q : String) : u.get q = getD u.entries q 0 := rfl

theorem get_add (u : Units) (k q : String) (v : ℝ) :
    (u.add k v).get q = u.get q + if q = k then v else 0 := by
  simp only [get_eq, add, method_clone, method_get, method_copied, method_unwrap_or,
    field_inner, method_to_string, set_inner, id_eq, equal_structural]
  by_cases h : q = k <;> split <;> simp_all [getD]

private theorem combine (op : ℝ → ℝ → ℝ) (hz : ∀ a, op a 0 = a)
    (step : Entries ℝ → String × ℝ → Entries ℝ) (q : String)
    (effect : ∀ s j v, getD (step s (j,v)) q 0 =
      if q = j then op (getD s q 0) v else getD s q 0)
    (xs : Entries ℝ) (hu : UniqueKeys xs) (s : Entries ℝ) :
    getD (xs.foldl step s) q 0 = op (getD s q 0) (getD xs q 0) := by
  induction xs generalizing s with
  | nil => simp [getD, lookup, hz]
  | cons p rest ih =>
    obtain ⟨j,v⟩ := p
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp hu
    by_cases h : q = j
    · subst j
      rw [List.foldl_cons, ih tail, effect]
      simp [getD, lookup, lookup_absent rest q fresh, hz]
    · rw [List.foldl_cons, ih tail, effect]
      simp [getD, lookup, h]

theorem get_mul (u v : Units) (hv : Valid v) (q : String) :
    (u * v).get q = u.get q + v.get q := by
  change (mul u v).get q = _
  simp only [get_eq, mul, field_inner, method_clone, id_eq, record_UnitsContainer_inner]
  refine combine (· + ·) add_zero _ q ?_ _ hv.1 _
  intro s j x
  simp only [getD_insert, getD_ensure, ite_true, equal_structural]
  split <;> simp_all

theorem get_div (u v : Units) (hv : Valid v) (q : String) :
    (u / v).get q = u.get q - v.get q := by
  change (div u v).get q = _
  simp only [get_eq, div, field_inner, method_clone, id_eq, record_UnitsContainer_inner]
  refine combine (· - ·) sub_zero _ q ?_ _ hv.1 _
  intro s j x
  simp only [getD_insert, getD_ensure, ite_true, equal_structural]
  split <;> simp_all

theorem get_pow (u : Units) (hu : Valid u) (p : ℝ) (q : String) :
    (u.pow p).get q = u.get q * p := by
  simp only [get_eq, getD, pow, field_inner, method_clone, id_eq, record_UnitsContainer_inner]
  rw [observe_writes (fun xs => lookup xs q)
    (fun x : ℝ => if x*p ≠ 0 then some (x*p) else none) _ q _ _ hu.1]
  · cases h : lookup u.entries q with
    | none => simp [lookup]
    | some x => by_cases hp : x*p = 0 <;> simp [lookup, hp, -mul_eq_zero]
  · intro s j x
    by_cases hj : q = j <;> by_cases hp : x*p = 0 <;> simp_all [eq_comm]

theorem get_inv (u : Units) (hu : Valid u) (q : String) :
    u.inv.get q = -u.get q := by simp [inv, method_pow, get_pow u hu]

private theorem keep_valid (xs : Entries ℝ) (s : Entries ℝ)
    (step : Entries ℝ → String × ℝ → Entries ℝ) (init : Valid ⟨s⟩)
    (pres : ∀ t k v, Valid ⟨t⟩ → Valid ⟨step t (k,v)⟩) :
    Valid ⟨xs.foldl step s⟩ := by
  induction xs generalizing s with
  | nil => exact init
  | cons p xs ih => exact ih _ (pres _ p.1 p.2 init)

private theorem update_valid (s : Entries ℝ) (k : String) (x : ℝ)
    (hs : Valid ⟨s⟩) :
    Valid ⟨if x = 0 then erase (insert (ensure s k 0) k x) k
           else insert (ensure s k 0) k x⟩ := by
  have hu := unique_insert _ k x (unique_ensure s k 0 hs.1)
  constructor
  · split
    · exact unique_erase _ k hu
    · exact hu
  · intro j
    have old : lookup s j ≠ some 0 := hs.2 j
    by_cases h : j = k <;> split <;> simp_all [ensure] <;> split <;> simp_all

theorem valid_mul (u v : Units) (hu : Valid u) : Valid (u * v) := by
  change Valid (mul u v)
  simp only [mul, field_inner, method_clone, id_eq, record_UnitsContainer_inner]
  refine keep_valid _ _ _ hu ?_
  intro s j x hs
  simp only [getD_insert, getD_ensure, ite_true, equal_structural]
  exact update_valid s j _ hs

theorem valid_div (u v : Units) (hu : Valid u) : Valid (u / v) := by
  change Valid (div u v)
  simp only [div, field_inner, method_clone, id_eq, record_UnitsContainer_inner]
  refine keep_valid _ _ _ hu ?_
  intro s j x hs
  simp only [getD_insert, getD_ensure, ite_true, equal_structural]
  exact update_valid s j _ hs

theorem valid_pow (u : Units) (p : ℝ) : Valid (u.pow p) := by
  simp only [pow, field_inner, method_clone, id_eq, record_UnitsContainer_inner]
  refine keep_valid _ _ _ empty_valid ?_
  intro s j x hs
  simp only [unequal_structural]
  split
  · rename_i h
    refine ⟨unique_insert _ _ _ hs.1, ?_⟩
    intro k
    by_cases hk : k = j
    · simp [hk, h, -mul_eq_zero]
    · simpa [hk] using hs.2 k
  · exact hs

private theorem get_mem (u : Units) (hu : Valid u) (k : String) (x : ℝ) :
    (k,x) ∈ u.entries ↔ u.get k = x ∧ x ≠ 0 := by
  rw [← lookup_mem hu.1, get_eq, getD]
  have hz := hu.2 k
  cases h : lookup u.entries k <;> simp_all
  grind

/-- The registry's comparison agrees with pointwise dimension equality. -/
theorem equal_iff {u v : Units} (hu : Valid u) (hv : Valid v) :
    equal u v ↔ ∀ k, u.get k = v.get k := by
  change same u.entries v.entries ↔ _
  rw [same_iff_perm hu.1 hv.1]
  constructor
  · intro h k
    have hl : lookup u.entries k = lookup v.entries k := by
      apply Option.ext
      intro x
      rw [lookup_mem hu.1, lookup_mem hv.1, h.mem_iff]
    simp [get_eq, getD, hl]
  · intro h
    apply (List.perm_ext_iff_of_nodup (List.Nodup.of_map Prod.fst hu.1)
      (List.Nodup.of_map Prod.fst hv.1)).mpr
    rintro ⟨k,x⟩
    rw [get_mem u hu, get_mem v hv, h]

/-- Division by self leaves no zero-valued entries behind. -/
theorem cancellation (u : Units) (hu : Valid u) : (u / u).entries = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  rintro ⟨k,x⟩
  rw [get_mem _ (valid_div u u hu), get_div u u hu, sub_self]
  simp [eq_comm]

/-- Cancelling a factor restores the original unit, even if a key disappeared
from the intermediate product and was reinserted in a different position. -/
theorem mul_div_cancel (u v : Units) (hu : Valid u) (hv : Valid v) :
    equal (u * v / v) u := by
  apply (equal_iff (valid_div _ _ (valid_mul _ _ hu)) hu).mpr
  intro k
  rw [get_div _ _ hv, get_mul _ _ hv, add_sub_cancel_right]

end Units
end
end Pintrs
