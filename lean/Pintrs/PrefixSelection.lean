import Pintrs.Compact
import Pintrs.Resolution
namespace Pintrs.PrefixSelection
open RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

namespace Table
abbrev Scalar := ℚ
abbrev literal_f64_bits (bits : Nat) := (finiteBinary64 bits.toUInt64).getD 0
def scales : List (String × ℚ) :=
  rustFoldFromFile% "../../src/registry.rs" "si_scales" using Table

theorem positive : ∀ a ∈ scales, 0 < a.2 := by decide +kernel
theorem ordered : scales.Pairwise (fun a b => a.2 < b.2) := by decide +kernel
theorem names : scales.map Prod.fst =
    ["quecto","ronto","yocto","zepto","atto","femto","pico","nano","micro",
     "milli","centi","deci","","deca","hecto","kilo","mega","giga","tera",
     "peta","exa","zetta","yotta","ronna","quetta"] := by rfl
end Table

abbrev Scalar := ℝ
abbrev Prefix := Resolution.Prefix
def call_si_scales : List Prefix := Table.scales.map fun a => (a.1,a.2)
abbrev method_single_name := Rust.method_single_name
abbrev method_abs := @abs ℝ _
abbrev method_contains (r : ℝ × ℝ) (x : ℝ) := r.1 ≤ x ∧ x < r.2
abbrev method_contains_key {α : Type} (f : String → Option α) (s : String) := f s ≠ none
abbrev method_iter := @id (List Prefix)
abbrev method_rev := @List.reverse Prefix
abbrev method_find (xs : List Prefix) (p : Prefix → Prop) := xs.find? (fun x => decide (p x))
abbrev call_Some := @some String
abbrev macro_format_3 (fmt a b : String) := if fmt = "{}{}" then a ++ b else ""
export Resolution (field_units method_try_strip_prefix method_to_string)
def candidate : Resolution.Table → ℝ → Units → Option String :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::compact_candidate" using PrefixSelection

def fits (x : ℝ) : Prop := 1 ≤ x ∧ x < 1000
def pick (x : ℝ) (base : String) :=
  (call_si_scales.reverse.find? (fun a => decide (fits (x / a.2)))).bind fun a => some (a.1 ++ base)

theorem normalized (t : Resolution.Table) (x : ℝ) (u : Units)
    (h : x = 0 ∨ fits |x|) : candidate t x u = none := by
  unfold candidate
  cases method_single_name u with
  | none => rfl
  | some k =>
    rcases h with z|ok
    · simp [Option.bind,z,method_abs]
    · simp [Option.bind,method_contains,method_abs,ok.1,ok.2]

theorem outside (t : Resolution.Table) (x : ℝ) (u : Units) (k : String)
    (key : method_single_name u = some k) (nz : x ≠ 0) (large : ¬fits |x|) :
    candidate t x u =
      if k = "kilogram" then pick (|x| * 1000) "gram"
      else if t.units k ≠ none then pick |x| k
      else (method_try_strip_prefix t k).bind fun p => pick (|x| * p.1) p.2 := by
  simp only [candidate,key,Option.bind_some,method_contains,method_abs,equal_structural,
    abs_eq_zero,nz,show ¬(1 ≤ |x| ∧ |x| < 1000) from large,ite_false,method_contains_key,
    field_units,method_to_string,id_eq]
  split
  · rfl
  · split
    · rfl
    · cases method_try_strip_prefix t k <;> rfl
theorem available (p : Prefix) (h : p ∈ call_si_scales) : 0 < p.2 := by
  obtain ⟨a,ha,rfl⟩ := List.mem_map.mp h
  change 0 < (a.2 : ℝ)
  exact_mod_cast Table.positive a ha

theorem selected (x : ℝ) (base name : String) (h : pick x base = some name) :
    ∃ p ∈ call_si_scales, name = p.1 ++ base ∧ 0 < p.2 ∧ fits (x / p.2) ∧
      ∀ q ∈ call_si_scales, fits (x / q.2) → q.2 ≤ p.2 := by
  unfold pick at h
  cases eq : call_si_scales.reverse.find? (fun a => decide (fits (x / a.2))) with
  | none => rw [eq] at h; contradiction
  | some p =>
    rw [eq] at h
    have mem : p ∈ call_si_scales := List.mem_reverse.mp (List.mem_of_find?_eq_some eq)
    have good := List.find?_some eq
    refine ⟨p,mem,(Option.some.inj h).symm,available p mem,of_decide_eq_true good,?_⟩
    have order : call_si_scales.Pairwise (fun a b => a.2 < b.2) := by
      apply List.pairwise_map.mpr
      simpa using Table.ordered
    have rev : call_si_scales.reverse.Pairwise (fun a b => b.2 < a.2) :=
      List.pairwise_reverse.mpr order
    intro q hq fit
    have inside := List.mem_reverse.mpr hq
    generalize call_si_scales.reverse = xs at eq rev inside
    clear h mem order hq
    induction xs with
    | nil => contradiction
    | cons a xs ih =>
      rw [List.find?_cons] at eq
      obtain ⟨first,tail⟩ := List.pairwise_cons.mp rev
      split at eq
      · cases Option.some.inj eq
        rcases List.mem_cons.mp inside with rfl|later
        · exact le_rfl
        · exact (first _ later).le
      · rcases List.mem_cons.mp inside with rfl|later
        · simp_all
        · exact ih eq tail later

end
end Pintrs.PrefixSelection
