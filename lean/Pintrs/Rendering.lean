import Pintrs.Catalog

namespace Pintrs.Rendering
open Bindings RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 340000

class Numbers where
  decimal : ℝ → String

namespace Power
abbrev call_display_power := Units.displayPower
abbrev macro_format_3 [Numbers] (fmt x : String) (p : ℝ) :=
  if fmt = "{} ** {}" then x ++ " ** " ++ Numbers.decimal p else ""
end Power

variable [Numbers]
def call_format_unit_power : String → ℝ → String :=
  rustFoldFromFile% "../../src/units_container.rs" "format_unit_power" using Power

theorem label (name : String) (e : ℝ) :
    call_format_unit_power name e =
      if |e| = 1 then name else name ++ " ** " ++ Numbers.decimal |e| := by
  simp [call_format_unit_power, Units.displayPower, Units.method_abs, Power.call_display_power,
    Power.macro_format_3, equal_structural]
  by_cases he : |e| = 1 <;> simp [he]

abbrev method_is_empty {α : Type} (xs : List α) := xs = []
abbrev method_join (xs : List String) (sep : String) := String.intercalate sep xs
abbrev macro_format_2 (fmt x : String) := if fmt = "1 / {}" then "1 / " ++ x else ""
abbrev macro_format_3 (fmt x y : String) := if fmt = "{} / {}" then x ++ " / " ++ y else ""

def call_format_product : List String → List String → String :=
  rustFoldFromFile% "../../src/units_container.rs" "format_product" using Rendering

omit [Numbers] in
private theorem divisions (x : String) (xs : List String) :
    " / " ++ String.intercalate " / " (x :: xs) =
      String.join ((x :: xs).map (" / " ++ ·)) := by
  induction xs generalizing x with
  | nil => simp
  | cons y ys ih =>
    rw [String.intercalate_cons_cons, List.map_cons, String.join_cons]
    simp only [String.append_assoc, ih]

omit [Numbers] in
theorem product (pos neg : List String) :
    call_format_product pos neg =
      (if pos = [] ∧ neg ≠ [] then "1" else String.intercalate " * " pos) ++
      String.join (neg.map (" / " ++ ·)) := by
  cases neg with
  | nil => simp [call_format_product, method_is_empty, method_join]
  | cons y ys =>
    rw [← divisions]
    cases pos <;>
      simp [call_format_product, method_is_empty, method_join, macro_format_2, macro_format_3,
        String.append_assoc]
    rw [← String.append_assoc]
    rfl

abbrev Scalar := ℝ
abbrev field_inner := Units.entries
abbrev field_0 := @Prod.fst String ℝ
abbrev method_cmp := Identity.method_cmp
abbrev method_sort_by := @List.mergeSort (String × ℝ)
abbrev method_to_string := @id String
abbrev method_write_str (_ : Unit) := @id String
export Catalog.Index (method_iter method_collect method_filter method_map)
def method_format_with : Units → (String → String) → String :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::format_with" using Rendering
def display : Units → Unit → String :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::fmt::Display::fmt" using Rendering
abbrev method_get_display_name := Catalog.Symbols.render
def method_format_units_with : Catalog.Table → Units → Prop → String :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::format_units_with" using Rendering
def long : Catalog.Table → Units → String :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::format_units" using Rendering
def short : Catalog.Table → Units → String :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::format_units_compact" using Rendering

def factors (u : Units) (p : ℝ → Prop) : Entries ℝ :=
  (u.entries.filter (fun x => decide (p x.2))).mergeSort (fun a b => decide (a.1 ≤ b.1))

omit [Numbers] in
theorem signed_factors (u : Units) (p : ℝ → Prop) (k : String) (e : ℝ) :
    (k,e) ∈ factors u p ↔ (k,e) ∈ u.entries ∧ p e := by
  unfold factors
  rw [(List.mergeSort_perm _ _).mem_iff]
  simp

def spelling (name : String → String) (x : String × ℝ) : String :=
  if |x.2| = 1 then name x.1 else name x.1 ++ " ** " ++ Numbers.decimal |x.2|

def notationFor (u : Units) (name : String → String) : String :=
  let pos := (factors u (· > 0)).map (spelling name)
  let neg := (factors u (· < 0)).map (spelling name)
  if u.entries = [] then "dimensionless" else
    (if pos = [] ∧ neg ≠ [] then "1" else String.intercalate " * " pos) ++
    String.join (neg.map (" / " ++ ·))

theorem render (u : Units) (name : String → String) :
    method_format_with u name = notationFor u name := by
  simp only [method_format_with, field_inner, method_is_empty, method_to_string,
    Catalog.Index.method_iter, Catalog.Index.method_filter, method_sort_by, method_cmp,
    Identity.method_cmp, field_0, Catalog.Index.method_map, Catalog.Index.method_collect,
    id_eq, product, label, notationFor, factors]
  rfl

theorem formats (u : Units) (t : Catalog.Table) :
    display u () = notationFor u id ∧ long t u = notationFor u id ∧
    short t u = notationFor u (fun k => (t.symbol k).getD k) := by
  refine ⟨render u id, ?_, ?_⟩
  · have eq : (fun k => Catalog.Symbols.render t k False) = id := by
      funext k
      simp [Catalog.Symbols.render, Catalog.Symbols.method_to_string]
    exact (render u (fun k => Catalog.Symbols.render t k False)).trans
      (congrArg (notationFor u) eq)
  · have eq : (fun k => Catalog.Symbols.render t k True) =
        (fun k => (t.symbol k).getD k) := by
      funext k
      simp [Catalog.Symbols.render, Catalog.Symbols.method_to_string,
        Catalog.Symbols.method_get, Catalog.Symbols.field_units, Catalog.Symbols.field_symbol,
        Catalog.Symbols.method_clone]
      cases t.symbol k <;> rfl
    exact (render u (fun k => Catalog.Symbols.render t k True)).trans
      (congrArg (notationFor u) eq)
end
end Pintrs.Rendering
