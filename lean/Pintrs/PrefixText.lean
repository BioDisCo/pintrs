import Pintrs.Lexing
import Pintrs.Loading

namespace Pintrs.PrefixText
open scoped Classical
open RustFragment.Fold Definitions
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000

export Definitions (index method_trim method_split method_split_once method_len method_is_empty
  method_to_string method_collect call_Some)
abbrev method_trim_end_matches (s : String) (c : Char) :=
  (s.dropEndWhile (· == c)).toString
def method_splitn (s : String) (n : Nat) (c : Char) : List String :=
  match n with
  | 0 => []
  | 1 => [s]
  | k+2 => match method_split_once s c with
    | none => [s]
    | some (a,b) => a :: method_splitn b (k+1) c
abbrev call_Vec_new : List String := []
abbrev method_is_none (s : Option String) := s = none
abbrev record_PrefixDef_name_factor_symbol_aliases (n : String) (f : ℝ)
    (sym : Option String) (as : List String) : Registration.PrefixRecord := ⟨n,sym,as,f⟩

variable [Grammar]
abbrev call_eval_simple_expr := Definitions.simple
def parse : String → Option Registration.PrefixRecord :=
  rustFoldFromFile% "../../src/parser.rs" "parse_prefix" using PrefixText



def validName (s : String) : Option String :=
  if s = "_" ∨ s = "" then none else some s

abbrev Names := Option String × List String
def names (xs : List String) : Names := (xs.head?,xs.tail)

omit [Grammar] in
theorem collect (step : Names → String → Option Names)
    (clean : String → String) (xs acc : List String)
    (h : ∀ ys x, step (names ys) x =
      some (names (ys ++ (validName (clean x)).toList))) :
    xs.foldlM step (names acc) =
      some (names (acc ++ xs.filterMap (validName ∘ clean))) := by
  induction xs generalizing acc with
  | nil => simp [List.foldlM]
  | cons x xs ih =>
    rw [List.foldlM_cons,h]
    change xs.foldlM _ _ = _
    rw [ih,List.filterMap_cons]
    simp only [Function.comp_apply]
    cases validName (clean x) <;> simp

def clean (s : String) := method_trim_end_matches (method_trim s) '-'
def spellings (fields : List String) := fields.filterMap (validName ∘ clean)
def record (n : String) (f : ℝ) (xs : List String) : Registration.PrefixRecord :=
  ⟨clean n,xs.head?,xs.tail,f⟩

theorem prefixLine (line n rest raw tail : String)
    (split : method_split_once line '=' = some (n,rest))
    (parts : method_split_once rest '=' = some (raw,tail)) :
    parse line = (simple (method_trim raw)).map
      (fun f => record n f (spellings (method_split tail '='))) := by
  have two : method_splitn rest 2 '=' = [raw,tail] := by simp [method_splitn,parts]
  simp only [parse, show Char.ofNat 61 = '=' from rfl, split, Option.bind_some, method_collect,
    id_eq, two, call_eval_simple_expr, index, List.getElem?_cons_zero,List.getElem?_cons_succ,
    Option.getD_some,method_len,List.length_cons, List.length_nil, show 1 < 0+1+1 by decide,ite_true]
  cases simple (method_trim raw) with
  | none => rfl
  | some f =>
    simp only [Option.bind_some]
    erw [collect _ clean _ []]
    · rfl
    · intro ys x
      change (if equal (clean x) "_" then some (names ys) else
        if method_is_empty (clean x) then some (names ys) else
        if method_is_none (names ys).1 then some (some (clean x),(names ys).2)
        else some ((names ys).1, (names ys).2 ++ [clean x])) = _
      by_cases h : clean x = "_"
      · simp [validName, h, equal_structural]
      by_cases k : clean x = "" <;> cases ys <;>
        simp [names,validName,h,k,equal_structural,method_is_empty,method_is_none]


theorem bare (line n raw : String)
    (split : method_split_once line '=' = some (n,raw))
    (parts : method_split_once raw '=' = none) :
    parse line = (simple (method_trim raw)).map (fun f => record n f []) := by
  have one : method_splitn raw 2 '=' = [raw] := by simp [method_splitn,parts]
  simp only [parse, show Char.ofNat 61 = '=' from rfl, split, Option.bind_some, method_collect,
    id_eq, one, call_eval_simple_expr, index, List.getElem?_cons_zero, Option.getD_some]
  cases simple (method_trim raw) <;> rfl

omit [Grammar] in
private theorem inserted {α : Type} (xs : Entries α) (k : String) (v : α) :
    (k,v) ∈ insert xs k v := by
  induction xs with
  | nil => simp [RustFragment.Fold.insert]
  | cons a xs ih =>
    obtain ⟨j,w⟩ := a
    by_cases h : j = k <;> simp [RustFragment.Fold.insert,h,ih]

omit [Grammar] in
theorem installed (s : Registration.State) (e : Registration.PrefixRecord)
    (p : String) (ne : p ≠ "") (spells : p = e.name ∨ e.symbol = some p ∨ p ∈ e.aliases) :
    let t := (Registration.addPrefix s e).2
    lookup t.prefixMap p = some e.name ∧
    (p,e.data) ∈ (PrefixOrder.rebuild t).2.order := by
  refine ⟨Registration.prefix_installed s e p spells, (PrefixOrder.member _ _ _).mpr ?_⟩
  refine ⟨(e.name,e.data,e.symbol,e.aliases),?_, ne,rfl,spells⟩
  obtain ⟨k,sym,as,f⟩ := e
  cases sym <;> apply inserted


inductive Value [Lexing.Decimal] (s : String) (x : ℝ) (d : Nat) : Prop where
  | literal (nonempty : method_trim s ≠ "") (parsed : Lexing.Decimal.parse (method_trim s) = .ok x)
  | expression (nonempty : method_trim s ≠ "")
      (complex : ∀ y, Lexing.Decimal.parse (method_trim s) ≠ .ok y)
      {ts : Precedence.Tokens} {n : Nat} (pieces : Lexing.Lexes (Lexing.expanded s).toList 0 ts)
      (tree : Precedence.Derives ts .sum n 0 x ts.length) (enough : d ≥ n)

omit [Grammar] in
theorem Value.result [Lexing.Decimal] {s : String} {x : ℝ} {d : Nat} (h : Value s x d) :
    @simple (Lexing.grammar d) s = some x := by
  cases h with
  | literal nonempty parsed => exact Lexing.decimal s x nonempty parsed d
  | expression ne complex pieces tree enough =>
    exact Lexing.evaluate _ _ _ _ ne complex pieces tree d enough

omit [Grammar] in
theorem registered [Lexing.Decimal] (line n rest raw tail p : String)
    (s : Registration.State) (f : ℝ) (depth : Nat)
    (split : method_split_once line '=' = some (n,rest))
    (parts : method_split_once rest '=' = some (raw,tail))
    (value : Value (method_trim raw) f depth) (ne : p ≠ "")
    (spells : p = clean n ∨ p ∈ spellings (method_split tail '=')) :
    ∃ e, @parse (Lexing.grammar depth) line = some e ∧
      let t := (Registration.addPrefix s e).2
      lookup t.prefixMap p = some (clean n) ∧ (p,f) ∈ (PrefixOrder.rebuild t).2.order := by
  rw [@prefixLine (Lexing.grammar depth) _ _ _ _ _ split parts,value.result]
  refine ⟨record n f (spellings (method_split tail '=')), rfl, installed s _ p ne ?_⟩
  unfold record
  cases hs : spellings (method_split tail '=') <;> simp [hs] at spells ⊢ <;> grind

end
end Pintrs.PrefixText
