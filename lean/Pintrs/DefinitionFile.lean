import Pintrs.UnitText
import Pintrs.Calls

namespace Pintrs.DefinitionFile
open scoped Classical
open Definitions RustFragment.Fold
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 2500000
set_option maxRecDepth 8192

inductive Entry where
  | unit (d : Loading.Declaration)
  | pref (p : Registration.PrefixRecord)
  | invalid (line : String)
  | dimension (d : String × Option String)
  | aliases (a : String × List String)
  | defaults
  | comment
  | file (name : String)

abbrev call_Definition_Unit := Entry.unit
abbrev call_Definition_Prefix := Entry.pref
abbrev call_Definition_Invalid := Entry.invalid
abbrev call_Definition_Dimension := Entry.dimension
abbrev call_Definition_Alias := Entry.aliases
abbrev call_Definition_Defaults (_ : Unit) := Entry.defaults
abbrev variant_Definition_Comment := Entry.comment
abbrev call_Definition_Import := Entry.file
abbrev call_Vec_new : List Entry := []
export Definitions (method_trim method_is_empty method_to_string)
export Resolution (method_strip_prefix)
def method_starts_with {α : Type} [ToString α] (s : String) (p : α) : Prop :=
  s.startsWith (toString p) = true
abbrev call_is_prefix_line := isPrefix
abbrev call_strip_comment := uncomment
abbrev call_parse_alias := aliasLine
abbrev call_parse_dimension := dimensionLine
abbrev call_parse_prefix [Grammar] := PrefixText.parse
abbrev call_parse_unit [Grammar] := UnitText.parse

/-- Only carriage returns immediately preceding a newline are part of
the line ending. A final newline does not create one more empty line. -/
def method_lines (text : String) : List String :=
  let pieces := text.splitOn "\n"
  let body := pieces.dropLast.map fun l =>
    if l.endsWith "\r" then (l.dropEnd 1).toString else l
  let last := pieces.getLast?.getD ""
  if last = "" then body else body ++ [last]

def parse [Grammar] : String → List Entry :=
  rustFoldFromFile% "../../src/parser.rs" "parse_definitions" using DefinitionFile


abbrev Mode := Prop × Prop
abbrev Acc := List Entry × Mode
abbrev normal : Mode := (False,False)
def cleaned (raw : String) := method_trim (uncomment (method_trim raw))
structure Content (raw line : String) : Prop where
  nonblank : method_trim raw ≠ ""
  source : cleaned raw = line
  meaningful : line ≠ ""

inductive DataLine [Grammar] (l : String) : List Entry → Prop where
  | pref (hp : isPrefix l) :
    DataLine l [((PrefixText.parse l).map Entry.pref).getD (.invalid l)]
  | dim (hp : ¬isPrefix l) (hd : method_starts_with l '[') :
    DataLine l ((dimensionLine l).map Entry.dimension).toList
  | unit (hp : ¬isPrefix l) (hd : ¬method_starts_with l '[') :
    DataLine l [((UnitText.parse l).map Entry.unit).getD (.invalid l)]

structure Regular (l : String) : Prop where
  atSign : method_starts_with l '@'
  keep : l ≠ "@end"
  defaults : ¬method_starts_with l "@defaults"
  system : ¬method_starts_with l "@system"
  group : ¬method_starts_with l "@group"

inductive Directive (l : String) (m : Mode) : Mode → List Entry → Prop where
  | close (e : l = "@end") :
    Directive l m normal (if m.1 then [.defaults] else [])
  | defaults (h : method_starts_with l '@') (e : l ≠ "@end")
      (d : method_starts_with l "@defaults") : Directive l m (True,m.2) []
  | system (h : method_starts_with l '@') (e : l ≠ "@end")
      (d : ¬method_starts_with l "@defaults") (s : method_starts_with l "@system") :
    Directive l m (m.1,True) []
  | group (h : method_starts_with l '@') (e : l ≠ "@end")
      (d : ¬method_starts_with l "@defaults") (s : ¬method_starts_with l "@system")
      (g : method_starts_with l "@group") : Directive l m m []
  | file {rest} (h : Regular l) (imp : method_strip_prefix l "@import " = some rest) :
    Directive l m m [.file (method_trim rest)]
  | aliases {rest} (h : Regular l) (imp : method_strip_prefix l "@import " = none)
      (a : method_strip_prefix l "@alias " = some rest) :
    Directive l m m ((aliasLine rest).map Entry.aliases).toList
  | unknown (h : Regular l) (imp : method_strip_prefix l "@import " = none)
      (a : method_strip_prefix l "@alias " = none) : Directive l m m []

inductive Line [Grammar] (raw : String) (m : Mode) : Mode → List Entry → Prop where
  | empty (h : method_trim raw = "") : Line raw m m []
  | comment (h : method_trim raw ≠ "") (c : cleaned raw = "") : Line raw m m [.comment]
  | directive {l t out} (h : Content raw l) (d : Directive l m t out) : Line raw m t out
  | skipped {l} (h : Content raw l) (data : ¬method_starts_with l '@')
      (skip : m.1 ∨ m.2) : Line raw m m []
  | data {l out} (h : Content raw l) (d : ¬method_starts_with l '@')
      (active : m = normal) (row : DataLine l out) : Line raw m m out

inductive Reads [Grammar] : Mode → List String → List Entry → Prop where
  | nil {m} : Reads m [] []
  | cons {r rs m t a as} : Line r m t a → Reads t rs as → Reads m (r::rs) (a ++ as)

private theorem ordered [Grammar] (step : Acc → String → Acc)
    {ls out m} (rows : Reads m ls out) (acc : List Entry)
    (each : ∀ r b t xs ys, Line r b t ys → step (xs,b) r = (xs ++ ys,t)) :
    (ls.foldl step (acc,m)).1 = acc ++ out := by
  induction rows generalizing acc with
  | nil => simp
  | cons h _ ih => rw [List.foldl_cons,each _ _ _ _ _ h,ih,List.append_assoc]

theorem correct [Grammar] {text : String} {out : List Entry}
    (rows : Reads normal (method_lines text) out) : parse text = out := by
  unfold parse
  apply ordered _ rows []
  intro raw m t xs ys row
  simp only [method_is_empty,call_strip_comment,show Char.ofNat 64 = '@' from rfl,
    show Char.ofNat 91 = '[' from rfl,call_is_prefix_line,call_parse_prefix,call_parse_unit,
    call_parse_alias,call_parse_dimension,method_to_string,id_eq,equal_structural]
  cases row with
  | empty h => simp [h]
  | comment h c => unfold cleaned at c; simp [h,c]
  | skipped h data skip =>
    rcases h with ⟨ne,eq,nonempty⟩
    unfold cleaned at eq
    obtain ⟨b₁,b₂⟩ := m
    change b₁ ∨ b₂ at skip
    rcases skip with a | b
    · simp [ne,eq,nonempty,data,a]
    · by_cases a : b₁ <;> simp [ne,eq,nonempty,data,a,b]
  | @data l out h d active row =>
    rcases h with ⟨ne,eq,nonempty⟩
    unfold cleaned at eq
    subst m
    simp only [ne,ite_false,eq,nonempty,d,normal]
    cases row with
    | pref hp => cases PrefixText.parse l <;> simp [hp]
    | dim hp hd => cases dimensionLine l <;> simp [hp,hd]
    | unit hp hd => cases UnitText.parse l <;> simp [hp,hd]
  | @directive l t out h dir =>
    rcases h with ⟨ne,eq,nonempty⟩
    unfold cleaned at eq
    simp only [ne,ite_false,eq,nonempty]
    cases dir with
    | close e =>
      clear eq
      subst l
      have atSign : method_starts_with "@end" '@' := by
        simp [method_starts_with]
      rcases m with ⟨b,s⟩
      by_cases hb : b <;> simp only [atSign,ite_true, hb,ite_false,normal, List.append_nil,call_Definition_Defaults]
    | defaults h e d => simp [h,e,d]
    | system h e d s => simp [h,e,d,s]
    | group h e d s g => simp [h,e,d,s,g]
    | file h imp => simp [h.atSign,h.keep,h.defaults,h.system,h.group,imp]
    | @aliases rest h imp a =>
      cases ha : aliasLine rest <;>
        simp [h.atSign,h.keep,h.defaults,h.system,h.group,imp,a,ha]
    | unknown h imp a => simp [h.atSign,h.keep,h.defaults,h.system,h.group,imp,a]


private theorem classified [Grammar] (raw : String) (m : Mode) : ∃ t ys, Line raw m t ys := by
  by_cases blank : method_trim raw = ""
  · exact ⟨_,_,.empty blank⟩
  let l := cleaned raw
  by_cases comment : l = ""
  · exact ⟨_,_,.comment blank comment⟩
  have h : Content raw l := ⟨blank,rfl,comment⟩
  by_cases a : method_starts_with l '@'
  · by_cases e : l = "@end"
    · exact ⟨_,_,.directive h (.close e)⟩
    by_cases d : method_starts_with l "@defaults"
    · exact ⟨_,_,.directive h (.defaults a e d)⟩
    by_cases s : method_starts_with l "@system"
    · exact ⟨_,_,.directive h (.system a e d s)⟩
    by_cases g : method_starts_with l "@group"
    · exact ⟨_,_,.directive h (.group a e d s g)⟩
    have regular : Regular l := ⟨a,e,d,s,g⟩
    cases i : method_strip_prefix l "@import " with
    | some => exact ⟨_,_,.directive h (.file regular i)⟩
    | none =>
      cases b : method_strip_prefix l "@alias " with
      | some => exact ⟨_,_,.directive h (.aliases regular i b)⟩
      | none => exact ⟨_,_,.directive h (.unknown regular i b)⟩
  by_cases skip : m.1 ∨ m.2
  · exact ⟨_,_,.skipped h a skip⟩
  have active : m = normal := Prod.ext (eq_false (fun x => skip (.inl x)))
    (eq_false (fun x => skip (.inr x)))
  by_cases p : isPrefix l
  · exact ⟨_,_,.data h a active (.pref p)⟩
  by_cases dim : method_starts_with l '['
  · exact ⟨_,_,.data h a active (.dim p dim)⟩
  exact ⟨_,_,.data h a active (.unit p dim)⟩

theorem specification [Grammar] (text : String) (out : List Entry) :
    parse text = out ↔ Reads normal (method_lines text) out := by
  have total (ls : List String) (m : Mode) : ∃ ys, Reads m ls ys := by
    induction ls generalizing m with
    | nil => exact ⟨_,.nil⟩
    | cons l ls ih =>
      obtain ⟨t,a,h⟩ := classified l m
      obtain ⟨b,rest⟩ := ih t
      exact ⟨_,.cons h rest⟩
  obtain ⟨ys,h⟩ := total (method_lines text) normal
  exact ⟨fun eq => ((correct h).symm.trans eq) ▸ h, correct⟩

theorem one [Grammar] {text raw : String} {out : List Entry} {t : Mode}
    (line : method_lines text = [raw]) (r : Line raw normal t out) : parse text = out := by
  apply correct
  rw [line]
  simpa only [List.append_nil] using Reads.cons r Reads.nil

end
end Pintrs.DefinitionFile
