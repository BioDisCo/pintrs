import Pintrs.PrefixText

namespace Pintrs.UnitText
open scoped Classical
open RustFragment.Fold Definitions PrefixText
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 2500000
set_option maxRecDepth 4096

export Definitions (index method_trim method_split method_split_once method_len
  method_to_string method_collect call_Some method_ends_with slice_from)
export PrefixText (call_eval_simple_expr call_Vec_new method_is_none)
export Resolution (method_strip_prefix)
abbrev method_is_empty {α : Type} [Inhabited α] (x : α) := x = default
abbrev method_starts_with (s : String) (c : Char) := s.toList.head? = some c
abbrev method_map_or {α β : Type} (x : Option α) (d : β) (f : α → β) := x.elim d f
abbrev method_next_step := names
abbrev method_unwrap_or_default (x : Option String) := x.getD ""
abbrev method_into_iter := @id (List String)
abbrev method_clone := @id String
abbrev call_String_new := ""
abbrev record_UnitDef_name_relation_symbol_aliases_is_base_dimension_offset_logbase_logfactor
    (n r : String) (sym : Option String) (aliases : List String) (base : Prop)
    (dim : Option String) (offset b f : Option ℝ) : Loading.Declaration :=
  ⟨n,sym,aliases,base,dim,r,offset,b,f⟩

def parse [Grammar] : String → Option Loading.Declaration :=
  rustFoldFromFile% "../../src/parser.rs" "parse_unit" using UnitText

abbrev base (s : String) : Prop :=
  s.toList.head? = some '[' ∧ s.toList.getLast? = some ']' ∧ s ≠ "[]"

abbrev Attrs (α : Type) := Option ℝ × Option ℝ × Option ℝ × α
abbrev Data := Attrs (List String)
abbrev AliasState := Attrs (List String × List String)
abbrev SymbolState := Attrs (List String × PrefixText.Names)
abbrev initial : Data := (none,none,none,[])
def usable (xs : List String) := xs.filterMap (validName ∘ method_trim)

private theorem accumulate {α : Type} (step : α → String → Option α)
    (state : List String → α) (xs acc : List String)
    (extend : ∀ ys x, step (state ys) x =
      some (state (ys ++ (validName (method_trim x)).toList))) :
    xs.foldlM step (state acc) = some (state (acc ++ usable xs)) := by
  induction xs generalizing acc with
  | nil => simp [List.foldlM, usable]
  | cons x xs ih =>
    rw [List.foldlM_cons, extend]
    change xs.foldlM _ _ = _
    rw [ih]
    simp only [usable,List.filterMap_cons,Function.comp_apply]
    cases validName (method_trim x) <;> simp

def key (s : String) := method_trim ((method_split s '=').head?.getD "")
def extra (s : String) := usable (method_split s '=').tail

/-- Each attribute can update just one numeric field. Unknown keys
preserve the numeric fields. Aliases accumulate in source order. -/
inductive Field [Grammar] (s : String) (o b f : Option ℝ) (xs : List String) :
    Option Data → Prop where
  | offset {v} (h : method_strip_prefix (key s) "offset:" = some v) :
    Field s o b f xs ((simple (method_trim v)).map (fun x => (some x,b,f,xs ++ extra s)))
  | logBase {v} (ho : method_strip_prefix (key s) "offset:" = none)
      (h : method_strip_prefix (key s) "logbase:" = some v) :
    Field s o b f xs ((simple (method_trim v)).map (fun x => (o,some x,f,xs ++ extra s)))
  | logFactor {v} (ho : method_strip_prefix (key s) "offset:" = none)
      (hb : method_strip_prefix (key s) "logbase:" = none)
      (h : method_strip_prefix (key s) "logfactor:" = some v) :
    Field s o b f xs ((simple (method_trim v)).map (fun x => (o,b,some x,xs ++ extra s)))
  | other (ho : method_strip_prefix (key s) "offset:" = none)
      (hb : method_strip_prefix (key s) "logbase:" = none)
      (hf : method_strip_prefix (key s) "logfactor:" = none) :
    Field s o b f xs (some (o,b,f,xs ++ extra s))

inductive Attributes [Grammar] : List String → Option Data → Prop where
  | empty : Attributes [] (some initial)
  | last {ss s o b f xs r} : Attributes ss (some (o,b,f,xs)) → Field s o b f xs r →
    Attributes (ss ++ [s]) r
  | failed {ss rest} : Attributes ss none → Attributes (ss ++ rest) none

theorem classified [Grammar] (ss : List String) : ∃ a, Attributes ss a := by
  induction ss using List.reverseRecOn with
  | nil => exact ⟨_, .empty⟩
  | append_singleton ss s ih =>
    obtain ⟨_|⟨o,b,f,xs⟩,h⟩ := ih
    · exact ⟨_,.failed h⟩
    cases ho : method_strip_prefix (key s) "offset:" with
    | some => exact ⟨_, .last h (.offset ho)⟩
    | none =>
      cases hb : method_strip_prefix (key s) "logbase:" with
      | some => exact ⟨_, .last h (.logBase ho hb)⟩
      | none =>
        cases hf : method_strip_prefix (key s) "logfactor:" with
        | some => exact ⟨_, .last h (.logFactor ho hb hf)⟩
        | none => exact ⟨_, .last h (.other ho hb hf)⟩

private theorem scan [Grammar] (step : Data → String → Option Data)
    {ss a} (parsed : Attributes ss a)
    (ok : ∀ s o b f xs r, Field s o b f xs r → step (o,b,f,xs) s = r) :
    ss.foldlM step initial = a := by
  induction parsed with
  | empty => rfl
  | last h field ih =>
    rw [List.foldlM_append,ih]
    simpa [List.foldlM] using ok _ _ _ _ _ _ field
  | failed h ih => rw [List.foldlM_append,ih]; rfl


private theorem symbols (step : SymbolState → String → Option SymbolState)
    (xs : List String) (o b f : Option ℝ) (as : List String)
    (ok : ∀ ys x, step (o,b,f,as,names ys) x =
      some (o,b,f,as,names (ys ++ (validName (method_trim x)).toList))) :
    xs.foldlM step (o,b,f,as,none,[]) = some (o,b,f,as,names (usable xs)) :=
  accumulate step (fun ys => (o,b,f,as,names ys)) xs [] ok

def declaration (n r : String) (aliases : List String) (a : Data) : Loading.Declaration :=
  let rel := method_trim r
  let all := usable aliases ++ a.2.2.2
  ⟨method_trim n, all.head?, all.tail, base rel, if base rel then some rel else none,
    rel, a.1, a.2.1, a.2.2.1⟩

theorem parts [Grammar] (s main rest n r : String) (aliases : List String)
    (sep : method_split_once s ';' = some (main,rest))
    (fields : method_split main '=' = n :: r :: aliases)
    {a} (attrs : Attributes (method_split rest ';') a) :
    parse s = a.map (declaration n r aliases) := by
  simp only [parse, show Char.ofNat 59 = ';' from rfl, sep, method_map_or,Option.elim_some,
    call_Some,show Char.ofNat 61 = '=' from rfl,fields, method_collect,id_eq]
  erw [scan _ attrs]
  · cases a with
    | none => rfl
    | some a =>
      obtain ⟨o,b,f,as⟩ := a
      have join (p q : Prop) [Decidable p] : (if p then q else False) ↔ p ∧ q := by
        by_cases h : p <;> simp [h]
      simp only [Option.bind_some, show method_is_empty (n::r::aliases) ↔ False by
          simp [method_is_empty, show (default : List String) = [] from rfl],
        ite_false,show ¬ method_len (n::r::aliases) < 2 by simp [method_len],index,
        List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD_some,
        method_starts_with,method_ends_with,unequal_structural,
        show Char.ofNat 91 = '[' from rfl,show Char.ofNat 93 = ']' from rfl,join,
        and_assoc,Option.map_some,declaration,base]
      erw [symbols _ aliases o b f as]
      · cases usable aliases <;> split <;> rfl
      · intro ys x
        by_cases h : method_trim x = "_"
        · simp [validName, h, equal_structural]
        by_cases k : method_trim x = "" <;> cases ys <;>
          simp [names,validName,h,k,equal_structural,UnitText.method_is_empty,
            show (default : String) = "" from rfl,method_is_none]
  · intro seg o b f xs result h
    erw [accumulate _ (fun ys => (o,b,f,ys,(method_split seg '=').tail) : List String → AliasState)
      _ xs]
    · cases h <;> simp_all only [key,method_next_step,names,method_unwrap_or_default,
        Option.bind_some,Option.elim_some,Option.elim_none,call_eval_simple_expr,extra]
      all_goals
        have bindMap (v : Option ℝ) (g : ℝ → Data) :
            v.bind (fun x => some (g x)) = v.map g := by cases v <;> rfl
        apply bindMap
    · intro ys x
      by_cases h : method_trim x = "_" <;> by_cases k : method_trim x = "" <;>
        simp [validName, h, k, UnitText.method_is_empty,show (default : String) = "" from rfl]


/-- The selected numeric field cannot be evaluated. Only fields that
are reached by the source's prefix dispatch are considered. -/
def Invalid [Grammar] (s : String) : Prop :=
  ∃ v, simple (method_trim v) = none ∧
    (method_strip_prefix (key s) "offset:" = some v ∨
     method_strip_prefix (key s) "offset:" = none ∧
       (method_strip_prefix (key s) "logbase:" = some v ∨
        method_strip_prefix (key s) "logbase:" = none ∧
        method_strip_prefix (key s) "logfactor:" = some v))

theorem reject_anywhere [Grammar] (before after : List String) (s : String)
    (bad : Invalid s) : Attributes (before ++ s :: after) none := by
  obtain ⟨_|⟨o,b,f,xs⟩,done⟩ := classified before
  · exact .failed done
  rw [show before ++ s :: after = (before ++ [s]) ++ after by simp]
  apply Attributes.failed
  apply Attributes.last done
  obtain ⟨v,fail,ho | ⟨ho,hb | ⟨hb,hf⟩⟩⟩ := bad
  · simpa only [fail, Option.map_none] using Field.offset (o:=o) (b:=b) (f:=f) (xs:=xs) ho
  · simpa only [fail, Option.map_none] using Field.logBase (o:=o) (b:=b) (f:=f) (xs:=xs) ho hb
  · simpa only [fail, Option.map_none] using Field.logFactor (o:=o) (b:=b) (f:=f) (xs:=xs) ho hb hf


theorem unqualified [Grammar] (s n r : String) (aliases : List String)
    (plain : method_split_once s ';' = none)
    (fields : method_split s '=' = n :: r :: aliases) :
    parse s = some (declaration n r aliases initial) := by
  have join (p q : Prop) [Decidable p] : (if p then q else False) ↔ p ∧ q := by
    by_cases h : p <;> simp [h]
  simp only [parse,show Char.ofNat 59 = ';' from rfl,plain,method_map_or,Option.elim_none,
    show Char.ofNat 61 = '=' from rfl,fields, method_collect,id_eq,
    show method_is_empty (n::r::aliases) ↔ False by
      simp [method_is_empty, show (default : List String) = [] from rfl],
    ite_false,show ¬ method_len (n::r::aliases) < 2 by simp [method_len],index,
    List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD_some,
    method_starts_with,method_ends_with,unequal_structural,
    show Char.ofNat 91 = '[' from rfl,show Char.ofNat 93 = ']' from rfl,join,
    and_assoc,declaration,base]
  erw [symbols _ aliases none none none []]
  · cases usable aliases <;> split <;> rfl
  · intro ys x
    by_cases h : method_trim x = "_"
    · simp [validName, h, equal_structural]
    by_cases k : method_trim x = "" <;> cases ys <;>
      simp [names,validName,h,k,equal_structural,UnitText.method_is_empty,
        show (default : String) = "" from rfl,method_is_none]

theorem plain [Grammar] (s n r : String) (noAttrs : method_split_once s ';' = none)
    (fields : method_split s '=' = [n,r]) :
    let rel := method_trim r
    parse s = some ⟨method_trim n, none, [], base rel,
      if base rel then some rel else none, rel, none, none, none⟩ :=
  unqualified s n r [] noAttrs fields

end
end Pintrs.UnitText
