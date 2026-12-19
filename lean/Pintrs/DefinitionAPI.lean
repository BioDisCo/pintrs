import Pintrs.DefinitionFile

namespace Pintrs.DefinitionAPI
open scoped Classical
open DefinitionFile Definitions
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000

structure View where
  known : String → Prop
  addAlias : String → Result Unit
  native : String → Result Unit

abbrev method_strip := method_trim
def method_startswith (s p : String) : Prop := s.startsWith p = true
def method_partition (s sep : String) : String × String × String :=
  let parts := s.splitOn sep
  (parts.head?.getD "",if parts.tail = [] then "" else sep, String.intercalate sep parts.tail)
abbrev contains (k : String) (self : View) := self.known k
abbrev orElse (p : Prop) (q : Unit → Prop) := p ∨ q ()
local instance : CoeSort String Prop := ⟨fun s => s ≠ ""⟩
abbrev call__original_define := View.native
abbrev call__ureg_define_alias := View.addAlias
abbrev call_DefinitionSyntaxError (_ : Unit) := Error.definition
abbrev reprText (_ : String) := ()
abbrev appendText {α β : Type} (_ : α) (_ : β) := ()

def define : View → String → Result Unit :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "_ureg_define" using DefinitionAPI

theorem dispatch :
    (pythonDispatch% "../../python/pintrs/__init__.py" "_original_define") =
      ["UnitRegistry","define","_ureg_define"] := rfl


def key (s : String) := method_trim (method_partition (method_trim s) "=").1

structure Candidate (text : String) : Prop where
  nonempty : method_trim text ≠ ""
  notEq : ¬method_startswith (method_trim text) "="
  notAlias : ¬method_startswith (method_trim text) "@alias"
  assigned : (method_partition (method_trim text) "=").2.1 ≠ ""
  name : key text ≠ ""

theorem wrapper (v : View) (text : String) (h : Candidate text) :
    define v text = if v.known (key text) then .ok () else v.native text := by
  obtain ⟨nonempty,notEq,notAlias,assigned,name⟩ := h
  unfold key at *
  simp only [define,method_strip,orElse,not_not,nonempty,notEq,or_self,
    notAlias,assigned,name,ite_false,call__original_define,contains]
  cases v.native text with
  | error => rfl
  | ok x => cases x; rfl

theorem alias_route (v : View) (text : String)
    (ne : method_trim text ≠ "") (eq : ¬method_startswith (method_trim text) "=")
    (h : method_startswith (method_trim text) "@alias") :
    define v text = v.addAlias (method_trim text) := by
  simp only [define,method_strip,orElse,not_not,ne,eq,or_self,
    h,ite_true,ite_false,call__ureg_define_alias]
  cases v.addAlias (method_trim text) with
  | error => rfl
  | ok x => cases x; rfl

/-! The two caches are projected away here. Their invalidation is
verified separately in ExpressionCache. -/
namespace Registry
open Registration RustFragment.Fold
abbrev method_try_add_unit [Loading.Relations] := Loading.addUnit
abbrev method_add_prefix := Registration.addPrefix
abbrev method_rebuild_sorted_prefixes := PrefixOrder.rebuild
abbrev field_unit_expr_cache (_ : State) : List Unit := []
abbrev field_unit_info_cache (_ : State) : List Unit := []
abbrev set_unit_expr_cache (s : State) (_ : List Unit) := s
abbrev set_unit_info_cache (s : State) (_ : List Unit) := s

def unit [Loading.Relations] : State → Loading.Declaration → Result Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::define_unit" using Registry
def pref : State → PrefixRecord → Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::define_prefix" using Registry

theorem unit_eq [Loading.Relations] (s : State) (d : Loading.Declaration) :
    unit s d = Loading.addUnit s d := by
  simp only [unit,method_try_add_unit]
  cases Loading.addUnit s d with
  | mk r t => cases r with
    | error => rfl
    | ok x => cases x; rfl

theorem pref_eq (s : State) (p : PrefixRecord) :
    pref s p = PrefixOrder.rebuild (addPrefix s p).2 := rfl
end Registry


namespace Registry
open Registration RustFragment.Fold
@[match_pattern] abbrev variant_crate_definition_Definition_Unit := DefinitionFile.Entry.unit
@[match_pattern] abbrev variant_crate_definition_Definition_Prefix := DefinitionFile.Entry.pref
@[match_pattern] abbrev variant_crate_definition_Definition_Invalid := DefinitionFile.Entry.invalid
abbrev macro_format_1 (_ : String) := ()
abbrev call_DefinitionSyntaxError_new_err (_ : Unit) := Error.definition
abbrev field_inner := @id State
abbrev method_lock := @id State
abbrev method_unwrap := @id State
abbrev transition_define_unit [Loading.Relations] := unit
abbrev update_define_prefix (s : State) (p : PrefixRecord) := (pref s p).2
abbrev call_crate_parser_parse_definitions [Grammar] := DefinitionFile.parse
export Bindings (method_to_py)

variable [Grammar] [Loading.Relations]
def strict : State → String → Result Unit :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::define" using Registry
def bulk : State → String → Result Unit :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::load_definitions" using Registry




abbrev Row := DefinitionFile.Entry

inductive Step [Loading.Relations] (s : State) : Row → Result State → Prop where
  | added {d t} : Loading.addUnit s d = (.ok (),t) → Step s (.unit d) (.ok t)
  | rejected {d t e} : Loading.addUnit s d = (.error e,t) → Step s (.unit d) (.error e)
  | prefixDef (p) : Step s (.pref p) (.ok (PrefixOrder.rebuild (addPrefix s p).2).2)
  | syntaxError (line) : Step s (.invalid line) (.error .definition)
  | skipped (r) (irrelevant : ∀ d, r ≠ .unit d) (np : ∀ p, r ≠ .pref p)
      (valid : ∀ l, r ≠ .invalid l) : Step s r (.ok s)

inductive Run [Loading.Relations] : State → List Row → Result Unit → Prop where
  | nil {s} : Run s [] (.ok ())
  | next {s t r tail result} : Step s r (.ok t) → Run t tail result → Run s (r::tail) result
  | stop {s e r tail} : Step s r (.error e) → Run s (r::tail) (.error e)

omit [Grammar] in
theorem total (s : State) (xs : List Row) : ∃ v, Run s xs v := by
  induction xs generalizing s with
  | nil => exact ⟨_,.nil⟩
  | cons r rs ih =>
    cases r with
    | invalid l => exact ⟨_, .stop (.syntaxError l)⟩
    | unit d =>
      cases h : Loading.addUnit s d with
      | mk status t =>
        cases status with
        | error e => exact ⟨_,.stop (.rejected h)⟩
        | ok u =>
          cases u
          obtain ⟨v,tail⟩ := ih t
          exact ⟨_,.next (.added h) tail⟩
    | pref p =>
      obtain ⟨v,tail⟩ := ih (PrefixOrder.rebuild (addPrefix s p).2).2
      exact ⟨_,.next (.prefixDef p) tail⟩
    | _ =>
      obtain ⟨v,tail⟩ := ih s
      exact ⟨_,.next (.skipped _ (by simp) (by simp) (by simp)) tail⟩

omit [Grammar] in
private theorem execute (step : State → Row → Result State) {s xs v}
    (run : Run s xs v) (one : ∀ t r u, Step t r u → step t r = u) :
    Except.bind (xs.foldlM step s) (fun _ => .ok ()) = v := by
  induction run with
  | nil => rfl
  | next h _ ih => rw [List.foldlM_cons,one _ _ _ h]; exact ih
  | stop h => rw [List.foldlM_cons,one _ _ _ h]; rfl

theorem strict_result {text : String} {xs : List Row} {s : State} {v : Result Unit}
    (rows : Reads normal (method_lines text) xs) (run : Run s xs v) :
    strict s text = v := by
  simp only [strict,call_crate_parser_parse_definitions,correct rows,field_inner,
    method_lock,method_unwrap,id_eq]
  apply execute _ run
  intro t r u h
  cases h with
  | added eq | rejected eq =>
    simp only [transition_define_unit,unit_eq,eq,method_to_py,Exceptions.outcome_preserved,Except.bind]
  | prefixDef => rfl
  | syntaxError => rfl
  | skipped r notUnit notPref valid =>
    cases r <;> first | rfl | simp_all

theorem strict_iff (s : State) (text : String) (v : Result Unit) :
    strict s text = v ↔ ∃ xs, Reads normal (method_lines text) xs ∧ Run s xs v := by
  constructor
  · intro h
    obtain ⟨u,run⟩ := total s (DefinitionFile.parse text)
    have rows := (specification text _).mp rfl
    exact ⟨_,rows, ((strict_result rows run).symm.trans h) ▸ run⟩
  · rintro ⟨xs,rows,run⟩
    exact strict_result rows run

omit [Grammar] [Loading.Relations] in
private theorem infallible (step : State → Row → Result State) (xs : List Row) (s : State)
    (one : ∀ t r, ∃ u, step t r = .ok u) :
    Except.bind (xs.foldlM step s) (fun _ => .ok ()) = (.ok () : Result Unit) := by
  induction xs generalizing s with
  | nil => rfl
  | cons r xs ih =>
    obtain ⟨u,h⟩ := one s r
    rw [List.foldlM_cons,h]
    exact ih u

theorem bulk_returns (s : State) (text : String) : bulk s text = .ok () := by
  unfold bulk
  apply infallible
  intro t r
  cases r <;> exact ⟨_,rfl⟩
end Registry


def registry [Grammar] [Loading.Relations] (s : Registration.State)
    (known : String → Prop) (addAlias : String → Result Unit) : View :=
  ⟨known,addAlias,Registry.strict s⟩

variable [Grammar] [Loading.Relations]
theorem public_iff (s : Registration.State) (known : String → Prop)
    (aliases : String → Result Unit) (text : String) (h : Candidate text)
    (fresh : ¬known (key text)) (v : Result Unit) :
    define (registry s known aliases) text = v ↔
      ∃ xs, Reads normal (method_lines text) xs ∧ Registry.Run s xs v := by
  rw [wrapper _ _ h]
  simp only [registry,fresh,ite_false,Registry.strict_iff]

/-- Every earlier row must have completed for this line's error to be observed. -/
inductive Accepted [Loading.Relations] : Registration.State → List Registry.Row →
    Registration.State → Prop where
  | nil {s} : Accepted s [] s
  | cons {r rs s t u} : Registry.Step s r (.ok t) → Accepted t rs u → Accepted s (r::rs) u

omit [Grammar] in
theorem Accepted.then_error {s t pre r e} (before : Accepted s pre t)
    (bad : Registry.Step t r (.error e)) (rest : List Registry.Row) :
    Registry.Run s (pre ++ r :: rest) (.error e) := by
  induction before with
  | nil => exact .stop bad
  | cons one _ ih => exact .next one (ih bad)

theorem first_error (s t : Registration.State) (known : String → Prop)
    (aliases : String → Result Unit) (text : String) (h : Candidate text)
    (fresh : ¬known (key text)) {pre rest r e}
    (rows : Reads normal (method_lines text) (pre ++ r :: rest))
    (before : Accepted s pre t) (bad : Registry.Step t r (.error e)) :
    define (registry s known aliases) text = .error e :=
  (public_iff s known aliases text h fresh _).mpr ⟨_,rows,before.then_error bad rest⟩

structure Single (text l : String) : Prop where
  raw : ∃ raw, method_lines text = [raw] ∧ Content raw l
  data : ¬method_starts_with l '@'

omit [Loading.Relations] in
theorem Single.read {text l xs} (one : Single text l) (d : DataLine l xs) :
    Reads normal (method_lines text) xs := by
  obtain ⟨⟨raw,line,c⟩,a⟩ := one
  rw [line]
  simpa only [List.append_nil] using Reads.cons (Line.data c a rfl d) Reads.nil

theorem invalid_prefix (s : Registration.State) (known : String → Prop)
    (aliases : String → Result Unit) (text l : String) (h : Candidate text)
    (fresh : ¬known (key text)) (single : Single text l) (p : isPrefix l)
    (rejected : PrefixText.parse l = none) :
    define (registry s known aliases) text = .error .definition := by
  have rows := single.read (.pref p)
  rw [rejected] at rows
  exact (public_iff s known aliases text h fresh _).mpr ⟨_,rows,.stop (.syntaxError l)⟩

def attributes (rest : Option String) := rest.elim [] (fun s => method_split s ';')

omit [Loading.Relations] in
theorem empty_attributes {xs a} (h : UnitText.Attributes xs a) (nil : xs = []) :
    a = some UnitText.initial := by
  induction h with
  | empty => rfl
  | last => simp at nil
  | failed _ ih =>
    simp only [List.append_eq_nil_iff] at nil
    exact ih nil.1

structure UnitLine (text l main : String) (rest : Option String) (n r : String)
    (names : List String) : Prop
    extends Single text l where
  notPrefix : ¬isPrefix l
  notDimension : ¬method_starts_with l '['
  sep : match rest with
    | none => method_split_once l ';' = none ∧ main = l
    | some more => method_split_once l ';' = some (main,more)
  fields : method_split main '=' = n :: r :: names

omit [Loading.Relations] in
theorem UnitLine.read {text l main rest n r names a}
    (line : UnitLine text l main rest n r names)
    (attrs : UnitText.Attributes (attributes rest) a) :
    Reads normal (method_lines text)
      [((a.map (UnitText.declaration n r names)).map DefinitionFile.Entry.unit).getD (.invalid l)] := by
  have rows := line.toSingle.read (.unit line.notPrefix line.notDimension)
  cases rest with
  | some rest =>
    rw [UnitText.parts _ _ _ _ _ _ line.sep line.fields attrs] at rows
    exact rows
  | none =>
    have plain : method_split_once l ';' = none ∧ main = l := line.sep
    obtain ⟨noSep,rfl⟩ := plain
    rw [UnitText.unqualified _ _ _ _ noSep line.fields] at rows
    rw [empty_attributes attrs rfl]
    exact rows

theorem invalid_attribute (s : Registration.State) (known : String → Prop)
    (aliases : String → Result Unit) (text : String) (h : Candidate text)
    (fresh : ¬known (key text)) {l main rest n r names}
    (line : UnitLine text l main rest n r names)
    (failed : UnitText.Attributes (attributes rest) none) :
    define (registry s known aliases) text = .error .definition :=
  (public_iff s known aliases text h fresh _).mpr
    ⟨_,line.read failed,.stop (.syntaxError l)⟩

theorem derived (s : Registration.State) (known : String → Prop)
    (aliases : String → Result Unit) (text : String) (h : Candidate text)
    (fresh : ¬known (key text)) {l main rest n r names a}
    (line : UnitLine text l main rest n r names)
    (attrs : UnitText.Attributes (attributes rest) (some a))
    (notBase : ¬UnitText.base (method_trim r)) (nd : method_trim (method_trim r) ≠ "[]")
    (f : ℝ) (root dim : Units)
    (resolution : Loading.Relations.eval s (method_trim r) = .ok (f,root,dim))
    (q : String) (declared : q = method_trim n ∨ q ∈ UnitText.usable names ++ a.2.2.2) :
    let d := UnitText.declaration n r names a
    let t := (Registry.unit s d).2
    define (registry s known aliases) text = .ok () ∧
      RustFragment.Fold.lookup t.names q = some (method_trim n) ∧
      RustFragment.Fold.lookup t.units (method_trim n) = some (Loading.entry d f root dim) := by
  let d := UnitText.declaration n r names a
  have added := Loading.derived s d notBase nd f root dim resolution
  refine ⟨(public_iff s known aliases text h fresh _).mpr
    ⟨_,line.read attrs,.next (.added added) .nil⟩,?_⟩
  rw [Registry.unit_eq,added]
  have spells : q = d.name ∨ d.symbol = some q ∨ q ∈ d.aliases := by
    unfold d UnitText.declaration
    cases hs : UnitText.usable names ++ a.2.2.2 <;> simp [hs] at declared ⊢ <;> grind
  refine ⟨Registration.explicit_spelling s (Loading.entry d f root dim) q spells,?_⟩
  change RustFragment.Fold.lookup (Registration.register s (Loading.entry d f root dim)).2.units
    (Loading.entry d f root dim).name = _
  have inserted (e : Registration.UnitRecord) :
      RustFragment.Fold.lookup (Registration.register s e).2.units e.name = some e := by
    rcases e with ⟨k,_|sym,as,desc⟩ <;> apply (RustFragment.Fold.lookup_insert _ k k _).trans <;>
      simp
  exact inserted _


theorem invalid_anywhere (s : Registration.State) (known : String → Prop)
    (aliases : String → Result Unit) (text : String) (h : Candidate text)
    (fresh : ¬known (key text)) {l main rest n r names before seg after}
    (line : UnitLine text l main rest n r names)
    (whereBad : attributes rest = before ++ seg :: after) (bad : UnitText.Invalid seg) :
    define (registry s known aliases) text = .error .definition :=
  invalid_attribute s known aliases text h fresh line
    (by rw [whereBad]; exact UnitText.reject_anywhere before after seg bad)

theorem invalid_relation (s : Registration.State) (known : String → Prop)
    (aliases : String → Result Unit) (text : String) (h : Candidate text)
    (fresh : ¬known (key text)) {l n r names}
    (line : Single text l) (np : ¬isPrefix l) (nd : ¬method_starts_with l '[')
    (plain : method_split_once l ';' = none) (fields : method_split l '=' = n :: r :: names)
    (derivedUnit : ¬UnitText.base (method_trim r))
    (bad : UnitLexing.Malformed (method_trim (method_trim r))) :
    define (registry s known aliases) text = .error .definition ∧
      (Registry.unit s (UnitText.declaration n r names UnitText.initial)).2 = s := by
  have rows := line.read (.unit np nd)
  rw [UnitText.unqualified _ _ _ _ plain fields] at rows
  have fail := Loading.malformed_unchanged s (UnitText.declaration n r names UnitText.initial)
    derivedUnit bad
  exact ⟨(public_iff s known aliases text h fresh _).mpr ⟨_,rows,.stop (.rejected fail)⟩,
    by rw [Registry.unit_eq,fail]⟩

end
end Pintrs.DefinitionAPI
