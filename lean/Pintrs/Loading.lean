import Pintrs.Registration
import Pintrs.ExpressionCache

namespace Pintrs.Loading
open scoped Classical
open RustFragment.Fold Registration
noncomputable section
set_option linter.style.nameCheck false

structure Declaration where
  name : String
  symbol : Option String
  aliases : List String
  isBase : Prop
  dimension : Option String
  relation : String
  offset : Option ℝ
  logBase : Option ℝ
  logFactor : Option ℝ

abbrev Scalar := ℝ
abbrev field_name := Declaration.name
abbrev field_symbol := Declaration.symbol
abbrev field_aliases := Declaration.aliases
abbrev field_is_base := Declaration.isBase
abbrev field_dimension := Declaration.dimension
abbrev field_relation := Declaration.relation
abbrev field_offset := Declaration.offset
abbrev field_logbase := Declaration.logBase
abbrev field_logfactor := Declaration.logFactor
abbrev field_dimensions := State.dimensions
abbrev set_dimensions (s : State) (dims : Entries (Option String)) := {s with dimensions := dims}
abbrev method_as_ref := @id (Option String)
abbrev method_unwrap (s : Option String) := s.getD ""
abbrev method_unwrap_or := @Option.getD ℝ
abbrev method_clone {α : Type} := @id α
abbrev call_UnitsContainer_from_single := Units.singleton
abbrev call_UnitsContainer_new := Units.call_Self_new
abbrev method_trim := ExpressionCache.method_trim
abbrev method_register_unit := register
abbrev record_UnitEntry_name_factor_root_units_dimensionality_offset_logbase_logfactor_symbol_aliases
    (n : String) (f : ℝ) (root dim : Units) (off : ℝ) (b m : Option ℝ)
    (symbol : Option String) (aliases : List String) : UnitRecord :=
  ⟨n,symbol,aliases,⟨f,root,dim,off,b,m⟩⟩

class Relations extends Lexing.Decimal where
  tokens : State → ExpressionCache.Relation
variable [Relations]
def Relations.eval (s : State) := ExpressionCache.resolveRelation (Relations.tokens s)
abbrev method_resolve_relation := Relations.eval

def addUnit : State → Declaration → Result Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::try_add_unit" using Loading

def entry (d : Declaration) (f : ℝ) (root dim : Units) : UnitRecord :=
  ⟨d.name,d.symbol,d.aliases,⟨f,root,dim,d.offset.getD 0,d.logBase,d.logFactor⟩⟩

theorem base (s : State) (d : Declaration) (dimension : String)
    (hb : d.isBase) (valid : d.dimension = some dimension) :
    let e := entry d 1 (Units.singleton d.name 1) (Units.singleton dimension 1)
    let t := (register s e).2
    addUnit s d = (.ok (), {t with dimensions := insert t.dimensions dimension none}) := by
  simp only [addUnit, field_is_base, hb, ite_true, field_dimension, valid]
  rfl

theorem dimensionless (s : State) (d : Declaration) (hb : ¬d.isBase)
    (h : method_trim d.relation = "[]") :
    let e := entry d 1 (Units.singleton d.name 1) ⟨[]⟩
    addUnit s d = (.ok (), (register s e).2) := by
  simp only [addUnit, field_is_base, hb, ite_false, field_relation, equal_structural, h, ite_true]
  rfl

theorem unresolved (s : State) (d : Declaration) (hb : ¬d.isBase)
    (h : method_trim d.relation ≠ "[]") (err : Error)
    (failure : Relations.eval s d.relation = .error err) :
    addUnit s d = (.error err,s) := by
  simp only [addUnit, field_is_base, hb, ite_false, field_relation, equal_structural, h,
    method_resolve_relation, failure, bindStateResult]

theorem malformed_unchanged (s : State) (d : Declaration) (hb : ¬d.isBase)
    (invalid : UnitLexing.Malformed (method_trim d.relation)) :
    addUnit s d = (.error .definition,s) := by
  have ne := UnitLexing.nonempty _ invalid
  have nd := (UnitLexing.not_special _ invalid).1
  apply unresolved s d hb nd
  unfold Relations.eval
  rw [ExpressionCache.relation_checked _ _ ne nd]
  split
  · have h := invalid.resolve_left (not_not.mpr (by assumption))
    simp [UnitLexing.error h,Except.bind]
  · rfl

theorem derived (s : State) (d : Declaration) (hb : ¬d.isBase)
    (h : method_trim d.relation ≠ "[]") (f : ℝ) (root dim : Units)
    (success : Relations.eval s d.relation = .ok (f,root,dim)) :
    addUnit s d = (.ok (), (register s (entry d f root dim)).2) := by
  simp only [addUnit, field_is_base, hb, ite_false, field_relation, equal_structural, h,
    method_resolve_relation, success, bindStateResult]
  rfl

theorem derived_preserves_seconds (s : State) (d : Declaration) (hb : ¬d.isBase)
    (h : method_trim d.relation ≠ "[]") (f : ℝ) (root dim : Units)
    (success : Relations.eval s d.relation = .ok (f,root,dim))
    (p : String) (known : lookup s.prefixMap p ≠ none)
    (ne : Implicit (entry d f root dim) (p ++ "s")) :
    let t := (addUnit s d).2
    lookup t.units d.name = some (entry d f root dim) ∧
    lookup t.names (p ++ "s") = lookup s.names (p ++ "s") := by
  rw [derived s d hb h f root dim success]
  have ok := register_preserves s _ _ (prefix_protected s p known) ne
  exact ⟨by simp only [ok.2.2, lookup_insert]; simp [entry], ok.1⟩

end
end Pintrs.Loading

namespace Pintrs.PrefixOrder
open scoped Classical
open RustFragment.Fold Registration
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 800000

abbrev Item := ℝ × Option String × List String
abbrev Prefix := Resolution.Prefix
abbrev field_prefixes := State.prefixes
abbrev set_sorted_prefixes (s : State) (order : List Prefix) := {s with order := order}
abbrev call_Vec_new : List Prefix := []
abbrev field_0 := @Prod.fst String ℝ
abbrev field_factor := @Prod.fst ℝ (Option String × List String)
abbrev field_symbol (i : Item) := i.2.1
abbrev field_aliases (i : Item) := i.2.2
abbrev method_is_empty (s : String) := s = ""
abbrev method_len := String.utf8ByteSize
abbrev method_clone {α : Type} := @id α
abbrev call_std_cmp_Reverse (k : Nat) : Int := -(k : Int)
abbrev update_sort_by_key (xs : List Prefix) (key : Prefix → Int) :=
  xs.mergeSort fun x y => decide (key x ≤ key y)

def rebuild : State → Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::rebuild_sorted_prefixes" using PrefixOrder

def Longer (x y : Prefix) : Prop := y.1.utf8ByteSize ≤ x.1.utf8ByteSize

private theorem longest_first (xs : List Prefix) :
    (update_sort_by_key xs (fun x => call_std_cmp_Reverse x.1.utf8ByteSize)).Pairwise Longer := by
  let k := fun x : Prefix => call_std_cmp_Reverse x.1.utf8ByteSize
  have tr : ∀ a b c, decide (k a ≤ k b) = true → decide (k b ≤ k c) = true →
      decide (k a ≤ k c) = true := by intro a b c; simp; exact Int.le_trans
  have tot : ∀ a b, (decide (k a ≤ k b) || decide (k b ≤ k a)) = true := by
    intro a b; simp; exact Int.le_total _ _
  unfold Longer
  simpa [k, update_sort_by_key, call_std_cmp_Reverse] using List.pairwise_mergeSort tr tot xs

theorem ordered (s : State) : (rebuild s).2.order.Pairwise Longer := by
  apply longest_first

private theorem fold_mem {σ α : Type} (P : σ → Prop) (Q : α → Prop)
    (step : σ → α → σ) (s : σ) (xs : List α)
    (extend : ∀ t x, P (step t x) ↔ P t ∨ Q x) :
    P (xs.foldl step s) ↔ P s ∨ ∃ x ∈ xs, Q x := by
  induction xs generalizing s with
  | nil => simp
  | cons a xs ih => simp [ih, extend, or_assoc]

abbrev Acc := State × List Prefix

def Spelling (p : String) (f : ℝ) (i : String × Item) : Prop :=
  p ≠ "" ∧ f = i.2.1 ∧ (p = i.1 ∨ i.2.2.1 = some p ∨ p ∈ i.2.2.2)

private theorem members (p : String) (f : ℝ)
    (step : Acc → String × Item → Acc) (s : State)
    (extend : ∀ t x, (p,f) ∈ (step t x).2 ↔ (p,f) ∈ t.2 ∨ Spelling p f x) :
    (p,f) ∈ (s.prefixes.foldl step (s,[])).2 ↔ ∃ x ∈ s.prefixes, Spelling p f x := by
  simpa using fold_mem (fun t : Acc => (p,f) ∈ t.2) (Spelling p f) step (s,[]) s.prefixes extend

private theorem aliases (p : String) (f scale : ℝ) (xs : List String) (init : Acc) :
    (p,f) ∈ (xs.foldl (fun (t : Acc) a =>
      if a = "" then t else (t.1,t.2 ++ [(a,scale)])) init).2 ↔
      (p,f) ∈ init.2 ∨ (p ≠ "" ∧ f = scale ∧ p ∈ xs) := by
  induction xs generalizing init with
  | nil => simp
  | cons a xs ih =>
    rw [List.foldl_cons, ih]
    by_cases h : a = "" <;> simp [h] <;> grind

theorem member (s : State) (p : String) (f : ℝ) :
    (p,f) ∈ (rebuild s).2.order ↔ ∃ x ∈ s.prefixes, Spelling p f x := by
  unfold rebuild
  simp only [update_sort_by_key, List.mem_mergeSort]
  apply members
  rintro t ⟨name,scale,sym,names⟩
  cases sym <;> simp only [field_symbol,field_aliases,field_factor,method_clone,
    method_is_empty,id_eq,Option.elim_none,Option.elim_some, Spelling]
  all_goals split_ifs <;> simp [aliases] <;> grind

private theorem longer_misses (t : Resolution.Table) (p a : String) (g : ℝ)
    (diff : a ≠ p) (len : p.utf8ByteSize ≤ a.utf8ByteSize) :
    Resolution.method_prefix_candidate t (p ++ "s") a g = none := by
  by_cases starts : (p ++ "s").startsWith a
  · have pre := String.startsWith_string_iff.mp starts
    by_cases h : a.toList.length ≤ p.toList.length
    · have hp : p.toList <+: (p ++ "s").toList := by simp
      obtain ⟨suffix,hs⟩ := List.prefix_of_prefix_length_le pre hp h
      have he : a ++ String.ofList suffix = p := by
        apply String.toList_inj.mp
        simpa using hs
      rw [← he, String.utf8ByteSize_append] at len
      have empty := String.utf8ByteSize_eq_zero_iff.mp
        (show (String.ofList suffix).utf8ByteSize = 0 by omega)
      exact False.elim (diff (by simpa [empty] using he))
    · have he : a = p ++ "s" := String.toList_inj.mp (pre.eq_of_length_le (by
        rw [String.toList_append, List.length_append]
        have one : "s".toList.length = 1 := rfl
        omega))
      subst a
      have strip : Resolution.method_strip_prefix (p ++ "s") (p ++ "s") = some "" := by
        simpa using strip_join (p ++ "s") ""
      simp [Resolution.method_prefix_candidate, strip, Resolution.method_is_empty]
  · simp [Resolution.method_prefix_candidate, Resolution.method_strip_prefix, starts]

theorem prefixed_seconds (s : State) (p k : String) (f : ℝ) (seconds e : UnitRecord)
    (registered : lookup s.prefixMap p ≠ none) (fresh : lookup s.names (p ++ "s") = none)
    (symbolLookup : lookup s.names "s" = some k) (decl : lookup s.units k = some seconds)
    (diff : k ≠ e.name) (free : Implicit e (p ++ "s")) (keep : Implicit e "s")
    (present : ∃ x ∈ s.prefixes, Spelling p f x)
    (consistent : ∀ x ∈ s.prefixes, ∀ g, Spelling p g x → g = f) :
    let t := table (register s e).2 (rebuild s).2.order
    Resolution.known t (p ++ "s") ∧ Resolution.canonical t (p ++ "s") = .ok (p ++ "s") ∧
    Resolution.resolve t (p ++ "s") =
      .ok (f * seconds.data.factor, seconds.data.root, seconds.data.dim) := by
  obtain ⟨before,after,eq,first⟩ := List.eq_append_cons_of_mem ((member s p f).mpr present)
  have sort := ordered s
  rw [eq, List.pairwise_append] at sort
  rw [eq]
  apply resolve_seconds s p k f seconds e registered fresh symbolLookup decl diff free keep
  rintro ⟨a,g⟩ ha
  have len := sort.2.2 (a,g) ha (p,f) (by simp)
  apply longer_misses _ _ _ _ _ len
  intro same
  change a = p at same
  subst a
  have hx : (p,g) ∈ (rebuild s).2.order := by rw [eq]; exact List.mem_append_left _ ha
  obtain ⟨x,mem,spelling⟩ := (member s p g).mp hx
  exact first (consistent x mem g spelling ▸ ha)

private theorem order_kept (s : State) (name k : String) :
    (method_register_name s name k).2.order = s.order := by
  simp only [method_register_name]
  split_ifs <;> rfl

private theorem aliases_keep_order (s : State) (k : String) (names : List String) :
    (names.foldl (fun t a => (method_register_name t a k).2) s).order = s.order := by
  induction names generalizing s with
  | nil => rfl
  | cons a xs ih => exact (ih _).trans (order_kept s a k)

theorem register_keeps_order (s : State) (e : UnitRecord) :
    (register s e).2.order = s.order := by
  rcases e with ⟨name,_ | sym,names,d⟩
  · exact (aliases_keep_order _ name names).trans (order_kept s name name)
  · let t := (method_register_name s name name).2
    exact (aliases_keep_order {t with names := insert t.names sym name} name names).trans
      (order_kept s name name)

open Loading in
theorem derived_keeps_resolution [Relations] (s : State) (d : Declaration)
    (hb : ¬d.isBase) (h : method_trim d.relation ≠ "[]") (scale : ℝ) (root dim : Units)
    (success : Relations.eval s d.relation = .ok (scale,root,dim))
    (p k : String) (f : ℝ) (seconds : UnitRecord)
    (registered : lookup s.prefixMap p ≠ none) (fresh : lookup s.names (p ++ "s") = none)
    (symbolLookup : lookup s.names "s" = some k) (decl : lookup s.units k = some seconds)
    (diff : k ≠ d.name) (free : Implicit (entry d scale root dim) (p ++ "s"))
    (keep : Implicit (entry d scale root dim) "s")
    (ready : s.order = (rebuild s).2.order)
    (present : ∃ x ∈ s.prefixes, Spelling p f x)
    (consistent : ∀ x ∈ s.prefixes, ∀ g, Spelling p g x → g = f) :
    let t := (addUnit s d).2
    Resolution.resolve (table t t.order) (p ++ "s") =
      .ok (f * seconds.data.factor, seconds.data.root, seconds.data.dim) := by
  rw [derived s d hb h scale root dim success]
  dsimp only
  rw [register_keeps_order, ready]
  exact (prefixed_seconds s p k f seconds _ registered fresh symbolLookup decl diff
    free keep present consistent).2.2

end
end Pintrs.PrefixOrder
