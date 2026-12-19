import Pintrs.Dimensions
import Pintrs.Containers
import Pintrs.UnitLexing

namespace Pintrs.ExpressionCache
open scoped Classical
open RustFragment.Fold
noncomputable section

/-- The caller supplies the evaluator for an already checked token stream. -/
structure State where
  read : UnitLexing.Tokens → Result Units
  expressions : Entries Units
  info : Entries Entry

abbrev method_trim := Definitions.method_trim
abbrev method_is_empty (s : String) := s = ""
abbrev method_get := @lookup Units
abbrev method_len := @List.length (String × Units)
abbrev method_to_string := @id String
abbrev method_clone := @id Units
abbrev field_unit_expr_cache := State.expressions
abbrev call_UnitsContainer_new := Units.call_Self_new
abbrev call_checked_characters := Grouping.check
abbrev call_checked_tokens [Lexing.Decimal] := UnitLexing.check
abbrev method_eval_unit_expr_tokens := State.read
def State.evaluate [Lexing.Decimal] (s : State) (k : String) :=
  (Grouping.check k).bind fun cs => (UnitLexing.check cs).bind s.read
abbrev set_unit_expr_cache (s : State) (xs : Entries Units) := {s with expressions := xs}
abbrev set_unit_info_cache (s : State) (xs : Entries Entry) := {s with info := xs}

abbrev Update := State → Result Unit × State
abbrev PrefixUpdate := (State → State)
abbrev method_try_add_unit (s : State) (f : Update) := f s
abbrev method_add_prefix (s : State) (f : PrefixUpdate) := ((),f s)
class PrefixOrder where
  rebuild : State → State
variable [PrefixOrder]
abbrev method_rebuild_sorted_prefixes (s : State) := ((), PrefixOrder.rebuild s)

def parse [Lexing.Decimal] : State → String → Result Units × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::parse_unit_expr" using ExpressionCache
def defineUnit : State → Update → Result Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::define_unit" using ExpressionCache
def definePrefix : State → PrefixUpdate → Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::define_prefix" using ExpressionCache

def Sound [Lexing.Decimal] (s : State) := ∀ k v, lookup s.expressions k = some v → s.evaluate k = .ok v

omit [PrefixOrder] in
theorem invalidate (s : State) (f : Update) (t : State) (h : f s = (.ok (),t)) :
    defineUnit s f = (.ok (),{ t with expressions := [], info := [] }) := by
  simp only [defineUnit, method_try_add_unit, h, bindStateResult]

theorem invalidate_prefix (s : State) (f : PrefixUpdate) :
    definePrefix s f = ((),{ PrefixOrder.rebuild (f s) with expressions := [], info := [] }) := rfl

variable [Lexing.Decimal]

omit [PrefixOrder] in
theorem transparent (s : State) (hs : Sound s) (raw : String) :
    let k := method_trim raw
    let x := parse s raw
    x.1 = (if k = "" ∨ k = "dimensionless" then .ok ⟨[]⟩ else s.evaluate k) ∧
    Sound x.2 ∧ x.2.info = s.info ∧ x.2.evaluate = s.evaluate ∧
    (∀ e, x.1 = .error e → x.2 = s) ∧
    (512 ≤ s.expressions.length → x.2 = s) := by
  simp only [parse, method_is_empty, field_unit_expr_cache, method_get, method_clone,
    method_len, method_to_string, method_eval_unit_expr_tokens, call_checked_tokens,
    id_eq, equal_structural, ite_prop_iff_or, and_true, or_iff_not_imp_left]
  generalize method_trim raw = k
  by_cases blank : k = ""
  · simp [blank, hs]; rfl
  by_cases one : k = "dimensionless"
  · simp [one, hs]; rfl
  simp only [blank, one, ite_false, not_false_eq_true, true_implies]
  cases hx : lookup s.expressions k with
  | some v => simp [hs k v hx, hs]
  | none =>
    unfold State.evaluate
    cases chk : Grouping.check k with
    | error e => simp [call_checked_characters, chk, bindStateResult, hs, Except.bind]
    | ok chars =>
      simp only [call_checked_characters, chk, bindStateResult, Except.bind]
      cases lex : UnitLexing.check chars with
      | error e => simp [hs]
      | ok tokens =>
        dsimp only
        cases he : s.read tokens with
        | error e => simp [hs]
        | ok v =>
          by_cases full : s.expressions.length < 512
          · simp [full, set_unit_expr_cache, Nat.not_le.mpr full]
            intro j w hw
            by_cases hj : j = k
            · subst j
              simp only [lookup_insert, ite_true, Option.some.injEq] at hw
              simp [State.evaluate, chk, lex, Except.bind, he, hw]
            · exact hs j w (by simpa [hj] using hw)
          · simp [full, hs]

omit [PrefixOrder] in
theorem sequential (s : State) (hs : Sound s) (first next : String) :
    (parse (parse s first).2 next).1 = (parse s next).1 := by
  have one := transparent s hs first
  rw [(transparent _ one.2.1 next).1,(transparent s hs next).1,one.2.2.2.1]

omit [PrefixOrder] in
theorem malformed (s : State) (hs : Sound s) (raw : String)
    (invalid : UnitLexing.Malformed (method_trim raw)) :
    parse s raw = (.error .definition,s) := by
  have ne := UnitLexing.nonempty _ invalid
  have nd := (UnitLexing.not_special _ invalid).2
  have hc := transparent s hs raw
  have err : (parse s raw).1 = .error .definition := by
    rw [hc.1]
    simp only [ne,nd,or_self,ite_false,State.evaluate,Grouping.correct]
    split
    · have h := invalid.resolve_left (not_not.mpr (by assumption))
      simp [UnitLexing.error h,Except.bind]
    · rfl
  exact Prod.ext err (hc.2.2.2.2.1 _ err)

omit [PrefixOrder] in
theorem unbalanced (s : State) (hs : Sound s) (raw : String)
    (invalid : ¬Grouping.Balanced 0 (method_trim raw).toList) :
    parse s raw = (.error .definition,s) := malformed s hs raw (.inl invalid)

abbrev Relation := UnitLexing.Tokens → Result (ℝ × Units × Units)
abbrev Scalar := ℝ
abbrev method_eval_relation_tokens := @id Relation

def resolveRelation : Relation → String → Result (ℝ × Units × Units) :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::resolve_relation" using ExpressionCache

omit [PrefixOrder] in
theorem relation_checked (interpret : Relation) (raw : String)
    (ne : method_trim raw ≠ "") (dim : method_trim raw ≠ "[]") :
    let k := method_trim raw
    resolveRelation interpret raw =
      if Grouping.Balanced 0 k.toList then (UnitLexing.check k.toList).bind interpret
      else .error .definition := by
  simp only [resolveRelation, method_is_empty, equal_structural, ne, dim, ite_false,
    call_checked_characters, call_checked_tokens, Grouping.correct]
  split <;> rfl

end
end Pintrs.ExpressionCache
