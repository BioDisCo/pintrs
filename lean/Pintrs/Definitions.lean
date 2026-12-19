import Pintrs.Grouping

namespace Pintrs.Definitions
open scoped Classical
noncomputable section

abbrev method_trim (s : String) := (s.dropWhile Char.isWhitespace).dropEndWhile Char.isWhitespace |>.toString
abbrev method_trim_end (s : String) := (s.dropEndWhile Char.isWhitespace).toString
abbrev method_find (s : String) (c : Char) := s.toList.findIdx? (· == c)
abbrev slice_to (s : String) (n : Nat) := (s.take n).toString
abbrev method_ends_with (s : String) (c : Char) := s.toList.getLast? = some c
abbrev method_is_empty (s : String) := s = ""
abbrev method_to_string := @id String
abbrev method_split (s : String) (c : Char) := s.splitOn (String.singleton c)
abbrev method_split_once (s : String) (c : Char) :=
  (method_find s c).map fun i => (slice_to s i,(s.drop (i+1)).toString)
abbrev call_Some {α : Type} := @some α
abbrev record_DimensionDef_name_relation := @Prod.mk String (Option String)
abbrev record_AliasDef_name_aliases := @Prod.mk String (List String)
abbrev method_collect := @id (List String)
abbrev method_iter := @id (List String)
abbrev method_map (xs : List String) (f : String → String) := xs.map f
abbrev method_filter (xs : List String) (f : String → Prop) := xs.filter fun s => decide (f s)
abbrev method_len {α : Type} := @List.length α
abbrev index {α : Type} [Inhabited α] (xs : List α) (n : Nat) := xs[n]?.getD default
abbrev slice_from (xs : List String) (n : Nat) := xs.drop n

def uncomment : String → String :=
  rustFoldFromFile% "../../src/parser.rs" "strip_comment" using Definitions
def isPrefix : String → Prop :=
  rustFoldFromFile% "../../src/parser.rs" "is_prefix_line" using Definitions
def dimensionLine : String → Option (String × Option String) :=
  rustFoldFromFile% "../../src/parser.rs" "parse_dimension" using Definitions
def aliasLine : String → Option (String × List String) :=
  rustFoldFromFile% "../../src/parser.rs" "parse_alias" using Definitions

theorem uncomment_at (s : String) :
    uncomment s = match method_find s '#' with
      | some i => method_trim_end (slice_to s i)
      | none => s := by unfold uncomment; cases method_find s '#' <;> rfl

theorem prefix_iff (s : String) :
    isPrefix s ↔ ∃ i, method_find s '=' = some i ∧
      (method_trim (slice_to s i)).toList.getLast? = some '-' := by
  unfold isPrefix
  cases method_find s '=' <;> simp [method_ends_with]

theorem dimension_spec (s : String) :
    dimensionLine s = (method_split_once s '=').map fun (a,b) =>
      (method_trim a,if method_trim b = "" then none else some (method_trim b)) := by
  unfold dimensionLine
  cases method_split_once s '=' <;> rfl

theorem aliases (s name : String) (a : List String) (h : method_split s '=' = name :: a)
    (ne : a ≠ []) : aliasLine s = some (method_trim name, (a.map method_trim).filter
      fun t => decide (t ≠ "" ∧ t ≠ "_")) := by
  have hn : ¬ (name :: a).length < 2 := by cases a <;> simp_all
  simp only [aliasLine, h, method_len, hn, ite_false, method_iter, method_map, method_filter,
    method_collect, record_AliasDef_name_aliases, call_Some, slice_from, index,
    method_to_string, method_is_empty, id_eq, RustFragment.Fold.unequal_structural,
    ite_prop_iff_or, and_false, or_false]
  rfl

inductive Token where
  | num (value : ℝ)
  | op (symbol : Char)
  | left
  | right
  deriving Inhabited

abbrev Parse := List Token → Nat → Option (ℝ × Nat)

class Grammar where
  tokenize : String → Option (List Token)
  atom : Parse
  power : Parse
  float : String → Except Unit ℝ

variable [Grammar]
abbrev call_tokenize := Grammar.tokenize
abbrev call_eval_atom := Grammar.atom
abbrev call_eval_power := Grammar.power
abbrev method_parse_f64 := Grammar.float
abbrev method_get (xs : List Token) (n : Nat) := xs[n]?
abbrev method_replace (s : String) (c : Char) (t : String) := s.replace (String.singleton c) t
abbrev deref {α : Type} := @id α
abbrev method_powf := Real.rpow
@[match_pattern] abbrev variant_Token_Num := Token.num
@[match_pattern] abbrev variant_Token_Op := Token.op
@[match_pattern] abbrev variant_Token_LParen := Token.left
@[match_pattern] abbrev variant_Token_RParen := Token.right

def call_eval_multiplicative : Parse :=
  rustFoldFromFile% "../../src/parser.rs" "eval_multiplicative" using Definitions
def call_eval_additive : Parse :=
  rustFoldFromFile% "../../src/parser.rs" "eval_additive" using Definitions
def atom : Parse :=
  rustFoldFromFile% "../../src/parser.rs" "eval_atom" using Definitions
def power : Parse :=
  rustFoldFromFile% "../../src/parser.rs" "eval_power" using Definitions
def call_eval_tokens : Parse :=
  rustFoldFromFile% "../../src/parser.rs" "eval_tokens" using Definitions
def call_eval_expression : String → Option ℝ :=
  rustFoldFromFile% "../../src/parser.rs" "eval_expression" using Definitions
def simple : String → Option ℝ :=
  rustFoldFromFile% "../../src/parser.rs" "eval_simple_expr" using Definitions

theorem complete (s : String) (x : ℝ) :
    call_eval_expression s = some x ↔ ∃ ts, Grammar.tokenize s = some ts ∧
        call_eval_additive ts 0 = some (x,ts.length) := by
  unfold call_eval_expression call_tokenize call_eval_tokens
  cases Grammar.tokenize s with
  | none => simp
  | some ts =>
    cases ha : call_eval_additive ts 0 with
    | none => simp [ha]
    | some p =>
      obtain ⟨v,n⟩ := p
      by_cases h : n = ts.length <;> simp [call_Some, method_len, h, ha]

theorem float (s : String) (v : ℝ) (ne : method_trim s ≠ "")
    (h : Grammar.float (method_trim s) = .ok v) : simple s = some v := by
  simp [simple, method_is_empty, ne, method_parse_f64, h, call_Some]

theorem balanced (ts : List Token) (i j : Nat) (v : ℝ) (hl : ts[i]? = some .left)
    (h : call_eval_additive ts (i+1) = some (v,j)) :
    atom ts i = if ts[j]? = some .right then some (v,j+1) else none := by
  have lt := List.getElem?_eq_some_iff.mp hl |>.choose
  simp only [atom, method_len, not_le.mpr lt, ite_false, index, hl, Option.getD_some,
    h, method_get, Option.bind_some]
  cases ts[j]? with
  | none => rfl
  | some t => cases t <;> simp [call_Some]

theorem exponent (ts : List Token) (i j : Nat) (v : ℝ)
    (base : Grammar.atom ts i = some (v,j)) (op : ts[j]? = some (.op '^')) :
    power ts i = (Grammar.power ts (j+1)).map fun (x,n) => (v^x,n) := by
  simp only [power, call_eval_atom, base, Option.bind_some, method_get, op,
    deref, id_eq, RustFragment.Fold.equal_structural, ite_true,
    call_eval_power]
  cases Grammar.power ts (j+1) <;> rfl

end
end Pintrs.Definitions
