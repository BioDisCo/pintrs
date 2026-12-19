import Pintrs.Precedence

namespace Pintrs.Lexing
open scoped Classical
open RustFragment.Fold Definitions Precedence
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000
set_option maxRecDepth 4096

abbrev Text := List Char
abbrev method_chars := String.toList
abbrev method_collect := @id Text
abbrev method_iter := @id Text
abbrev method_is_ascii_digit (c : Char) := c.isDigit = true
abbrev call_Vec_new : Tokens := []
abbrev call_Token_Op := Token.op
abbrev call_Token_Num := Token.num
abbrev slice_between (cs : Text) (lo hi : Nat) := (cs.drop lo).take (hi-lo)
abbrev method_ok := @Except.toOption Unit ℝ
export Definitions (index method_len call_Some variant_Token_LParen variant_Token_RParen)

class Decimal where
  parse : String → Except Unit ℝ

variable [Decimal]
abbrev method_parse_f64 (cs : Text) := Decimal.parse (String.ofList cs)

def call_read_number : Text → Nat → Option (ℝ × Nat) :=
  rustFoldFromFile% "../../src/parser.rs" "read_number" using Lexing
def tokenize : String → Option Tokens :=
  rustFoldFromFile% "../../src/parser.rs" "tokenize" using Lexing

def Numeric (cs : Text) (start i : Nat) : Prop :=
  let c := index cs i
  i < cs.length ∧ (c.isDigit = true ∨ c = '.' ∨ c = 'e' ∨ c = 'E' ∨
    ((c = '+' ∨ c = '-') ∧ start < i ∧ (index cs (i-1) = 'e' ∨ index cs (i-1) = 'E')))

structure Literal (cs : Text) (start last : Nat) (v : ℝ) : Prop where
  nonempty : start < last
  bounds : last ≤ cs.length
  digits : ∀ i, start ≤ i → i < last → Numeric cs start i
  maximal : ¬Numeric cs start last
  value : Decimal.parse (String.ofList (slice_between cs start last)) = .ok v

omit [Decimal] in
theorem interval (step : Nat → Option (ForInStep Nat)) (lo hi : Nat)
    (bounds : lo ≤ hi) (advance : ∀ i, lo ≤ i → i < hi → step i = some (.yield (i+1)))
    (done : step hi = some (.done hi)) :
    Run step lo (some hi) := by
  induction bounds using Nat.decreasingInduction with
  | self => exact .stop done
  | of_succ i hi ih =>
    exact .next (advance i le_rfl hi) (ih (fun j ge => advance j (by omega)))

omit [Decimal] in
theorem logical_or (a b : Prop) [Decidable a] :
    (if a then True else b) = (a ∨ b) := by by_cases h : a <;> simp [h]

omit [Decimal] in
theorem logical_and (a b : Prop) [Decidable a] :
    (if a then b else False) = (a ∧ b) := by by_cases h : a <;> simp [h]

theorem scanned (cs : Text) (lo hi : Nat) (bounds : lo ≤ hi)
    (digits : ∀ i, lo ≤ i → i < hi → Numeric cs lo i)
    (maximal : ¬Numeric cs lo hi) :
    call_read_number cs lo =
      (Decimal.parse (String.ofList (slice_between cs lo hi))).toOption.map (·,hi) := by
  have reached (step : Nat → Option (ForInStep Nat))
      (h : ∀ i, step i = if Numeric cs lo i then some (.yield (i+1)) else some (.done i)) :
      whileOption step lo = some hi := by
    apply Run.value
    apply interval _ _ _ bounds
    · intro i l u
      rw [h, ite_eq_left (digits i l u)]
    · rw [h, ite_eq_right maximal]
  unfold call_read_number
  dsimp only
  rw [reached]
  · simp only [method_ok,method_parse_f64,method_iter,method_collect,id_eq,Option.bind_some]
    cases Decimal.parse (String.ofList (slice_between cs lo hi)) <;> rfl
  · intro i
    simp only [Numeric, method_len, method_is_ascii_digit, equal_structural, logical_or,
      logical_and, or_assoc, and_assoc, gt_iff_lt]
    congr 1

theorem number (cs : Text) (lo hi : Nat) (v : ℝ) (span : Literal cs lo hi v) :
    call_read_number cs lo = some (v,hi) := by
  rw [scanned cs lo hi span.nonempty.le span.digits span.maximal,span.value]
  rfl

inductive Piece (cs : Text) : Nat → Tokens → Nat → Prop where
  | space : cs[i]? = some ' ' ∨ cs[i]? = some '\t' → Piece cs i [] (i+1)
  | left : cs[i]? = some '(' → Piece cs i [.left] (i+1)
  | right : cs[i]? = some ')' → Piece cs i [.right] (i+1)
  | op : cs[i]? = some c → c = '+' ∨ c = '-' ∨ c = '/' ∨ c = '^' →
      Piece cs i [.op c] (i+1)
  | mul : cs[i]? = some '*' → cs[i+1]? ≠ some '*' → Piece cs i [.op '*'] (i+1)
  | pow : cs[i]? = some '*' → cs[i+1]? = some '*' → Piece cs i [.op '^'] (i+2)
  | value : cs[i]? = some c → c.isDigit = true ∨ c = '.' → Literal cs i j v →
      Piece cs i [.num v] j

inductive Lexes (cs : Text) : Nat → Tokens → Prop where
  | endOfInput : Lexes cs cs.length []
  | more : Piece cs i part j → Lexes cs j rest → Lexes cs i (part ++ rest)

abbrev State := Tokens × Nat
abbrev Next := State → Option (ForInStep State)

private theorem scanner (cs : Text) (ts : Tokens) (ok : Lexes cs 0 ts) (step : Next)
    (done : ∀ prev, step (prev,cs.length) = some (.done (prev,cs.length)))
    (advance : ∀ prev i part j, Piece cs i part j →
      step (prev,i) = some (.yield (prev ++ part,j))) :
    whileOption step ([],0) = some (ts,cs.length) := by
  suffices run : ∀ i out, Lexes cs i out → ∀ prev,
      Run step (prev,i) (some (prev ++ out,cs.length)) by
    exact (run 0 ts ok []).value
  intro i out valid
  induction valid with
  | endOfInput => intro prev; simp only [List.append_nil]; exact .stop (done prev)
  | more piece _ ih =>
    intro prev
    rw [← List.append_assoc]
    exact .next (advance prev _ _ _ piece) (ih _)

theorem tokens (s : String) (ts : Tokens) (ok : Lexes s.toList 0 ts) :
    tokenize s = some ts := by
  unfold tokenize
  dsimp only [method_chars,method_collect,call_Vec_new,id_eq]
  rw [scanner s.toList ts ok]
  · rfl
  · intro prev; simp [method_len]
  · intro prev i part j piece
    cases piece with
    | space h =>
      rcases h with h | h <;>
        have lt := (List.getElem?_eq_some_iff.mp h).choose <;>
        simp only [method_len,lt,ite_true,index,h,Option.getD_some,List.append_nil]
      all_goals rfl
    | left h | right h =>
      have lt := (List.getElem?_eq_some_iff.mp h).choose
      simp only [method_len,lt,ite_true,index,h,Option.getD_some]
      rfl
    | op h kind =>
      have lt := (List.getElem?_eq_some_iff.mp h).choose
      rcases kind with rfl|rfl|rfl|rfl <;>
        simp only [method_len,lt,ite_true,index,h,Option.getD_some] <;> rfl
    | pow h next =>
      have lt := (List.getElem?_eq_some_iff.mp h).choose
      have more := (List.getElem?_eq_some_iff.mp next).choose
      simp only [method_len,lt,more,ite_true,index,h,next,Option.getD_some,equal_structural]
      rfl
    | mul h next =>
      have lt := (List.getElem?_eq_some_iff.mp h).choose
      simp only [method_len,lt,ite_true,index,h,Option.getD_some,equal_structural]
      by_cases more : i + 1 < s.toList.length
      · have neq : s.toList[i+1] ≠ '*' := by simpa [more] using next
        simp [more,neq]
      · simp [more]
    | value h start lit =>
      have lt := (List.getElem?_eq_some_iff.mp h).choose
      simp only [method_len,lt,ite_true,index,h,Option.getD_some,number _ _ _ _ lit]
      rcases start with digit|rfl
      · simp only [method_is_ascii_digit, digit, ite_true]
        repeat' first | rfl | split
        all_goals contradiction
      · rfl

@[instance_reducible] def grammar (depth : Nat) : Grammar :=
  layer ⟨tokenize, fun _ _ => none, fun _ _ => none, Decimal.parse⟩ depth

def expanded (s : String) := method_replace (method_trim s) 'π'
  "3.1415926535897932384626433832795028841971693993751"

theorem evaluate (s : String) (ts : Tokens) (v : ℝ) (n : Nat)
    (nonempty : method_trim s ≠ "")
    (complex : ∀ x, Decimal.parse (method_trim s) ≠ .ok x)
    (pieces : Lexes (expanded s).toList 0 ts)
    (tree : Derives ts .sum n 0 v ts.length) (d : Nat) (enough : d ≥ n) :
    @simple (grammar d) s = some v := by
  have computed : @call_eval_expression (grammar d) (expanded s) = some v :=
    expression ⟨tokenize, fun _ _ => none, fun _ _ => none, Decimal.parse⟩
      _ _ _ _ (tokens _ _ pieces) tree d enough
  have parse : @Grammar.float (grammar d) = Decimal.parse := by cases d <;> rfl
  simp only [simple, Definitions.method_is_empty, nonempty, ite_false, Definitions.method_parse_f64,
    parse]
  cases h : Decimal.parse (method_trim s) with
  | ok x => exact False.elim (complex x h)
  | error => exact computed

theorem decimal (s : String) (v : ℝ) (ne : method_trim s ≠ "")
    (h : Decimal.parse (method_trim s) = .ok v) (d : Nat) :
    @simple (grammar d) s = some v :=
  @Definitions.float (grammar d) s v ne (by cases d <;> exact h)

end
end Pintrs.Lexing
