import Pintrs.Lexing

namespace Pintrs.UnitLexing
open scoped Classical
open RustFragment.Fold
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 3000000
set_option maxRecDepth 8192

inductive Op where
  | mul | div | pow
inductive Token where
  | num (v : ℝ)
  | name (s : String)
  | op (o : Op)
  | left | right

abbrev Tokens := List Token
abbrev Text := List Char
abbrev State := Tokens × Nat
abbrev Next := State → Option (ForInStep State)
abbrev call_RelToken_Number := Token.num
abbrev call_RelToken_UnitRef := Token.name
abbrev call_RelToken_Op := Token.op
@[match_pattern] abbrev variant_RelToken_Op := Token.op
@[match_pattern] abbrev variant_RelToken_LParen := Token.left
@[match_pattern] abbrev variant_RelToken_RParen := Token.right
abbrev variant_RelOp_Div := Op.div
abbrev variant_RelOp_Mul := Op.mul
abbrev variant_RelOp_Pow := Op.pow
abbrev call_Vec_new : Tokens := []
abbrev method_collect := String.ofList
abbrev method_is_empty {α : Type} [Inhabited α] (v : α) := v = default
abbrev method_last := @List.getLast? Token
export Lexing (slice_between method_iter method_is_ascii_digit)
export Definitions (index method_trim method_len call_Some method_to_string)
export Grouping (call_Box_new record_PintError_DefinitionSyntaxError_message)
abbrev method_ok_or_else (ts : Option Tokens) (err : Unit → Error) : Result Tokens :=
  ts.elim (.error (err ())) Except.ok

def call_is_rel_separator : Char → Prop :=
  rustFoldFromFile% "../../src/registry.rs" "is_rel_separator" using UnitLexing

theorem separator_iff (c : Char) :
    call_is_rel_separator c ↔ c ∈ [' ','\t','*','/','^','(',')'] := by
  unfold call_is_rel_separator
  split <;> simp_all

variable [Lexing.Decimal]
abbrev call_parser_read_number := Lexing.call_read_number
def call_read_coefficient : Text → Nat → Option (ℝ × Nat) :=
  rustFoldFromFile% "../../src/registry.rs" "read_coefficient" using UnitLexing
def call_tokenize_relation : Text → Option Tokens :=
  rustFoldFromFile% "../../src/registry.rs" "tokenize_relation" using UnitLexing
def check : Text → Result Tokens :=
  rustFoldFromFile% "../../src/registry.rs" "checked_tokens" using UnitLexing



def Blank (cs : Text) (i : Nat) :=
  i < cs.length ∧ (index cs i = ' ' ∨ index cs i = '\t')

structure Gap (cs : Text) (i j : Nat) : Prop where
  range : i ≤ j
  bounds : j ≤ cs.length
  spaces : ∀ k, i ≤ k → k < j → Blank cs k
  stop : ¬Blank cs j

def afterSign (cs : Text) (j : Nat) :=
  if index cs j = '-' ∨ index cs j = '+' then j+1 else j

theorem coefficient (cs : Text) (i j : Nat) (gap : Gap cs i j) :
    call_read_coefficient cs i = if j = cs.length then none else
      (Lexing.call_read_number cs (afterSign cs j)).map fun p =>
        (if index cs j = '-' then -p.1 else p.1,p.2) := by
  have reached (step : Nat → Option (ForInStep Nat))
      (h : ∀ k, step k = if Blank cs k then some (.yield (k+1)) else some (.done k)) :
      whileOption step i = some j := by
    apply Run.value
    apply Lexing.interval _ _ _ gap.range
    · intro k l u
      rw [h,ite_eq_left (gap.spaces k l u)]
    · rw [h,ite_eq_right gap.stop]
  unfold call_read_coefficient
  dsimp only
  rw [reached]
  · have bindMap (v : Option (ℝ × Nat)) (g : ℝ × Nat → ℝ × Nat) :
        v.bind (fun x => call_Some (g x)) = v.map g := by cases v <;> rfl
    simp only [Option.bind_some,equal_structural,method_len,Lexing.logical_or,
      show Char.ofNat 45 = '-' from rfl,show Char.ofNat 43 = '+' from rfl,afterSign,
      call_parser_read_number]
    split_ifs <;> first | rfl | apply bindMap
  · intro k
    simp only [Blank,method_len,equal_structural,Lexing.logical_or,Lexing.logical_and,
      show Char.ofNat 32 = ' ' from rfl, show Char.ofNat 9 = '\t' from rfl]
    congr 1

inductive BadNumber (cs : Text) (i : Nat) : Prop where
  | missing : Gap cs i cs.length → BadNumber cs i
  | invalid {j k} : Gap cs i j → j < cs.length → afterSign cs j ≤ k →
    (∀ n, afterSign cs j ≤ n → n < k → Lexing.Numeric cs (afterSign cs j) n) →
    ¬Lexing.Numeric cs (afterSign cs j) k →
    Lexing.Decimal.parse (String.ofList (slice_between cs (afterSign cs j) k)) = .error () →
    BadNumber cs i

theorem rejected {cs : Text} {i : Nat} (h : BadNumber cs i) :
    call_read_coefficient cs i = none := by
  cases h with
  | missing gap => rw [coefficient _ _ _ gap]; simp
  | invalid gap lt ge chars stop fail =>
    rw [coefficient _ _ _ gap, ite_eq_right (Nat.ne_of_lt lt),
      Lexing.scanned _ _ _ ge chars stop,fail]
    rfl

theorem accepted {cs : Text} {i j k : Nat} {v : ℝ}
    (gap : Gap cs i j) (lt : j < cs.length) (lit : Lexing.Literal cs (afterSign cs j) k v) :
    call_read_coefficient cs i = some (if index cs j = '-' then -v else v,k) := by
  rw [coefficient _ _ _ gap, ite_eq_right (Nat.ne_of_lt lt),Lexing.number _ _ _ _ lit]
  rfl


def WordChar (cs : Text) (k : Nat) :=
  k < cs.length ∧ ¬call_is_rel_separator (index cs k)

structure Word (cs : Text) (i j : Nat) : Prop where
  range : i < j
  chars : ∀ k, i ≤ k → k < j → WordChar cs k
  stop : ¬WordChar cs j
  nondigit : (index cs i).isDigit ≠ true
  notDot : index cs i ≠ '.'
  notSign : index cs i ≠ '-'

omit [Lexing.Decimal] in
private theorem word_end (cs : Text) (i j : Nat) (w : Word cs i j) (ts : Tokens)
    (step : Next) (rule : ∀ k, step (ts,k) =
      if WordChar cs k then some (.yield (ts,k+1)) else some (.done (ts,k))) :
    whileOption step (ts,i) = some (ts,j) := by
  apply Run.value
  suffices h : ∀ k, i ≤ k → k ≤ j → Run step (ts,k) (some (ts,j)) from
    h i le_rfl w.range.le
  intro k lo hi
  induction hi using Nat.decreasingInduction with
  | self => exact .stop (by rw [rule,ite_eq_right w.stop])
  | of_succ k hi ih =>
    exact .next (by rw [rule,ite_eq_left (w.chars k lo hi)]) (ih (by omega))

def refName (cs : Text) (i j : Nat) :=
  method_trim (String.ofList (slice_between cs i j))
def unary (ts : Tokens) : Prop :=
  ts = [] ∨ match ts.getLast? with
    | some (.op _) | some .left => True
    | _ => False

inductive Power (cs : Text) (i : Nat) : Nat → Prop where
  | caret : cs[i]? = some '^' → Power cs i (i+1)
  | stars : cs[i]? = some '*' → cs[i+1]? = some '*' → Power cs i (i+2)

def NumberStart (cs : Text) (i : Nat) (ts : Tokens) :=
  i < cs.length ∧ ((index cs i).isDigit = true ∨ index cs i = '.' ∨
    index cs i = '-' ∧ unary ts)

/-- Valid prefixes partition the input into complete tokens. In particular
a power consumes its exponent before evaluation can use the operator. -/
inductive Piece (cs : Text) (ts : Tokens) (i : Nat) : Option State → Prop where
  | space : Blank cs i → Piece cs ts i (some (ts,i+1))
  | left : cs[i]? = some '(' → Piece cs ts i (some (ts ++ [.left],i+1))
  | right : cs[i]? = some ')' → Piece cs ts i (some (ts ++ [.right],i+1))
  | div : cs[i]? = some '/' → Piece cs ts i (some (ts ++ [.op .div],i+1))
  | mul : cs[i]? = some '*' → cs[i+1]? ≠ some '*' → Piece cs ts i (some (ts ++ [.op .mul],i+1))
  | dash : cs[i]? = some '-' → ¬unary ts → Piece cs ts i (some (ts ++ [.op .mul],i+1))
  | pow {j} : Power cs i j → Piece cs ts i
      ((call_read_coefficient cs j).map fun p => (ts ++ [.op .pow,.num p.1],p.2))
  | number : NumberStart cs i ts → Piece cs ts i
      ((call_read_coefficient cs i).map fun p => (ts ++ [.num p.1],p.2))
  | word {j} : Word cs i j → Piece cs ts i
      (some (if refName cs i j = "" then ts else ts ++ [.name (refName cs i j)],j))

inductive Reachable (cs : Text) : Tokens → Nat → Prop where
  | start : Reachable cs [] 0
  | next {ts i us j} : Reachable cs ts i → Piece cs ts i (some (us,j)) → Reachable cs us j

omit [Lexing.Decimal] in
private theorem numeric_kind (cs : Text) (ts : Tokens) (i : Nat) (h : NumberStart cs i ts) :
    ¬call_is_rel_separator (index cs i) ∧
    ((index cs i).isDigit = true ∨ index cs i = '.' ∨ index cs i = '-') ∧
    (index cs i = '-' → unary ts) := by
  obtain ⟨_,h⟩ := h
  rw [separator_iff]
  generalize index cs i = c at *
  rcases h with d | rfl | ⟨rfl,u⟩
  · have no : ∀ a ∈ [' ','\t','*','/','^','(',')','-'], a.isDigit ≠ true := by decide
    have excluded := mt (no c) (not_not.mpr d)
    simp at excluded
    simp [excluded, d]
  · simp
  · simp [u]


inductive Outcome (cs : Text) : Option Tokens → Prop where
  | complete {ts} : Reachable cs ts cs.length → Outcome cs (some ts)
  | failure {ts i} : Reachable cs ts i → Piece cs ts i none → Outcome cs none

private theorem execute {cs : Text} (step : Next) {out} (scan : Outcome cs out)
    (stop : ∀ ts, step (ts,cs.length) = some (.done (ts,cs.length)))
    (action : ∀ ts i result, Piece cs ts i result →
      step (ts,i) = result.map ForInStep.yield) :
    whileOption step ([],0) = out.map (·,cs.length) := by
  have back {ts i} (path : Reachable cs ts i) (r : Option State) :
      Run step (ts,i) r → Run step ([],0) r := by
    induction path with
    | start => exact id
    | next _ h ih => exact fun last => ih (.next (action _ _ _ h) last)
  apply Run.value
  cases scan with
  | complete path => exact back path _ (.stop (stop _))
  | failure path h => exact back path _ (.fail (action _ _ _ h))

theorem tokens {cs : Text} {out} (scan : Outcome cs out) :
    call_tokenize_relation cs = out := by
  unfold call_tokenize_relation
  dsimp only [call_Vec_new]
  rw [execute _ scan]
  · cases out <;> rfl
  · intro ts; simp [method_len]
  intro ts i result h
  cases h with
  | space blank =>
    obtain ⟨lt,h|h⟩ := blank <;> simp only [method_len,lt,ite_true,h] <;> rfl
  | left h | right h | div h =>
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len,lt,ite_true,index,h,Option.getD_some]
    rfl
  | mul h next =>
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len,lt,ite_true,index,h,Option.getD_some,equal_structural,unequal_structural]
    by_cases more : i + 1 < cs.length
    · have neq : cs[i+1] ≠ '*' := by simpa [more] using next
      simp [more,neq]
    · have endPos : i + 1 = cs.length := by omega
      simp [endPos]
  | dash h neg =>
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    unfold unary at neg
    simp only [not_or] at neg
    simp only [method_len,lt,ite_true,index,h,Option.getD_some]
    simp [method_is_empty, show (default : Tokens) = [] from rfl,
      neg.1,method_last,neg.2,method_is_ascii_digit,variant_RelOp_Mul,call_RelToken_Op]
  | pow start =>
    cases start with
    | caret h =>
      have lt := (List.getElem?_eq_some_iff.mp h).choose
      simp only [method_len,lt,ite_true,index,h,Option.getD_some,equal_structural]
      cases call_read_coefficient cs (i+1) <;> simp [call_RelToken_Number,call_RelToken_Op,
        variant_RelOp_Pow]
    | stars h next =>
      have lt := (List.getElem?_eq_some_iff.mp h).choose
      have more := (List.getElem?_eq_some_iff.mp next).choose
      simp only [method_len,lt,ite_true,index,h,next,Option.getD_some,equal_structural,
        unequal_structural,Nat.ne_of_lt more,ite_false]
      cases call_read_coefficient cs (i+2) <;> simp [call_RelToken_Number,call_RelToken_Op,
        variant_RelOp_Pow]
  | number h =>
    obtain ⟨nonsep,valid,sign⟩ := numeric_kind _ _ _ h
    simp [separator_iff] at nonsep
    simp only [method_len,h.1,ite_true,method_is_ascii_digit,equal_structural,Lexing.logical_or,
      Lexing.logical_and,show Char.ofNat 46 = '.' from rfl,show Char.ofNat 45 = '-' from rfl,
      or_assoc,valid,method_is_empty, show (default : Tokens) = [] from rfl,method_last]
    have no : ¬((index cs i = '-' ∧ ts ≠ []) ∧ ¬match ts.getLast? with
        | some (.op _) | some .left => True | _ => False) := by
      exact fun ⟨⟨eq,ne⟩,op⟩ => op ((sign eq).resolve_left ne)
    simp only [no,ite_false]
    iterate 7 (split; next => simp_all only [not_true_eq_false,and_false,false_and])
    cases call_read_coefficient cs i <;> rfl
  | @word j w =>
    have ⟨lt,nonsep⟩ := w.chars i le_rfl w.range
    simp [separator_iff] at nonsep
    simp only [method_len,lt,ite_true,method_is_ascii_digit,w.nondigit,equal_structural,
      show Char.ofNat 46 = '.' from rfl,show Char.ofNat 45 = '-' from rfl,w.notDot,w.notSign,
      Bool.false_eq_true,ite_false]
    iterate 7 (split; next => simp_all only [not_true_eq_false,and_false,false_and])
    rw [word_end cs i _ w ts]
    · simp only [Option.bind_some,method_collect,method_iter,id_eq,method_is_empty,
        method_to_string,show (default : String) = "" from rfl,refName]
      by_cases empty : refName cs i j = "" <;> unfold refName at empty <;>
        simp [empty,call_RelToken_UnitRef]
    · intro k
      simp only [Lexing.logical_and,WordChar]
      congr 1


theorem checked {cs : Text} {out} (scan : Outcome cs out) :
    check cs = out.elim (.error .definition) Except.ok := by
  simp only [check, tokens scan,method_ok_or_else,call_Box_new,
    record_PintError_DefinitionSyntaxError_message,id_eq]

inductive Invalid (cs : Text) : Prop where
  | factor {ts i} : Reachable cs ts i → NumberStart cs i ts → BadNumber cs i → Invalid cs
  | power {ts i j} : Reachable cs ts i → Power cs i j → BadNumber cs j → Invalid cs

theorem error {cs : Text} (bad : Invalid cs) : check cs = .error .definition := by
  apply checked (out:=none)
  cases bad with
  | factor path h fail =>
    apply Outcome.failure path
    simpa only [rejected fail, Option.map_none] using Piece.number h
  | power path h fail =>
    apply Outcome.failure path
    simpa only [rejected fail, Option.map_none] using Piece.pow (ts:=_) h


def Malformed (s : String) : Prop := ¬Grouping.Balanced 0 s.toList ∨ Invalid s.toList

theorem word_valid {cs : Text} (w : Word cs 0 cs.length) : ¬Invalid cs := by
  intro invalid
  have ok := checked (.complete (.next .start (.word w)))
  rw [error invalid] at ok
  contradiction

theorem nonempty (s : String) (h : Malformed s) : s ≠ "" := by
  rintro rfl
  rcases h with bad|bad
  · exact bad (by simp [Grouping.Balanced])
  · have ok := checked (cs:=[]) (.complete .start)
    change Invalid [] at bad
    rw [error bad] at ok
    contradiction

omit [Lexing.Decimal] in
private theorem ordinary (s : String) (ne : 0 < s.toList.length)
    (first : (index s.toList 0).isDigit ≠ true ∧ index s.toList 0 ≠ '.' ∧ index s.toList 0 ≠ '-')
    (letters : ∀ c ∈ s.toList, c ∉ [' ','\t','*','/','^','(',')']) :
    Word s.toList 0 s.toList.length ∧ Grouping.Balanced 0 s.toList := by
  have avoided (c : Char) (h : c ∈ [' ','\t','*','/','^','(',')']) : c ∉ s.toList :=
    fun m => letters c m h
  have left := avoided '(' (by simp)
  have right := avoided ')' (by simp)
  refine ⟨⟨ne,?_,by simp [WordChar],first.1,first.2.1,first.2.2⟩,?_,?_⟩
  · intro i _ hi
    refine ⟨hi,?_⟩
    rw [separator_iff]
    exact letters _ (by simp [index,hi])
  · simp [List.count_eq_zero_of_not_mem left,List.count_eq_zero_of_not_mem right]
  · intro xs pre
    have none : ')' ∉ xs := fun mem => right (pre.subset mem)
    simp [List.count_eq_zero_of_not_mem none]

theorem not_special (s : String) (bad : Malformed s) : s ≠ "[]" ∧ s ≠ "dimensionless" := by
  have exclude (x : String) (h : Word x.toList 0 x.toList.length ∧ Grouping.Balanced 0 x.toList)
      (e : s = x) : False := by
    subst s
    exact bad.elim (fun f => f h.2) (word_valid h.1)
  exact ⟨exclude "[]" (ordinary _ (by decide) (by decide) (by decide)),
    exclude "dimensionless" (ordinary _ (by decide) (by decide) (by decide))⟩

end
end Pintrs.UnitLexing
