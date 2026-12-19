import Pintrs.Definitions

namespace Pintrs.Precedence
open Definitions RustFragment.Fold
open scoped Classical
noncomputable section
set_option maxHeartbeats 1000000

abbrev Tokens := List Token
abbrev Cursor := ℝ × Nat
abbrev Step := Cursor → Option (ForInStep Cursor)

/-- Only calls across a recursive edge consume depth. Both continuations
come from the Rust bodies. No parse beyond the depth limit can succeed. -/
@[instance_reducible] def layer (lex : Grammar) : Nat → Grammar
  | 0 => {lex with atom := fun _ _ => none, power := fun _ _ => none}
  | n+1 => {lex with atom := @atom (layer lex n), power := @power (layer lex n)}

theorem layer_atom (lex : Grammar) (n : Nat) :
    @Grammar.atom (layer lex (n+1)) = @atom (layer lex n) := rfl

theorem layer_power (lex : Grammar) (n : Nat) :
    @Grammar.power (layer lex (n+1)) = @power (layer lex n) := rfl

def EndSum (t : Option Token) : Prop := t = none ∨ t = some .right
def EndProduct (t : Option Token) : Prop := EndSum t ∨ t = some (.op '+') ∨ t = some (.op '-')
def EndPower (t : Option Token) : Prop := EndProduct t ∨ t = some (.op '*') ∨ t = some (.op '/')

structure Actions (step : Step) (ts : Tokens) (sub : Parse) (a b : Char)
    (left right : ℝ → ℝ → ℝ) (stop : Option Token → Prop) : Prop where
  done : ∀ x i, stop ts[i]? → step (x,i) = some (.done (x,i))
  first : ∀ x i y j, ts[i]? = some (.op a) → sub ts (i+1) = some (y,j) →
    step (x,i) = some (.yield (left x y,j))
  second : ∀ x i y j, ts[i]? = some (.op b) → sub ts (i+1) = some (y,j) →
    step (x,i) = some (.yield (right x y,j))

abbrev Multiplication (g : Grammar) (ts : Tokens) (step : Step) :=
  Actions step ts g.power '*' '/' (· * ·) (· / ·) EndProduct
abbrev Addition (g : Grammar) (ts : Tokens) (step : Step) :=
  Actions step ts (@call_eval_multiplicative g) '+' '-' (· + ·) (· - ·) EndSum

def Tail (spec : Step → Prop) (x : ℝ) (i : Nat) (y : ℝ) (j : Nat) :=
  ∀ step, spec step → Run step (x,i) (some (y,j))

private theorem run_tail (spec : Step → Prop) (x : ℝ) (i : Nat) (y : ℝ) (j : Nat)
    (rest : Tail spec x i y j) (step : Step) (h : spec step) :
    (whileOption step (x,i)).bind (fun v => some (v.1,v.2)) = some (y,j) := by
  rw [(rest step h).value]
  rfl

theorem product (g : Grammar) (ts : Tokens) (start i j : Nat) (x y : ℝ)
    (first : g.power ts start = some (x,i)) (rest : Tail (Multiplication g ts) x i y j) :
    @call_eval_multiplicative g ts start = some (y,j) := by
  simp only [call_eval_multiplicative, call_eval_power, first, Option.bind_some, call_Some]
  apply run_tail _ _ _ _ _ rest
  constructor
  · intro v n h
    rcases h with (h|h)|h|h
    · simp [method_len, List.getElem?_eq_none_iff.mp h]
    all_goals
      have lt := (List.getElem?_eq_some_iff.mp h).choose
      simp only [method_len, lt, ite_true, index, h, Option.getD_some] <;> rfl
  · intro v n z k h read
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len, lt, ite_true, index, h, Option.getD_some, read, Option.bind_some]
  · intro v n z k h read
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len, lt, ite_true, index, h, Option.getD_some, read, Option.bind_some]

theorem sum (g : Grammar) (ts : Tokens) (start i j : Nat) (x y : ℝ)
    (first : @call_eval_multiplicative g ts start = some (x,i))
    (rest : Tail (Addition g ts) x i y j) :
    @call_eval_additive g ts start = some (y,j) := by
  simp only [call_eval_additive, first, Option.bind_some, call_Some]
  apply run_tail _ _ _ _ _ rest
  constructor
  · intro v n h
    rcases h with h|h
    · simp [method_len, List.getElem?_eq_none_iff.mp h]
    · have lt := (List.getElem?_eq_some_iff.mp h).choose
      simp only [method_len, lt, ite_true, index, h, Option.getD_some]
  · intro v n z k h read
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len, lt, ite_true, index, h, Option.getD_some, read, Option.bind_some]
  · intro v n z k h read
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len, lt, ite_true, index, h, Option.getD_some, read, Option.bind_some]

inductive Level where
  | atom | power | product | sum
  | factors (acc : ℝ)
  | terms (acc : ℝ)

/-- Derivations specify the value of a span [i,j) and its required call depth.
Subtraction and division use the accumulated value on the left. An exponent
is a power in its own right. Decimal input is interpreted in the reals. -/
inductive Derives (ts : Tokens) : Level → Nat → Nat → ℝ → Nat → Prop where
  | number : ts[i]? = some (.num x) → Derives ts .atom 1 i x (i+1)
  | negative : ts[i]? = some (.op '-') → Derives ts .atom n (i+1) x j →
      Derives ts .atom (n+1) i (-x) j
  | group : ts[i]? = some .left → Derives ts .sum n (i+1) x j → ts[j]? = some .right →
      Derives ts .atom (n+1) i x (j+1)
  | plain : Derives ts .atom n i x j → EndPower ts[j]? → Derives ts .power (n+1) i x j
  | raised : Derives ts .atom n i x j → ts[j]? = some (.op '^') →
      Derives ts .power m (j+1) y k → 0 < x →
      Derives ts .power (max n m + 1) i (x^y) k
  | factor : Derives ts .power n i x j → Derives ts (.factors x) m j y k →
      Derives ts .product (max n m) i y k
  | times : ts[i]? = some (.op '*') → Derives ts .power n (i+1) y j →
      Derives ts (.factors (x*y)) m j z k → Derives ts (.factors x) (max n m) i z k
  | divide : ts[i]? = some (.op '/') → Derives ts .power n (i+1) y j → y ≠ 0 →
      Derives ts (.factors (x/y)) m j z k → Derives ts (.factors x) (max n m) i z k
  | endProduct : EndProduct ts[i]? → Derives ts (.factors x) 0 i x i
  | term : Derives ts .product n i x j → Derives ts (.terms x) m j y k →
      Derives ts .sum (max n m) i y k
  | plus : ts[i]? = some (.op '+') → Derives ts .product n (i+1) y j →
      Derives ts (.terms (x+y)) m j z k → Derives ts (.terms x) (max n m) i z k
  | minus : ts[i]? = some (.op '-') → Derives ts .product n (i+1) y j →
      Derives ts (.terms (x-y)) m j z k → Derives ts (.terms x) (max n m) i z k
  | endSum : EndSum ts[i]? → Derives ts (.terms x) 0 i x i

def Recognizes (g : Grammar) (ts : Tokens) (level : Level) (i : Nat) (x : ℝ) (j : Nat) :=
  match level with
  | .atom => g.atom ts i = some (x,j)
  | .power => g.power ts i = some (x,j)
  | .product => @call_eval_multiplicative g ts i = some (x,j)
  | .sum => @call_eval_additive g ts i = some (x,j)
  | .factors a => Tail (Multiplication g ts) a i x j
  | .terms a => Tail (Addition g ts) a i x j

theorem recognizes (lex : Grammar) {ts : Tokens} {l n i x j} (h : Derives ts l n i x j) :
    ∀ d ≥ n, Recognizes (layer lex d) ts l i x j := by
  induction h with
  | number v =>
    intro d enough
    cases d with
    | zero => omega
    | succ d =>
      have lt := (List.getElem?_eq_some_iff.mp v).choose
      simp only [Recognizes, layer_atom, atom, method_len, not_le.mpr lt, ite_false, index,
        v, Option.getD_some, deref, id_eq, call_Some]
  | negative op _ ih =>
    intro d enough
    cases d with
    | zero => omega
    | succ d =>
      have lt := (List.getElem?_eq_some_iff.mp op).choose
      have value := ih d (by omega)
      simp only [Recognizes] at value
      simp only [Recognizes, layer_atom, atom, method_len, not_le.mpr lt, ite_false, index,
        op, Option.getD_some, deref, id_eq, unequal_structural, ne_eq, not_true,
        ite_false, call_eval_atom, value, Option.bind_some, call_Some]
  | group op _ cl ih =>
    intro d enough
    cases d with
    | zero => omega
    | succ d =>
      simpa only [cl, ite_true] using! @balanced (layer lex d) ts _ _ _ op (ih d (by omega))
  | plain _ stop ih =>
    intro d enough
    cases d with
    | zero => omega
    | succ d =>
      have value := ih d (by omega)
      simp only [Recognizes] at value
      rcases stop with ((h|h)|h|h)|h|h <;>
        simp only [Recognizes, layer_power, power, call_eval_atom, value, Option.bind_some, method_get, h] <;>
        rfl
  | raised _ op _ _ ih jh =>
    intro d enough
    cases d with
    | zero => omega
    | succ d =>
      have value := jh d (by omega)
      simp only [Recognizes] at value
      have result := @exponent (layer lex d) ts _ _ _ (ih d (by omega)) op
      rw [value] at result
      exact result
  | factor _ _ ih jh =>
    intro d enough
    exact product (layer lex d) ts _ _ _ _ _ (ih d (le_trans (le_max_left _ _) enough))
      (jh d (le_trans (le_max_right _ _) enough))
  | term _ _ ih jh =>
    intro d enough
    exact sum (layer lex d) ts _ _ _ _ _ (ih d (le_trans (le_max_left _ _) enough))
      (jh d (le_trans (le_max_right _ _) enough))
  | times op _ _ ih jh | plus op _ _ ih jh =>
    intro d enough step act
    exact .next (act.first _ _ _ _ op (ih d (le_trans (le_max_left _ _) enough)))
      (jh d (le_trans (le_max_right _ _) enough) step act)
  | divide op _ _ _ ih jh | minus op _ _ ih jh =>
    intro d enough step act
    exact .next (act.second _ _ _ _ op (ih d (le_trans (le_max_left _ _) enough)))
      (jh d (le_trans (le_max_right _ _) enough) step act)
  | endProduct stop | endSum stop =>
    intro _ _ step act
    exact .stop (act.done _ _ stop)

theorem expression (lex : Grammar) (s : String) (ts : Tokens) (v : ℝ) (n : Nat)
    (tokens : lex.tokenize s = some ts) (tree : Derives ts .sum n 0 v ts.length)
    (d : Nat) (enough : d ≥ n) :
    @call_eval_expression (layer lex d) s = some v := by
  apply (@complete (layer lex d) s v).mpr
  exact ⟨ts,by cases d <;> exact tokens,recognizes lex tree d enough⟩

end
end Pintrs.Precedence
