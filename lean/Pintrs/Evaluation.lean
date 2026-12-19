import Pintrs.ScannerTotal
import Pintrs.Resolution
import Pintrs.Containers

namespace Pintrs.Evaluation
open scoped Classical
open UnitLexing RustFragment.Fold
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 2500000
set_option maxRecDepth 8192

abbrev Scalar := ℝ
abbrev Eval := Except (Option Error)
abbrev diverged : Option Error := none
abbrev Input := ℝ × Units
abbrev Value := ℝ × Units × Units
structure Context where
  table : Resolution.Table
  units : Tokens → Eval Input
  relation : Tokens → Eval Value

local instance : Inhabited Token := ⟨.left⟩
export Definitions (index method_len method_ends_with)
abbrev deref {α : Type} := @id α
abbrev method_clone := @id String
abbrev method_starts_with (s : String) (c : Char) := s.toList.head? = some c
abbrev method_resolve_to_canonical (ctx : Context) (s : String) :=
  (Resolution.canonical ctx.table s).mapError some
abbrev method_resolve_unit_ref (ctx : Context) (s : String) :=
  (Resolution.resolve ctx.table s).mapError some
abbrev method_eval_unit_product := Context.units
abbrev call_Box_new (e : Error) : Option Error := some e
export Grouping (record_PintError_DefinitionSyntaxError_message)
export Definitions (method_to_string)
abbrev method_eval_relation_tokens := Context.relation
abbrev method_add := Units.add
abbrev method_pow := Units.pow
abbrev method_powf := Real.rpow
abbrev call_UnitsContainer_new := Units.call_Self_new
abbrev call_UnitsContainer_from_single := Units.singleton
abbrev slice_between (ts : Tokens) (i j : Nat) := (ts.drop i).take (j-i)
@[match_pattern] abbrev variant_RelOp_Div := Op.div
@[match_pattern] abbrev variant_RelOp_Mul := Op.mul
@[match_pattern] abbrev variant_RelOp_Pow := Op.pow
@[match_pattern] abbrev variant_RelToken_Number := Token.num
@[match_pattern] abbrev variant_RelToken_UnitRef := Token.name
export UnitLexing (variant_RelToken_LParen variant_RelToken_RParen variant_RelToken_Op)

abbrev slice_from (ts : Tokens) (i : Nat) := ts.drop i
def call_power_after : Tokens → Nat → ℝ × Nat :=
  rustFoldFromFile% "../../src/registry.rs" "power_after" using Evaluation
def call_closing_position : Tokens → Nat → Nat :=
  rustFoldFromFile% "../../src/registry.rs" "closing_position" using Evaluation

def call_number_step : Tokens → Nat → ℝ → Op → ℝ → ℝ × Nat :=
  rustFoldFromFile% "../../src/registry.rs" "number_step" using Evaluation
def unitEval : Context → Tokens → Eval Input :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::eval_unit_product" using Evaluation
def unitTarget : Context → Tokens → Eval Units :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::eval_unit_expr_tokens" using Evaluation
def relationEval : Context → Tokens → Eval Value :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::eval_relation_tokens" using Evaluation



inductive Suffix (ts : Tokens) (i : Nat) : ℝ → Nat → Prop where
  | plain (h : ts[i+1]? ≠ some (.op .pow)) : Suffix ts i 1 i
  | raised {p} : ts[i+1]? = some (.op .pow) → ts[i+2]? = some (.num p) → Suffix ts i p (i+2)

theorem power {ts i p j} (h : Suffix ts i p j) : call_power_after ts i = (p,j) := by
  cases h with
  | plain no =>
    by_cases more : i + 2 < ts.length
    · have lt : i + 1 < ts.length := by omega
      simp only [call_power_after,method_len,more,ite_true,index]
      cases atNext : ts[i+1]? with
      | none => rfl
      | some v =>
        cases v with
        | op op => cases op <;> first | rfl | contradiction
        | _ => rfl
    · simp [call_power_after,method_len,more]
  | raised op num =>
    have lt := (List.getElem?_eq_some_iff.mp num).choose
    simp only [call_power_after,method_len,lt,ite_true,index,op,num]
    rfl

/-- A closing delimiter is the first point where the nesting depth
returns to zero. The last index is measured relative to this suffix. -/
inductive Close : Nat → Tokens → Nat → Prop where
  | here {xs} : Close 1 (.right :: xs) 0
  | openMore {d xs j} : Close (d+2) xs j → Close (d+1) (.left :: xs) (j+1)
  | closeOne {d xs j} : Close (d+1) xs j → Close (d+2) (.right :: xs) (j+1)
  | other {d x xs j} : x ≠ .left → x ≠ .right → Close (d+1) xs j → Close (d+1) (x::xs) (j+1)

private theorem depth (step : Nat × Nat → Token → ForInStep (Nat × Nat))
    (stop : ∀ i, step (1,i) .right = .done (0,i))
    (enter : ∀ d i, step (d+1,i) .left = .yield (d+2,i+1))
    (leave : ∀ d i, step (d+2,i) .right = .yield (d+1,i+1))
    (keep : ∀ d i t, t ≠ .left → t ≠ .right → step (d+1,i) t = .yield (d+1,i+1))
    {d ts j} (h : Close d ts j) (i : Nat) :
    foldUntil step (d,i) ts = (0,i+j) := by
  induction h generalizing i with
  | here => simp [foldUntil,stop]
  | openMore _ ih => simp [foldUntil,enter,ih,Nat.add_right_comm,Nat.add_assoc]
  | closeOne _ ih => simp [foldUntil,leave,ih,Nat.add_right_comm,Nat.add_assoc]
  | other a b _ ih => simp [foldUntil,keep _ _ _ a b,ih,Nat.add_right_comm,Nat.add_assoc]

theorem closing {ts : Tokens} {i j : Nat} (h : Close 1 (ts.drop i) j) :
    call_closing_position ts i = i+j := by
  unfold call_closing_position
  dsimp only [slice_from]
  rw [depth _ _ _ _ _ h]
  · intro; rfl
  · intros; rfl
  · intros; rfl
  · intro d pos t a b; cases t <;> first | rfl | contradiction


abbrev U := ℝ × Units × Op × Nat
abbrev pack (u : Input) (o : Op) (i : Nat) : U := (u.1,u.2,o,i)
abbrev R := ℝ × Units × Units × Op × Nat
abbrev Next (α : Type) := α → Eval (ForInStep α)
abbrev put (v : Value) (o : Op) (i : Nat) : R := (v.1,v.2.1,v.2.2,o,i)

def Goes {α : Type} (step : Next α) (a b : α) : Prop :=
  ∀ out, ResultRun step b out → ResultRun step a out

theorem Goes.refl {α} {step : Next α} {a} : Goes step a a := fun _ h => h
theorem Goes.next {α} {step : Next α} {a b} (h : step a = .ok (.yield b)) :
    Goes step a b := fun _ run => .next h run
theorem Goes.trans {α} {step : Next α} {a b c}
    (h : Goes step a b) (k : Goes step b c) : Goes step a c := fun _ run => h _ (k _ run)

def op (divide : Bool) : Op := if divide then .div else .mul
def scale (divide : Bool) (x y : ℝ) : ℝ := if divide then x / y else x * y
def applyUnits (divide : Bool) (x y : Units) : Units := if divide then x / y else x * y
def accumulate (divide : Bool) (x y : Value) (p : ℝ) : Value :=
  (scale divide x.1 (y.1 ^ p), applyUnits divide x.2.1 (y.2.1.pow p),
    applyUnits divide x.2.2 (y.2.2.pow p))

def unitGroup (d : Bool) (x y : Input) (p : ℝ) : Input :=
  (scale d x.1 (y.1 ^ p), applyUnits d x.2 (y.2.pow p))

theorem step {ts i p j} (suffix : Suffix ts i p j) (d : Bool) (f n : ℝ) :
    call_number_step ts i n (op d) f = (scale d f (n ^ p),j) := by
  simp only [call_number_step,power suffix,equal_structural]
  cases suffix <;> cases d <;> simp [op,scale,method_powf]

def Dimension (s : String) : Prop := s.toList.head? = some '[' ∧ s.toList.getLast? = some ']'

/-- Transition facts for both Rust loops, parameterized over their actual steps. -/
structure Rules (c : Context) (ts : Tokens) (a : Next U) (b : Next R) : Prop where
  stopU : ∀ u o, a (pack u o ts.length) = .ok (.done (pack u o ts.length))
  stopR : ∀ x o, b (put x o ts.length) = .ok (.done (put x o ts.length))
  opU : ∀ u o i k, ts[i]? = some (.op k) → a (pack u o i) = .ok (.yield (pack u k (i+1)))
  opR : ∀ x o i k, ts[i]? = some (.op k) → b (put x o i) = .ok (.yield (put x k (i+1)))
  numU : ∀ u d i n p j, ts[i]? = some (.num n) → Suffix ts i p j →
    a (pack u (op d) i) = .ok (.yield (pack (scale d u.1 (n ^ p),u.2) (op d) (j+1)))
  numR : ∀ x d i n p j, ts[i]? = some (.num n) → Suffix ts i p j →
    b (put x (op d) i) = .ok (.yield
      (put (scale d x.1 (n ^ p),x.2) (op d) (j+1)))
  nameU : ∀ u d i s k p j, ts[i]? = some (.name s) →
    Resolution.canonical c.table s = .ok k → Suffix ts i p j →
    a (pack u (op d) i) =
      .ok (.yield (pack (u.1,u.2.add k (if d then -p else p)) (op d) (j+1)))
  nameR : ∀ x d i s v p j, ts[i]? = some (.name s) → ¬Dimension s →
    Resolution.resolve c.table s = .ok v → Suffix ts i p j →
    b (put x (op d) i) = .ok (.yield (put (accumulate d x v p) (op d) (j+1)))
  groupU : ∀ u d i len v p j, ts[i]? = some .left → Close 1 (ts.drop (i+1)) len →
    c.units (slice_between ts (i+1) (i+1+len)) = .ok v → Suffix ts (i+1+len) p j →
    a (pack u (op d) i) = .ok (.yield (pack (unitGroup d u v p) (op d) (j+1)))
  groupR : ∀ x d i len v p j, ts[i]? = some .left → Close 1 (ts.drop (i+1)) len →
    c.relation (slice_between ts (i+1) (i+1+len)) = .ok v → Suffix ts (i+1+len) p j →
    b (put x (op d) i) = .ok (.yield (put (accumulate d x v p) (op d) (j+1)))

def Runs (a : Next U) (b : Next R) (u : Input) (x : Value) (o o' : Op) (i : Nat) : Prop :=
  Goes a (1,⟨[]⟩,.mul,0) (pack u o i) ∧
  Goes b (1,⟨[]⟩,⟨[]⟩,.mul,0) (put x o' i)

theorem realize (c : Context) (ts : Tokens) (f : ℝ) (P : Units → Value → Prop)
    (build : ∀ a b, Rules c ts a b →
      ∃ u x o o', Runs a b (f,u) x o o' ts.length ∧ P u x) :
    ∃ u x, unitEval c ts = .ok (f,u) ∧ relationEval c ts = .ok x ∧ P u x := by
  have loop (a : Next U) (b : Next R) (rules : Rules c ts a b) :
      ∃ u x, Except.bind (whileResult diverged a (1,⟨[]⟩,.mul,0)) (fun s => .ok (s.1,s.2.1)) = .ok (f,u) ∧
        Except.bind (whileResult diverged b (1,⟨[]⟩,⟨[]⟩,.mul,0))
          (fun s => .ok (s.1,s.2.1,s.2.2.1)) = .ok x ∧ P u x := by
    obtain ⟨u,x,o,o',⟨ha,hb⟩,hp⟩ := build a b rules
    rw [(ha _ (.stop (rules.stopU _ _))).value, (hb _ (.stop (rules.stopR _ _))).value]
    exact ⟨u,x,rfl,rfl,hp⟩
  unfold unitEval relationEval
  dsimp only
  apply loop
  constructor
  · intro u o; simp [method_len,pack]
  · intro x o; simp [method_len,put]
  · intro u o i k h
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len,lt,ite_true,index,h,Option.getD_some]; rfl
  · intro x o i k h
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len,lt,ite_true,index,h,Option.getD_some]; rfl
  · intro u d i n p j h suffix
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len,lt,ite_true,index,h,Option.getD_some,deref,id_eq,step suffix]
  · intro x d i n p j h suffix
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len,lt,ite_true,index,h,Option.getD_some,deref,id_eq,step suffix]
  · intro u d i s k p j h canonical suffix
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len,lt,ite_true,index,h,Option.getD_some,power suffix,
      method_resolve_to_canonical,canonical]
    cases d <;> rfl
  · intro x d i s v p j h notDim resolved suffix
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len,lt,ite_true,index,h,Option.getD_some,power suffix,Lexing.logical_and,
      method_starts_with,Definitions.method_ends_with,show Char.ofNat 91 = '[' from rfl,
      show Char.ofNat 93 = ']' from rfl,show ¬(_ ∧ _) from notDim,ite_false,
      method_resolve_unit_ref,resolved]
    cases d <;> rfl
  · intro u d i len v p j h close nested suffix
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len,lt,ite_true,index,h,Option.getD_some,closing close,power suffix,
      method_eval_unit_product,nested,Except.bind,unequal_structural]
    by_cases one : v.1 = 1
    · cases d <;> simp [op,pack,unitGroup,scale,applyUnits,one,method_pow]
    · cases d <;> simp [op,pack,unitGroup,scale,applyUnits,one,method_pow,method_powf]
  · intro x d i len v p j h close nested suffix
    have lt := (List.getElem?_eq_some_iff.mp h).choose
    simp only [method_len,lt,ite_true,index,h,Option.getD_some,closing close,power suffix,
      method_eval_relation_tokens,nested]
    cases d <;> rfl

theorem target (c : Context) (ts : Tokens) {f : ℝ} {u : Units}
    (h : unitEval c ts = .ok (f,u)) :
    unitTarget {c with units := unitEval c} ts =
      if f = 1 then .ok u else .error (some .definition) := by
  simp only [unitTarget,method_eval_unit_product,h,Except.bind,unequal_structural]
  split <;> simp_all [call_Box_new,record_PintError_DefinitionSyntaxError_message]

end
end Pintrs.Evaluation
