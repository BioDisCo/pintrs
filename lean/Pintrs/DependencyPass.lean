import Pintrs.Loading
namespace Pintrs.DependencyPass
open RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000
abbrev Input := List Loading.Declaration
abbrev State := Registration.State
variable [Loading.Relations]
abbrev call_Vec_new : Input := []
abbrev method_is_empty (xs : Input) := xs = []
abbrev method_len := @List.length Loading.Declaration
abbrev method_try_add_unit := Loading.addUnit
abbrev method_is_err (r : Result Unit) := ∃ e, r = .error e

def method_resolve_pass : State → Input → Input × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::resolve_pass" using DependencyPass
def solve : State → Input → Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::resolve_all" using DependencyPass

inductive Pass : State → Input → Input → State → Prop where
  | nil {s} : Pass s [] [] s
  | accepted {s d t ds pending u} : Loading.addUnit s d = (.ok (),t) →
      Pass t ds pending u → Pass s (d::ds) pending u
  | blocked {s d e ds pending u} : Loading.addUnit s d = (.error e,s) →
      Pass s ds pending u → Pass s (d::ds) (d::pending) u

theorem atomic (s : State) (d : Loading.Declaration) (e : Error) (t : State)
    (err : Loading.addUnit s d = (.error e,t)) : s = t := by
  simp only [Loading.addUnit] at err
  split at err
  · simp at err
  · split at err
    · simp at err
    · unfold bindStateResult at err
      split at err <;> simp_all

theorem pass (s : State) (xs : Input) :
    Pass s xs (method_resolve_pass s xs).1 (method_resolve_pass s xs).2 := by
  have invariant (step : State × Input → Loading.Declaration → State × Input)
      (rule : ∀ s acc d, step (s,acc) d =
        match Loading.addUnit s d with
        | (.ok (),t) => (t,acc)
        | (.error _,t) => (t,acc ++ [d])) (xs : Input) (s : State) (acc : Input) :
      ∃ ys u, Pass s xs ys u ∧ xs.foldl step (s,acc) = (u,acc ++ ys) := by
    induction xs generalizing s acc with
    | nil => exact ⟨[],s,.nil,by simp⟩
    | cons d ds ih =>
      rw [List.foldl_cons,rule]
      rcases h : Loading.addUnit s d with ⟨_|⟨⟩,t⟩
      · have := atomic _ _ _ _ h
        subst t
        obtain ⟨ys,u,run,final⟩ := ih s (acc ++ [d])
        exact ⟨d::ys,u,.blocked h run,by simpa using final⟩
      · obtain ⟨ys,u,run,final⟩ := ih t acc
        exact ⟨ys,u,.accepted h run,final⟩
  have endRun (step : State × Input → Loading.Declaration → State × Input)
      (rule : ∀ s acc d, step (s,acc) d =
        match Loading.addUnit s d with
        | (.ok (),t) => (t,acc)
        | (.error _,t) => (t,acc ++ [d])) :
      Pass s xs (xs.foldl step (s,[])).2 (xs.foldl step (s,[])).1 := by
    obtain ⟨ys,u,run,final⟩ := invariant step rule xs s []
    rw [final]; exact run
  unfold method_resolve_pass
  dsimp only
  apply endRun
  intro t acc d
  simp only [method_try_add_unit,method_is_err]
  rcases Loading.addUnit t d with ⟨_|⟨⟩,u⟩ <;> simp

theorem Pass.progress {s t : State} {xs ys} (h : Pass s xs ys t) :
    ys.length < xs.length ∨
    (ys = xs ∧ t = s ∧ ∀ d ∈ xs, ∃ e, Loading.addUnit s d = (.error e,s)) := by
  induction h with
  | nil => simp
  | accepted _ _ ih =>
    left
    rcases ih with lt | ⟨rfl,_⟩ <;> simp
    omega
  | blocked err _ ih =>
    rcases ih with lt | ⟨rfl,rfl,all⟩
    · exact .inl (by simpa)
    · exact .inr ⟨rfl,rfl,by simp; exact ⟨⟨_,err⟩,all⟩⟩
/-- The budget is the maximum number of complete passes. A stalled
pass leaves the registry unchanged and every remaining declaration fails. -/
inductive Resolution : Nat → State → Input → State → Prop where
  | exhausted {s ds} : Resolution 0 s ds s
  | done {n s} : Resolution n s [] s
  | stalled {n s ds} : (∀ d ∈ ds, ∃ e, Loading.addUnit s d = (.error e,s)) →
      Resolution n s ds s
  | progress {s ds t pending u n} : Pass s ds pending t → pending.length < ds.length →
      Resolution n t pending u → Resolution (n+1) s ds u

theorem solved (s : State) (xs : Input) : Resolution xs.length s xs (solve s xs).2 := by
  have invariant (step : State × Input → Nat → ForInStep (State × Input))
      (rule : ∀ s xs i, step (s,xs) i =
        if xs = [] then .done (s,xs)
        else let p := method_resolve_pass s xs
             if p.1.length = xs.length then .done (p.2,xs) else .yield (p.2,p.1))
      (budget : List Nat) (s : State) (ds : Input) :
      Resolution budget.length s ds (foldUntil step (s,ds) budget).1 := by
    induction budget generalizing s ds with
    | nil => exact .exhausted
    | cons i rest ih =>
      rw [foldUntil,rule]
      by_cases empty : ds = []
      · subst ds; simp only [ite_true]; exact .done
      rw [ite_eq_right empty]
      have h := pass s ds
      rcases eq : method_resolve_pass s ds with ⟨pending,t⟩
      rw [eq] at h
      change Pass s ds pending t at h
      rcases h.progress with lt | ⟨rfl,rfl,blocked⟩
      · simp only [Nat.ne_of_lt lt,ite_false,List.length_cons]
        exact .progress h lt (ih t pending)
      · simp only [ite_true]
        exact .stalled blocked
  unfold solve
  dsimp only
  conv => arg 1; rw [← List.length_range (n:=xs.length)]
  apply invariant _ _ (List.range xs.length)
  intro t ys i
  simp only [method_is_empty,method_len,equal_structural]

/-- A trace ending in a fixed point. Each pass retries exactly its
predecessor's failures, in the original order. -/
inductive Fixed : State → Input → State → Prop where
  | stop {s ds} : (∀ d ∈ ds, ∃ e, Loading.addUnit s d = (.error e,s)) → Fixed s ds s
  | step {s ds t pending u} : Pass s ds pending t → pending.length < ds.length →
      Fixed t pending u → Fixed s ds u

theorem fixed_point (s : State) (xs : Input) :
    Fixed s xs (solve s xs).2 := by
  have sufficient {n s ds t} (run : Resolution n s ds t) (h : ds.length ≤ n) : Fixed s ds t := by
    induction run with
    | exhausted =>
      have nil := List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero h)
      exact .stop (by simp [nil])
    | done => exact .stop (by simp)
    | stalled blocked => exact .stop blocked
    | progress pass lt _ ih => exact .step pass lt (ih (by omega))
  exact sufficient (solved s xs) le_rfl

end
end Pintrs.DependencyPass
