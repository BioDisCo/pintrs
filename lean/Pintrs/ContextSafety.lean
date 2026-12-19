import PyO3

namespace Pintrs.ContextSafety
open PyO3.Control RustFragment.Fold

inductive Key where
  | object (id : Nat)
  | name (text : String)
  | missing
  deriving DecidableEq

abbrev Table := String → Option Nat
abbrev Stack := List Key
abbrev field__active := @id Stack
abbrev set__active (_ : Stack) := @id Stack
abbrev call_list (l : Stack) : Except String Stack := .ok l
abbrev contains (k : Key) (xs : Stack) := k ∈ xs
abbrev call_KeyError := @id String
abbrev formatText : Key → String
  | .name s => s
  | .object i => toString i
  | .missing => "None"
abbrev appendText := String.append
abbrev call_isinstance (k : Key) (_ : Table) := match k with
  | .object _ => true
  | _ => false
abbrev method_get (r : Table) : Key → Key
  | .name s => ((r s).map Key.object).getD .missing
  | _ => .missing
abbrev isNone (k : Key) := k = .missing

def enable : Table → Stack → List Key → Except String Unit × Stack :=
  pythonStateFromFile% "../../python/pintrs/context.py" "ActiveContexts.enable@Context" using ContextSafety

variable (r : Table) (s : Stack) (xs : List Key)

/-- Any exceptional exit, including failure after partial validation. -/
theorem atomic (msg : String) (h : (enable r s xs).1 = .error msg) :
    (enable r s xs).2 = s := by
  unfold enable at *
  simp only [field__active, bindStateResult] at *
  split <;> simp_all

theorem unknown (n : String) (h : r n = none) :
    enable r s (.name n :: xs) = (.error ("Unknown context: " ++ n), s) := by
  simp [enable, bindStateResult, field__active, List.foldlM_cons, call_isinstance,
    method_get, h, isNone, call_KeyError, appendText, formatText, bind, Except.bind]
  rfl

def insertNew (s : Stack) (k : Key) := if k ∈ s then s else s ++ [k]

theorem object (n : Nat) :
    (enable r s (.object n :: xs)).1 = (enable r (insertNew s (.object n)) xs).1 ∧
    ((enable r s (.object n :: xs)).1 = .ok () →
      (enable r s (.object n :: xs)).2 = (enable r (insertNew s (.object n)) xs).2) := by
  by_cases h : Key.object n ∈ s <;>
    simp only [enable, bindStateResult, field__active, List.foldlM_cons,
      call_isinstance, contains, h,
      ite_true, ite_false, insertNew, bind, Except.bind]
  all_goals split <;> simp_all

theorem named (n : String) (id : Nat) (h : r n = some id) :
    enable r s (.name n :: xs) = enable r s (.object id :: xs) := by
  simp [enable, call_list, field__active, List.foldlM_cons, call_isinstance, method_get, h,
    isNone]

inductive Resolves (table : Table) : List Key → Stack → Prop
  | nil : Resolves table [] []
  | object : Resolves table requests ys → Resolves table (.object n :: requests) (.object n :: ys)
  | name : table k = some n → Resolves table requests ys →
      Resolves table (.name k :: requests) (.object n :: ys)

variable {r xs} {ys : Stack}

/-- Every validated prefix preserves the order of previous activations and
adds only the first occurrence of each new context, including aliases. -/
theorem batch (h : Resolves r xs ys) (tail : List Key) :
    (enable r s (xs ++ tail)).1 = (enable r (ys.foldl insertNew s) tail).1 ∧
    ((enable r s (xs ++ tail)).1 = .ok () →
      (enable r s (xs ++ tail)).2 = (enable r (ys.foldl insertNew s) tail).2) := by
  induction h generalizing s with
  | nil => exact ⟨rfl,fun _ => rfl⟩
  | @object requests _ n _ ih =>
    rw [List.cons_append,List.foldl_cons]
    have a := object r s (requests ++ tail) n
    have b := ih (insertNew s (.object n))
    exact ⟨a.1.trans b.1,fun ok => (a.2 ok).trans (b.2 (a.1.symm.trans ok))⟩
  | @name _ n requests _ found _ ih =>
    rw [List.cons_append, named _ _ _ _ _ found, List.foldl_cons]
    have a := object r s (requests ++ tail) n
    have b := ih (insertNew s (.object n))
    exact ⟨a.1.trans b.1,fun ok => (a.2 ok).trans (b.2 (a.1.symm.trans ok))⟩

theorem success (h : Resolves r xs ys) :
    enable r s xs = (.ok (), ys.foldl insertNew s) := by
  have b := batch s h []
  rw [List.append_nil] at b
  exact Prod.ext b.1 (b.2 b.1)

theorem rejected (h : Resolves r xs ys) {name : String} (bad : r name = none)
    (tail : List Key) :
    enable r s (xs ++ .name name :: tail) = (.error ("Unknown context: " ++ name),s) := by
  have a := (batch s h (.name name :: tail)).1
  rw [unknown _ _ _ _ bad] at a
  exact Prod.ext a (atomic _ _ _ _ a)

def scope : Code :=
  pythonControlFromFile% "../../python/pintrs/context.py" "ActiveContexts.__call__"

section
variable {S V : Type} {m : Machine S V} {start final : S}
  {out : Exit V} {xs : List Action}

def assignment (a : Action) (dst src : String) : Prop :=
  a.kind = .execute ∧ a.dest = dst ∧ a.rhs = src ∧ a.calls = []

/-- A generator retains its saved reference across the call and suspension.
The final store restores it even on failed entry or an injected exception. -/
theorem restored (current saved : S → Stack)
    (save : ∀ a e s r t, m a e s r t → assignment a "prev" "self._active" →
      finish a.kind r = .next ∧ saved t = current s)
    (frame : ∀ a e s r t, m a e s r t → a.dest ≠ "prev" → saved t = saved s)
    (reset : ∀ a e s r t, m a e s r t → assignment a "self._active" "prev" →
      finish a.kind r = .next ∧ current t = saved s)
    (run : Run m none scope start out final xs) : current final = current start := by
  unfold scope at run
  rcases run.sequence with ⟨first,abort⟩ | ⟨u,_,_,first,rest,_⟩
  · obtain ⟨_,step,exit,_⟩ := first.primitive
    exact False.elim (abort (exit.trans (save _ _ _ _ _ step ⟨rfl,rfl,rfl,rfl⟩).1))
  obtain ⟨_,step,_,_⟩ := first.primitive
  have old := (save _ _ _ _ _ step ⟨rfl,rfl,rfl,rfl⟩).2
  obtain ⟨_,v,_,_,_,body,cleanup,_,_⟩ := rest.finalized
  obtain ⟨_,store,_,_⟩ := cleanup.primitive
  rw [(reset _ _ _ _ _ store ⟨rfl,rfl,rfl,rfl⟩).2]
  refine body.preserves (fun a => a.dest != "prev") (by decide)
    (fun z => saved z = current start) ?_ old
  intro a ha e x r y effect eq
  exact (frame a e x r y effect (by simpa using ha)).trans eq
end

def permanent : Code :=
  pythonControlFromFile% "../../python/pintrs/__init__.py" "_ureg_enable_contexts"

section
variable {S α : Type} {m : Machine S String} {start final : S}
  {out : Exit String} {trace : List Action}

def lookup (a : Action) :=
  a.kind = .execute ∧ a.dest = "active" ∧ a.rhs = "_get_active_contexts()" ∧
  a.arguments = ["self"] ∧ a.targets = []

def activate (a : Action) :=
  a.kind = .execute ∧ a.rhs = "active.enable()" ∧ a.arguments = ["*names"] ∧
  a.targets = [] ∧ a.calls = ["active.enable"]

/-- The wrapper must not publish the current registry before the method
returns successfully. Looking up an empty cache can allocate a new object
without changing the observable active list. -/
theorem public_rejection (read : S → Stack) (current : S → α)
    (h : Resolves r xs ys) {name : String} (bad : r name = none) (tail : List Key)
    (get : ∀ a s z t, m a none s z t → lookup a →
      finish a.kind z = .next ∧ read t = read s ∧ current t = current s)
    (invoke : ∀ a s z t, m a none s z t → activate a →
      let answer := enable r (read s) (xs ++ .name name :: tail)
      read t = answer.2 ∧ current t = current s ∧
        finish a.kind z = match answer.1 with
          | .ok _ => .next
          | .error msg => .raised msg)
    (run : Run m none permanent start out final trace) :
    out = .raised ("Unknown context: " ++ name) ∧ read final = read start ∧
    current final = current start := by
  unfold permanent at run
  rcases run.sequence with ⟨first,abort⟩ | ⟨u,_,_,first,rest,_⟩
  · obtain ⟨_,step,exit,_⟩ := first.primitive
    exact False.elim (abort (exit.trans (get _ _ _ _ step ⟨rfl,rfl,rfl,rfl,rfl⟩).1))
  obtain ⟨_,step,_,_⟩ := first.primitive
  obtain ⟨_,cache,prior⟩ := get _ _ _ _ step ⟨rfl,rfl,rfl,rfl,rfl⟩
  rcases rest.sequence with ⟨call,_⟩ | ⟨_,_,_,call,_,_⟩
  · obtain ⟨_,effect,exit,_⟩ := call.primitive
    have result := invoke _ _ _ _ effect ⟨rfl,rfl,rfl,rfl,rfl⟩
    rw [rejected _ h bad] at result
    exact ⟨exit.trans result.2.2,result.1.trans cache,result.2.1.trans prior⟩
  · obtain ⟨_,effect,exit,_⟩ := call.primitive
    have result := invoke _ _ _ _ effect ⟨rfl,rfl,rfl,rfl,rfl⟩
    rw [rejected _ h bad] at result
    have impossible := exit.trans result.2.2
    contradiction
end

def temporary : Code :=
  pythonControlFromFile% "../../python/pintrs/__init__.py" "_ureg_context"

section
variable {S α V : Type} {m : Machine S V} {start final : S}
  {out : Exit V} {trace : List Action}

def untouched (a : Action) : Bool :=
  a.kind != .suspend && !a.targets.contains "_context_state.current" &&
    a.calls.all (fun fn =>
      ["_get_active_contexts","_ensure_registry_initialized","getattr","active"].contains fn)

private def readsLabel (name : String) : PyO3.Expression.Plan → Bool
  | .empty => false
  | .op label args => label == name || readsLabel name args
  | .call _ f args | .seq f args => readsLabel name f || readsLabel name args
  | _ => false

def remember (a : Action) : Prop :=
  a.kind = .execute ∧ a.dest = "prev_state" ∧ a.rhs = "getattr()" ∧
  a.arguments = ["_context_state","?","?"] ∧ a.calls = ["getattr"] ∧
  readsLabel "literal 'current'" a.inputs

private theorem before {a : Action} {c : Code} {e : Option V}
    (read : S → α)
    (frame : ∀ a e s z t, m a e s z t → untouched a → read t = read s)
    (safe : untouched a) (run : Run m e (.seq (.atom a) c) start out final trace) :
    read final = read start ∨
    ∃ u rest, read u = read start ∧ Run m e c u out final rest := by
  rcases run.sequence with ⟨step,_⟩ | ⟨u,_,_,step,rest,_⟩
  · obtain ⟨_,act,_,_⟩ := step.primitive
    exact .inl (frame _ _ _ _ _ act safe)
  · obtain ⟨_,act,_,_⟩ := step.primitive
    exact .inr ⟨_,_,frame _ _ _ _ _ act safe,rest⟩

private theorem manager {a : Action} {c : Code} {e : Option V}
    (run : Run m e (.managed c a) start out final trace) :
    ∃ u prior first z, Run m e c start prior u first ∧ m a (active e prior) u z final := by
  cases run with
  | managed body leave => exact ⟨_,_,_,_,body,leave⟩

/-- The outer Python context also restores the thread-local binding.
The active-list and thread-local invariants concern different storage.
Initialization and manager entry may fail before the binding is written. -/
theorem thread_local (current saved : S → α)
    (frame : ∀ a e s z t, m a e s z t → untouched a → current t = current s)
    (capture : ∀ a s z t, m a none s z t → remember a → finish a.kind z = .next →
      saved t = current s)
    (keep : ∀ a e s z t, m a e s z t → a.dest ≠ "prev_state" → saved t = saved s)
    (publish : ∀ a s z t, m a none s z t → a.kind = .execute →
      a.dest = "_context_state.current" → finish a.kind z ≠ .next → current t = current s)
    (reset : ∀ a e s z t, m a e s z t → assignment a "_context_state.current" "prev_state" →
      current t = saved s)
    (run : Run m none temporary start out final trace) : current final = current start := by
  unfold temporary at run
  rcases before current frame (by decide) run with done | ⟨a,_,first,next⟩
  · exact done
  rcases before current frame (by decide) next with done | ⟨b,_,second,save⟩
  · exact done.trans first
  have original := second.trans first
  rcases save.sequence with ⟨failed,_⟩ | ⟨c,_,_,remembered,enter,_⟩
  · obtain ⟨_,op,_,_⟩ := failed.primitive
    exact (frame _ _ _ _ _ op (by decide)).trans original
  obtain ⟨_,op,exit,_⟩ := remembered.primitive
  have old := (capture _ _ _ _ op ⟨rfl,rfl,rfl,rfl,rfl,by decide⟩ exit.symm).trans original
  have earlier := (frame _ _ _ _ _ op (by decide)).trans original
  rcases enter.sequence with ⟨failed,_⟩ | ⟨d,_,_,entered,managed,_⟩
  · obtain ⟨_,step,_,_⟩ := failed.primitive
    exact (frame _ _ _ _ _ step (by decide)).trans earlier
  obtain ⟨_,step,_,_⟩ := entered.primitive
  have available := (keep _ _ _ _ _ step (by decide)).trans old
  obtain ⟨_,_,_,_,inner,leave⟩ := manager managed
  rw [frame _ _ _ _ _ leave (by decide)]
  rcases inner.sequence with ⟨failed,abort⟩ | ⟨_,_,_,written,protectedRun,_⟩
  · obtain ⟨_,set,exit,_⟩ := failed.primitive
    exact (publish _ _ _ _ set rfl rfl (exit ▸ abort)).trans
      ((frame _ _ _ _ _ step (by decide)).trans earlier)
  obtain ⟨_,set,_,_⟩ := written.primitive
  obtain ⟨_,_,_,_,_,body,cleanup,_,_⟩ := protectedRun.finalized
  obtain ⟨_,resume,_,_⟩ := body.primitive
  obtain ⟨_,store,_,_⟩ := cleanup.primitive
  exact (reset _ _ _ _ _ store ⟨rfl,rfl,rfl,rfl⟩).trans
    ((keep _ _ _ _ _ resume (by decide)).trans
      ((keep _ _ _ _ _ set (by decide)).trans available))
end

end Pintrs.ContextSafety
