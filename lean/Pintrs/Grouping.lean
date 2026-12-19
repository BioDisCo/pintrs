import Pintrs.Conversion

namespace Pintrs.Grouping
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

abbrev method_len := String.utf8ByteSize
abbrev method_chars := String.toList
abbrev call_Vec_with_capacity (_ : Nat) : List Char := []
abbrev method_to_string := @id String
abbrev call_Box_new := @id Error
abbrev record_PintError_DefinitionSyntaxError_message (_ : String) := Error.definition

def check : String → Result (List Char) :=
  rustFoldFromFile% "../../src/registry.rs" "checked_characters" using Grouping

/-- All opening delimiters must close, and every close requires a prior open.
The parameter counts unmatched openings preceding this suffix. -/
def Balanced (d : Nat) (xs : List Char) : Prop :=
  d + xs.count '(' = xs.count ')' ∧
  ∀ ys, ys <+: xs → ys.count ')' ≤ d + ys.count '('

private theorem prepend (c : Char) (xs : List Char) (d k : Nat)
    (h : k + [c].count ')' = d + [c].count '(') :
    Balanced d (c :: xs) ↔ Balanced k xs := by
  have one (ys : List Char) :
      (c::ys).count ')' ≤ d + (c::ys).count '(' ↔ ys.count ')' ≤ k + ys.count '(' := by
    simp only [List.count_cons, List.count_nil] at h ⊢
    omega
  unfold Balanced
  apply and_congr
  · simp only [List.count_cons, List.count_nil] at h ⊢
    omega
  constructor
  · intro all ys pre
    exact (one ys).mp (all (c::ys) (by simp [pre]))
  · intro all ys pre
    rcases List.prefix_cons_iff.mp pre with rfl | ⟨zs, rfl, p⟩
    · simp
    · exact (one zs).mpr (all zs p)

abbrev Acc := List Char × Nat

private theorem scan (step : Acc → Char → Result Acc) (finish : Acc → Result (List Char))
    (xs prev : List Char) (d : Nat)
    (stop : ∀ a n, finish (a,n) = if n = 0 then .ok a else .error .definition)
    (openStep : ∀ a n, step (a,n) '(' = .ok (a ++ ['('],n+1))
    (closeStep : ∀ a n, step (a,n+1) ')' = .ok (a ++ [')'],n))
    (bad : ∀ a, step (a,0) ')' = .error .definition)
    (other : ∀ a n c, c ≠ '(' → c ≠ ')' → step (a,n) c = .ok (a ++ [c],n)) :
    Except.bind (xs.foldlM step (prev,d)) finish =
      if Balanced d xs then .ok (prev ++ xs) else .error .definition := by
  induction xs generalizing prev d with
  | nil => simp [List.foldlM, pure, Except.pure, Except.bind, stop, Balanced]
  | cons c xs ih =>
    rw [List.foldlM_cons]
    by_cases op : c = '('
    · subst c
      rw [openStep, prepend '(' xs d (d+1) (by simp)]
      simpa using! ih (prev ++ ['(']) (d+1)
    by_cases cl : c = ')'
    · subst c
      cases d with
      | zero =>
        have no : ¬Balanced 0 (')'::xs) := by
          intro h
          have := h.2 [')'] (by simp)
          simp at this
        rw [bad, ite_eq_right no]
        rfl
      | succ d =>
        rw [closeStep, prepend ')' xs (d+1) d (by simp)]
        simpa using! ih (prev ++ [')']) d
    · rw [other _ _ c op cl, prepend c xs d d (by simp [op,cl])]
      simpa using! ih (prev ++ [c]) d

theorem correct (s : String) :
    check s = if Balanced 0 s.toList then .ok s.toList else .error .definition := by
  apply scan _ _ s.toList [] 0
  · intro a n
    by_cases hn : n = 0 <;> simp [hn, call_Box_new, record_PintError_DefinitionSyntaxError_message]
  · intro a n; simp
  · intro a n; simp
  · intro a; simp [call_Box_new, record_PintError_DefinitionSyntaxError_message]
  · intro a n c ho hc; simp [ho,hc]

end
end Pintrs.Grouping
