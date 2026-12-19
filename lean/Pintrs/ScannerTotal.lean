import Pintrs.UnitLexing

namespace Pintrs.UnitLexing
open scoped Classical
open Definitions
noncomputable section
set_option maxHeartbeats 1300000

private theorem stopAt (p : Nat → Prop) (i n : Nat) (bound : i ≤ n) (last : ¬p n) :
    ∃ j, i ≤ j ∧ j ≤ n ∧ (∀ k, i ≤ k → k < j → p k) ∧ ¬p j := by
  have found : ∃ k, i ≤ k ∧ ¬p k := ⟨n,bound,last⟩
  have h := Nat.find_spec found
  exact ⟨Nat.find found,h.1,Nat.find_min' found ⟨bound,last⟩,
    fun k lo hi => by_contra fun no => Nat.find_min found hi ⟨lo,no⟩,h.2⟩

variable [Lexing.Decimal]

/-- Every scan either has a witness for its exact failure or returns a cursor
within the buffer. A coefficient beginning with a numeric character moves. -/
private theorem coefficient_total (cs : Text) (i : Nat) (bound : i ≤ cs.length) :
    BadNumber cs i ∨ ∃ v k, call_read_coefficient cs i = some (v,k) ∧
      i ≤ k ∧ k ≤ cs.length ∧
      (∀ ts, NumberStart cs i ts → i < k) := by
  obtain ⟨j,ij,jn,spaces,stop⟩ := stopAt (Blank cs) i cs.length bound (by simp [Blank])
  have gap : Gap cs i j := ⟨ij,jn,spaces,stop⟩
  rcases jn.eq_or_lt with rfl | lt
  · exact .inl (.missing gap)
  have lower : j ≤ afterSign cs j := by unfold afterSign; split <;> omega
  have upper : afterSign cs j ≤ cs.length := by unfold afterSign; split <;> omega
  obtain ⟨k,jk,kn,digits,halt⟩ := stopAt (Lexing.Numeric cs (afterSign cs j))
    (afterSign cs j) cs.length upper (by simp [Lexing.Numeric])
  cases dec : Lexing.Decimal.parse (String.ofList (slice_between cs (afterSign cs j) k)) with
  | error e =>
    cases e
    exact .inl (.invalid gap lt jk digits halt dec)
  | ok x =>
    refine .inr ⟨if index cs j = '-' then -x else x,k,?_,by omega,kn,?_⟩
    · rw [coefficient cs i j gap, ite_eq_right (Nat.ne_of_lt lt),
        Lexing.scanned _ _ _ jk digits halt,dec]
      rfl
    intro ts start
    by_contra no
    have eq : k = i := by omega
    have ji : j = i := by omega
    subst k j
    rcases start.2 with digit|point|minus
    · exact halt ⟨start.1,.inl digit⟩
    · exact halt ⟨start.1,.inr (.inl point)⟩
    · simp [afterSign,minus.1] at jk

private def Progress (cs : Text) (i : Nat) :=
  Invalid cs ∨ ∃ ts j, i < j ∧ j ≤ cs.length ∧ Reachable cs ts j

private theorem progress_power {cs : Text} {i j ts} (path : Reachable cs ts i)
    (op : Power cs i j) (gt : i < j) (bound : j ≤ cs.length) : Progress cs i := by
  rcases coefficient_total cs j bound with bad|⟨v,k,eq,lo,hi,_⟩
  · exact .inl (.power path op bad)
  · have step := Piece.pow (ts:=ts) op
    rw [eq] at step
    exact .inr ⟨_,_,lt_of_lt_of_le gt lo,hi,.next path step⟩

private theorem progress_number {cs : Text} {i ts} (path : Reachable cs ts i)
    (num : NumberStart cs i ts) : Progress cs i := by
  rcases coefficient_total cs i num.1.le with bad|⟨v,k,eq,_,hi,gt⟩
  · exact .inl (.factor path num bad)
  · have step := Piece.number num
    rw [eq] at step
    exact .inr ⟨_,_,gt _ num,hi,.next path step⟩


private theorem progress {cs : Text} {i ts} (path : Reachable cs ts i)
    (lt : i < cs.length) : Progress cs i := by
  have one {out} (h : Piece cs ts i (some (out,i+1))) : Progress cs i :=
    .inr ⟨_,_,Nat.lt_succ_self i,lt,.next path h⟩
  have atChar {c : Char} (eq : index cs i = c) : cs[i]? = some c := by
    simpa [index,lt] using eq
  by_cases sep : call_is_rel_separator (index cs i)
  · simp only [separator_iff,List.mem_cons,List.not_mem_nil,or_false] at sep
    rcases sep with space | tab | star | div | pow | left | right
    · exact one (.space ⟨lt,.inl space⟩)
    · exact one (.space ⟨lt,.inr tab⟩)
    · by_cases doubled : cs[i+1]? = some '*'
      · have next := (List.getElem?_eq_some_iff.mp doubled).choose
        exact progress_power path (.stars (atChar star) doubled) (by omega) next
      · exact one (.mul (atChar star) doubled)
    · exact one (.div (atChar div))
    · exact progress_power path (.caret (atChar pow)) (by omega) lt
    · exact one (.left (atChar left))
    · exact one (.right (atChar right))
  by_cases digit : (index cs i).isDigit = true
  · exact progress_number path ⟨lt,.inl digit⟩
  by_cases point : index cs i = '.'
  · exact progress_number path ⟨lt,.inr (.inl point)⟩
  by_cases sign : index cs i = '-'
  · by_cases u : unary ts
    · exact progress_number path ⟨lt,.inr (.inr ⟨sign,u⟩)⟩
    · exact one (.dash (atChar sign) u)
  obtain ⟨j,ij,jn,chars,stop⟩ := stopAt (WordChar cs) i cs.length lt.le (by simp [WordChar])
  have gt : i < j := lt_of_le_of_ne ij (by rintro rfl; exact stop ⟨lt,sep⟩)
  have w : Word cs i j := ⟨gt,chars,stop,digit,point,sign⟩
  exact .inr ⟨_,_,gt,jn,.next path (.word w)⟩

private theorem finish (cs : Text) (i : Nat) (hi : i ≤ cs.length)
    (ts : Tokens) (path : Reachable cs ts i) :
    Invalid cs ∨ ∃ us, Reachable cs us cs.length := by
  rcases hi.eq_or_lt with rfl | lt
  · exact .inr ⟨ts,path⟩
  rcases progress path lt with bad | ⟨us,j,gt,bound,next⟩
  · exact .inl bad
  exact finish cs j bound us next
termination_by cs.length - i
decreasing_by omega

/-- No termination hypothesis or assumption about decimal parsing is
needed. The scan always reaches the end or an explicit numeric failure. -/
theorem total (cs : Text) : Invalid cs ∨ ∃ ts, Reachable cs ts cs.length :=
  finish cs 0 (Nat.zero_le _) [] .start

theorem error_iff (cs : Text) : check cs = .error .definition ↔ Invalid cs := by
  refine ⟨?_,error⟩
  intro h
  rcases total cs with bad|⟨ts,path⟩
  · exact bad
  rw [checked (.complete path)] at h
  contradiction

theorem success_iff (cs : Text) (ts : Tokens) : check cs = .ok ts ↔ Reachable cs ts cs.length := by
  refine ⟨?_,fun path => checked (.complete path)⟩
  intro h
  rcases total cs with bad|⟨us,path⟩
  · rw [error bad] at h; contradiction
  rw [checked (.complete path)] at h
  have eq : us = ts := Except.ok.inj h
  exact eq ▸ path

end
end Pintrs.UnitLexing
