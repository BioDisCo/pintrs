import Pintrs.QuantityKeys
import Mathlib.Tactic.Linarith

namespace Pintrs.Division
open Bindings ScalarOps RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1000000

abbrev Scalar := ℝ
abbrev method_copysign (x y : ℝ) := if y < 0 then -|x| else |x|
abbrev method_floor (x : ℝ) : ℝ := ⌊x⌋
abbrev literal_f64_bits (bits : Nat) : ℝ := ((finiteBinary64 bits.toUInt64).getD 0 : ℚ)
abbrev field_0 := @Prod.fst ℝ ℝ
abbrev field_1 := @Prod.snd ℝ ℝ

/-- Truncating remainder in the exact model. For a negative noninteger
quotient, truncation is one above its floor. -/
def remainder (a b : ℝ) :=
  let q := a / b
  let n : ℝ := ⌊q⌋
  a - b * (if q < 0 ∧ q ≠ n then n+1 else n)

def call_py_divmod : ℝ → ℝ → ℝ × ℝ :=
  rustFoldFromFile% "../../src/lib.rs" "py_divmod" using Division
def call_floored_mod : ℝ → ℝ → ℝ :=
  rustFoldFromFile% "../../src/lib.rs" "floored_mod" using Division
def call_floored_div : ℝ → ℝ → ℝ :=
  rustFoldFromFile% "../../src/lib.rs" "floored_div" using Division

private theorem half : literal_f64_bits 4602678819172646912 = 1/2 := by
  have eq : finiteBinary64 4602678819172646912 = some (1/2 : ℚ) := by decide +kernel
  unfold literal_f64_bits
  rw [show (4602678819172646912 : Nat).toUInt64 = 4602678819172646912 by decide, eq]
  norm_num

private theorem floor_result (x : ℝ) (n : ℤ) (e : x = n) :
    (if ¬ x = 0 then if x - method_floor x > 1/2 then method_floor x + 1
      else method_floor x else 0) = x := by
  subst x
  by_cases hn : n = 0 <;> norm_num [method_floor, hn]

theorem quotient_remainder (a b : ℝ) (hb : b ≠ 0) :
    call_py_divmod a b = ((↑⌊a/b⌋ : ℝ), a - b * ⌊a/b⌋) := by
  have hz : ∀ t, method_copysign 0 t = 0 := by simp [method_copysign]
  have low := Int.floor_le (a/b)
  have high := Int.lt_floor_add_one (a/b)
  simp only [call_py_divmod, half, unequal_structural, hz, remainder]
  set n : ℤ := ⌊a/b⌋
  have adjust (z : ℝ) : (a - (a - b * z)) / b = z := by field_simp; ring
  have out := floor_result (n : ℝ) n rfl
  by_cases he : a / b = (n : ℝ)
  · have eq : a = b * n := by rw [mul_comm]; exact (div_eq_iff hb).mp he
    have zero : a - b * n = 0 := sub_eq_zero.mpr eq
    have no : ¬ (a / b < 0 ∧ a / b ≠ (n : ℝ)) := fun h => h.2 he
    simp only [ite_eq_right no, zero, ne_eq, not_true, ite_false, sub_zero]
    rw [he, out]
  have strict := lt_of_le_of_ne low (Ne.symm he)
  by_cases hn : a / b < 0
  · have nonzero : a - b * ((n : ℝ) + 1) ≠ 0 := by
      intro h
      have hh := sub_eq_zero.mp h
      rw [mul_comm] at hh
      exact high.ne ((div_eq_iff hb).mpr hh)
    have sign : (b < 0) ≠ (a - b * ((n : ℝ) + 1) < 0) := by
      rcases lt_or_gt_of_ne hb with h | h
      · have := (div_lt_iff_of_neg h).mp high
        rw [mul_comm] at this
        exact fun e => (not_lt.mpr (sub_nonneg.mpr this.le)) (e.mp h)
      · have := (div_lt_iff₀ h).mp high
        rw [mul_comm] at this
        exact fun e => h.not_gt (e.mpr (sub_neg.mpr this))
    simp only [ite_eq_left (And.intro hn he), ite_eq_left nonzero, ite_eq_left sign, adjust,
      add_sub_cancel_right, out, Prod.mk.injEq, true_and]
    ring
  · have nonzero : a - b * n ≠ 0 := by
      intro h
      apply he
      rw [div_eq_iff hb, mul_comm]
      exact sub_eq_zero.mp h
    have sign : (b < 0) = (a - b * n < 0) := by
      rcases lt_or_gt_of_ne hb with h | h
      · have := (lt_div_iff_of_neg h).mp strict
        rw [mul_comm] at this
        exact propext (iff_of_true h (sub_neg.mpr this))
      · have := (lt_div_iff₀ h).mp strict
        rw [mul_comm] at this
        exact propext (iff_of_false h.not_gt (not_lt.mpr (sub_nonneg.mpr this.le)))
    simp only [hn, false_and, ite_false, ite_eq_left nonzero, ite_eq_right (not_not.mpr sign), adjust, out]

export ScalarOps (field_units field_magnitude field_registry method_rebuild
  method_lock method_unwrap method_to_py method_extract_f64 method_extract_PyQuantity
  method_clone method_get_conversion_factor method_dimensionless_value
  method_require_dimensionless_factor call_UnitsContainer_new call_PyTypeError_new_err
  call_PyZeroDivisionError_new_err)

def method___floordiv__ : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__floordiv__" using Division
def method___rfloordiv__ : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__rfloordiv__" using Division
def method___mod__ : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__mod__" using Division
def method___rmod__ : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__rmod__" using Division
def divmod : ScalarQuantity → Operand → Py (ScalarQuantity × ScalarQuantity) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__divmod__" using Division
def reflected : ScalarQuantity → Operand → Py (ScalarQuantity × ScalarQuantity) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__rdivmod__" using Division

theorem consistent (q : ScalarQuantity) (v : Operand) :
    divmod q v = (method___floordiv__ q v).bind (fun x =>
      (method___mod__ q v).bind fun y => .ok (x,y)) ∧
    reflected q v = (method___rfloordiv__ q v).bind (fun x =>
      (method___rmod__ q v).bind fun y => .ok (x,y)) := ⟨rfl,rfl⟩

theorem reflected_spec (q : ScalarQuantity) (a b : ℝ)
    (value : method_dimensionless_value q = .ok b) (hb : b ≠ 0) :
    reflected q (.number a) = .ok (⟨⌊a/b⌋,⟨[]⟩,q.registry⟩,
      ⟨a - b * ⌊a/b⌋,⟨[]⟩,q.registry⟩) := by
  simp [reflected, method___rfloordiv__, method___rmod__, value, hb, Except.bind,
    call_floored_div, call_floored_mod, quotient_remainder a b hb, field_0, field_1,
    rebuilt]
  rfl
end
end Pintrs.Division
