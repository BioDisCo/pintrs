import RustFragment
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Exact real arithmetic, with real logarithm and exponentiation on their
physical domains. No assertion about rounding or transcendental library error. -/
namespace Pintrs
noncomputable section

inductive Error where
  | dimension
  | ambiguous
  | undefined
  | definition
  | redefinition
  deriving DecidableEq

abbrev Result := Except Error

inductive Scale where
  | linear (factor : ℝ)
  | affine (factor offset : ℝ)
  | logarithmic (factor base multiplier : ℝ)

inductive Plan where
  | times (ratio : ℝ)
  | viaRoot (src dst : Scale)

namespace Numeric
abbrev deref {α : Type} := @id α
abbrev method_ln := Real.log
abbrev method_powf := Real.rpow
@[match_pattern] abbrev variant_Scale_Linear := Scale.linear
@[match_pattern] abbrev variant_Scale_Affine := Scale.affine
@[match_pattern] abbrev variant_Scale_Logarithmic := Scale.logarithmic
@[match_pattern] abbrev variant_Conversion_Multiplicative := Plan.times
@[match_pattern] abbrev variant_Conversion_ViaRoot_src_dst := Plan.viaRoot

def method_apply : Plan → ℝ → ℝ :=
  rustFoldFromFile% "../../src/registry.rs" "Conversion::apply" using Numeric

-- The NumPy interface observes one logical iteration order, including strides.
abbrev method_readonly := @id (List ℝ)
abbrev method_as_array := @id (List ℝ)
abbrev method_iter := @id (List ℝ)
abbrev method_map (xs : List ℝ) (f : ℝ → ℝ) := xs.map f
abbrev method_collect := @id (List ℝ)
abbrev method_py (_ : List ℝ) := ()
abbrev call_PyArray1_from_vec (_ : Unit) := @id (List ℝ)
abbrev call_np_mul_scalar (xs : List ℝ) (r : ℝ) : Result (List ℝ) :=
  .ok (xs.map (· * r))
end Numeric

abbrev Plan.apply := Numeric.method_apply

def convertArray : List ℝ → Plan → Result (List ℝ) :=
  rustFoldFromFile% "../../src/array_quantity.rs" "convert_array_magnitude" using Numeric

/-- Both the vectorized multiply and the Rust loop agree with scalar conversion. -/
theorem array_eq_map (xs : List ℝ) (p : Plan) :
    convertArray xs p = .ok (xs.map p.apply) := by cases p <;> rfl

/-- A reading denotes a physical magnitude in root units. -/
def Scale.physical (s : Scale) (x : ℝ) : ℝ :=
  match s with
  | .linear f => x * f
  | .affine f o => x * f + o
  | .logarithmic f b m => f * b ^ (x / m)

def Scale.Valid : Scale → Prop
  | .linear f | .affine f _ => f ≠ 0
  | .logarithmic f b m => 0 < f ∧ 0 < b ∧ b ≠ 1 ∧ m ≠ 0

def Scale.accepts (s : Scale) (root : ℝ) : Prop :=
  match s with
  | .logarithmic .. => 0 < root
  | _ => True

theorem Scale.injective {s : Scale} (h : s.Valid) : Function.Injective s.physical := by
  intro x y he
  cases s with
  | linear f => exact mul_right_cancel₀ h he
  | affine f o => exact mul_right_cancel₀ h (add_right_cancel he)
  | logarithmic f b m =>
    obtain ⟨hf,hb,hb1,hm⟩ := h
    exact (div_left_inj' hm).mp ((Real.rpow_right_inj hb hb1).mp
      (mul_left_cancel₀ hf.ne' he))

private theorem log_inverse (f b m r : ℝ) (hf : 0 < f) (hb : 0 < b)
    (hb1 : b ≠ 1) (hm : m ≠ 0) (hr : 0 < r) :
    f * b ^ (m * Real.log (r / f) / Real.log b / m) = r := by
  have hn := Real.log_ne_zero_of_pos_of_ne_one hb hb1
  rw [Real.rpow_def_of_pos hb, show Real.log b * (m * Real.log (r / f) / Real.log b / m) =
      Real.log (r / f) by field_simp, Real.exp_log (div_pos hr hf)]
  field_simp

private theorem log_to_log (a c n f b m x : ℝ) (ha : 0 < a) (hc : 0 < c)
    (hf : 0 < f) (hb : 0 < b) (hb1 : b ≠ 1) (hm : m ≠ 0) :
    f * b ^ (((x / n * Real.log c + (Real.log a - Real.log f)) * m / Real.log b) / m) =
      a * c ^ (x / n) := by
  have hn := Real.log_ne_zero_of_pos_of_ne_one hb hb1
  rw [Real.rpow_def_of_pos hb, Real.rpow_def_of_pos hc, show Real.log b *
    (((x / n * Real.log c + (Real.log a - Real.log f)) * m / Real.log b) / m) =
    Real.log c * (x / n) + (Real.log a - Real.log f) by field_simp, Real.exp_add,
    Real.exp_sub, Real.exp_log ha, Real.exp_log hf]
  field_simp

/-- Every pair of supported scales preserves the root magnitude, including
an offset on one side and a logarithm on the other. -/
theorem viaRoot_physical (s d : Scale) (x : ℝ) (hs : s.Valid) (hd : d.Valid)
    (hx : d.accepts (s.physical x)) :
    d.physical ((Plan.viaRoot s d).apply x) = s.physical x := by
  cases d with
  | linear f =>
    cases s <;> exact div_mul_cancel₀ _ hd
  | affine f o =>
    cases s <;> exact (congrArg (· + o) (div_mul_cancel₀ _ hd)).trans (sub_add_cancel _ _)
  | logarithmic f b m =>
    obtain ⟨hf,hb,hb1,hm⟩ := hd
    cases s with
    | linear | affine => exact log_inverse f b m _ hf hb hb1 hm hx
    | logarithmic a c n => exact log_to_log a c n f b m x hs.1 hs.2.1 hf hb hb1 hm

/-- The single-factor fast path conserves the same physical quantity. -/
theorem times_physical (a b x : ℝ) (hb : b ≠ 0) :
    (Plan.times (a / b)).apply x * b = x * a := by
  change x * (a / b) * b = _
  rw [mul_assoc, div_mul_cancel₀ _ hb]

end
end Pintrs
