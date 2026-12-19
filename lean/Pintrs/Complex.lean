import Pintrs.Registry
import Mathlib.Analysis.SpecialFunctions.Complex.Log

/-! Exact complex arithmetic. The logarithm of a nonzero complex input is
principal. Log-to-log conversion preserves the unwrapped phase. -/
namespace Pintrs
noncomputable section

namespace ComplexModel
abbrev deref := @id Plan
@[match_pattern] abbrev variant_Scale_Linear := Scale.linear
@[match_pattern] abbrev variant_Scale_Affine := Scale.affine
@[match_pattern] abbrev variant_Scale_Logarithmic := Scale.logarithmic
@[match_pattern] abbrev variant_Conversion_Multiplicative := Plan.times
@[match_pattern] abbrev variant_Conversion_ViaRoot_src_dst := Plan.viaRoot
abbrev method_exp := Complex.exp
class Logarithm (α : Type) where
  log : α → α
instance : Logarithm ℝ := ⟨Real.log⟩
instance : Logarithm ℂ := ⟨Complex.log⟩
abbrev method_ln {α : Type} [Logarithm α] := Logarithm.log (α := α)
end ComplexModel

section
-- num_complex implements mixed arithmetic by embedding real operands.
local instance : HMul ℂ ℝ ℂ := ⟨fun z x => z * (x : ℂ)⟩
local instance : HDiv ℂ ℝ ℂ := ⟨fun z x => z / (x : ℂ)⟩
local instance : HAdd ℂ ℝ ℂ := ⟨fun z x => z + (x : ℂ)⟩
local instance : HSub ℂ ℝ ℂ := ⟨fun z x => z - (x : ℂ)⟩

def ComplexModel.method_complex_root : Scale → ℂ → ℂ :=
  rustFoldFromFile% "../../src/registry.rs" "Scale::complex_root" using ComplexModel

def Plan.applyComplex : Plan → ℂ → ℂ :=
  rustFoldFromFile% "../../src/registry.rs" "Conversion::apply_complex" using ComplexModel
end

def Scale.complexPhysical (s : Scale) (z : ℂ) : ℂ :=
  match s with
  | .linear f => z * f
  | .affine f o => z * f + o
  | .logarithmic f b m => Complex.exp (z / m * Real.log b) * f

def Scale.acceptsComplex (s : Scale) (root : ℂ) : Prop :=
  match s with
  | .logarithmic .. => root ≠ 0
  | _ => True

/-- A change of logarithmic reference preserves the entire phase in radians,
even for angles outside the range of the principal logarithm. -/
theorem unwrapped_phase (a c n f b m : ℝ) (z : ℂ)
    (hb : 0 < b) (hb1 : b ≠ 1) (hm : m ≠ 0) :
    let p := Plan.viaRoot (.logarithmic a c n) (.logarithmic f b m)
    (p.applyComplex z / m * Real.log b).im = (z / n * Real.log c).im := by
  have hn := Complex.ofReal_ne_zero.mpr (Real.log_ne_zero_of_pos_of_ne_one hb hb1)
  have hmc := Complex.ofReal_ne_zero.mpr hm
  change (((z / n * Real.log c + ↑(Real.log a - Real.log f)) * m /
    (Real.log b : ℂ) / m * Real.log b) : ℂ).im = _
  rw [show (z / n * Real.log c + ↑(Real.log a - Real.log f)) * m /
    (Real.log b : ℂ) / m * Real.log b = z / n * Real.log c + ↑(Real.log a - Real.log f)
    by field_simp, Complex.add_im, Complex.ofReal_im, add_zero]

private theorem to_log (f b m : ℝ) (r : ℂ)
    (hf : 0 < f) (hb : 0 < b) (hb1 : b ≠ 1) (hm : m ≠ 0) (hr : r ≠ 0) :
    Complex.exp (Complex.log (r / f) * m / Real.log b / m * Real.log b) * f = r := by
  have hn := Complex.ofReal_ne_zero.mpr (Real.log_ne_zero_of_pos_of_ne_one hb hb1)
  have hmc := Complex.ofReal_ne_zero.mpr hm
  have hfc := Complex.ofReal_ne_zero.mpr hf.ne'
  rw [show Complex.log (r / f) * m / Real.log b / m * Real.log b = Complex.log (r / f)
    by field_simp, Complex.exp_log (div_ne_zero hr hfc), div_mul_cancel₀ _ hfc]

private theorem change_log (f g b m : ℝ) (x : ℂ) (hf : 0 < f) (hg : 0 < g)
    (hb : 0 < b) (hb1 : b ≠ 1) (hm : m ≠ 0) :
    Complex.exp ((x + ↑(Real.log f - Real.log g)) * m / Real.log b / m * Real.log b) * g =
      Complex.exp x * f := by
  have hn := Complex.ofReal_ne_zero.mpr (Real.log_ne_zero_of_pos_of_ne_one hb hb1)
  have hmc := Complex.ofReal_ne_zero.mpr hm
  have hgc := Complex.ofReal_ne_zero.mpr hg.ne'
  rw [show (x + ↑(Real.log f - Real.log g)) * m / Real.log b / m * Real.log b =
    x + ↑(Real.log f - Real.log g) by field_simp, Complex.exp_add, ← Complex.ofReal_exp,
    Real.exp_sub, Real.exp_log hf, Real.exp_log hg, Complex.ofReal_div, mul_assoc,
    div_mul_cancel₀ _ hgc]

theorem complex_viaRoot (s d : Scale) (z : ℂ) (hs : s.Valid) (hd : d.Valid)
    (hz : d.acceptsComplex (s.complexPhysical z)) :
    d.complexPhysical ((Plan.viaRoot s d).applyComplex z) = s.complexPhysical z := by
  cases d with
  | linear f =>
    cases s <;> exact div_mul_cancel₀ _ (Complex.ofReal_ne_zero.mpr hd)
  | affine f o =>
    cases s <;> exact (congrArg (· + (o : ℂ))
      (div_mul_cancel₀ _ (Complex.ofReal_ne_zero.mpr hd))).trans (sub_add_cancel _ _)
  | logarithmic f b m =>
    obtain ⟨hf,hb,hb1,hm⟩ := hd
    cases s with
    | linear | affine => exact to_log f b m _ hf hb hb1 hm hz
    | logarithmic a c n => exact change_log a f b m _ hs.1 hf hb hb1 hm

theorem complex_physical {p : Plan} {s d : Scale} (hp : Implements p s d)
    (hs : s.Valid) (hd : d.Valid) (z : ℂ) (hz : d.acceptsComplex (s.complexPhysical z)) :
    d.complexPhysical (p.applyComplex z) = s.complexPhysical z := by
  cases hp with
  | linear a b =>
    change z * ↑(a / b) * (b : ℂ) = z * (a : ℂ)
    rw [Complex.ofReal_div, mul_assoc, div_mul_cancel₀ _ (Complex.ofReal_ne_zero.mpr hd)]
  | viaRoot a b => exact complex_viaRoot _ _ z hs hd hz

end
end Pintrs
