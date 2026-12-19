import Pintrs.Bridge

namespace Pintrs.Levels
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 800000

structure Level where
  number : ℝ
  name : String
  registry : Unit

abbrev Key := Prop × ℝ
abbrev Scalar := ℝ
abbrev global_math := ()
abbrev global_LogarithmicQuantity := ()
abbrev global_NotImplemented := False
abbrev call_isinstance (_ : Level) (_ : Unit) := True
abbrev field__magnitude := Level.number
abbrev field__units := Level.name
abbrev field__registry := Level.registry
abbrev method_log10 (_ : Unit) (x : ℝ) := Real.log x / Real.log 10
abbrev method_log (_ : Unit) := Real.log
abbrev method_exp (_ : Unit) := Real.exp
abbrev power := Real.rpow
abbrev call_float := @id ℝ
abbrev call_LogarithmicQuantity := Level.mk
abbrev call_ValueError (_ : String) := ()
abbrev call_TypeError (_ : String) := ()
abbrev global__NEPER_TO_DECIBEL := 20 / Real.log 10

class Spec where
  factor : String → ℝ
  reference : String → Option (ℝ × String)

variable [Spec]

abbrev field__LOG_FACTOR {α : Type} (_ : α) := Spec.factor
abbrev field__REFERENCE_POWER (_ : Level) := Spec.reference
abbrev method_get := @id (String → Option (ℝ × String))
abbrev isNone (v : Option (ℝ × String)) := v = none
class Index (α β : Type) where
  atKey : α → β → ℝ
instance : Index (String → ℝ) String := ⟨fun f k => f k⟩
instance : Index (Option (ℝ × String)) ℝ :=
  ⟨fun r i => if i = 0 then (r.getD (0,"")).1 else 0⟩
abbrev index {α β : Type} [Index α β] := @Index.atKey α β _

def canonical : String → String :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity._canonical_units" using Levels
def magnitude : Level → ℝ :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.magnitude" using Levels
def shortMag : Level → ℝ :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.m" using Levels
def units : Level → String :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.units" using Levels
def linear : Level → ℝ :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.to_linear" using Levels
def method__comparison_key : Level → Key :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity._comparison_key" using Levels
def eq : Level → Level → Prop :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.__eq__" using Levels
def negate : Level → Level :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.__neg__" using Levels
def method___mul__ : Level → ℝ → Level :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.__mul__" using Levels
def rightMul : Level → ℝ → Level :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.__rmul__" using Levels
def divide : Level → ℝ → Level :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.__truediv__" using Levels
def reverse : Level → ℝ → Level :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.__rsub__" using Levels

abbrev Constructor := ℝ → String → Unit → Except Unit Level
abbrev method__canonical_units (_ : Constructor) := canonical
abbrev makeLevel : Constructor := fun x u r => .ok ⟨x,u,r⟩

def fromLinear : Constructor → ℝ → String → Unit → Except Unit Level :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.from_linear" using Levels
def hash :  (Key → Int) → Level → Int :=
  pythonTypedFromFile% "../../python/pintrs/logarithmic.py" "LogarithmicQuantity.__hash__@hash" using Levels

omit [Spec] in
theorem arithmetic (q : Level) (v : ℝ) :
    magnitude q = q.number ∧ shortMag q = q.number ∧ units q = q.name ∧
    negate q = ⟨-q.number,q.name,q.registry⟩ ∧
    method___mul__ q v = ⟨q.number * v,q.name,q.registry⟩ ∧
    rightMul q v = method___mul__ q v ∧
    divide q v = ⟨q.number / v,q.name,q.registry⟩ ∧
    reverse q v = ⟨v-q.number,q.name,q.registry⟩ :=
  ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩

theorem equal_hash (a b : Level) (f : Key → Int) (h : eq a b) :
    hash f a = hash f b := by
  have he : method__comparison_key a = method__comparison_key b := by
    simpa [eq, call_isinstance] using h
  exact congrArg f he

theorem references (q : Level) (ref : ℝ) (s : String) (hn : q.name ≠ "Np")
    (h : Spec.reference q.name = some (ref,s)) :
    method__comparison_key q = (True,q.number * (10/Spec.factor q.name) +
      10*(Real.log ref / Real.log 10)) := by
  simp [method__comparison_key, field__units, hn, field__REFERENCE_POWER,
    method_get, h, field__LOG_FACTOR, isNone, field__magnitude, index, Index.atKey,
    method_log10]

theorem different_kinds (a b : Level) (ha : Spec.reference a.name = none)
    (hb : Spec.reference b.name ≠ none) (hn : b.name ≠ "Np") : ¬eq a b := by
  simp [eq, call_isinstance, method__comparison_key, field__units, hn,
    field__REFERENCE_POWER, method_get, ha, hb, isNone]
  split <;> simp

theorem positive_only (x : ℝ) (u : String) (h : x ≤ 0) :
    fromLinear makeLevel x u () = .error () := by
  simp [fromLinear, h, call_ValueError]

theorem inverse (x : ℝ) (u : String) (hx : 0 < x)
    (hf : Spec.factor (canonical u) ≠ 0) :
    ∃ q, fromLinear makeLevel x u () = .ok q ∧ q.name = canonical u ∧ linear q = x := by
  have ten : 0 < (10 : ℝ) := by norm_num
  have hn := (Real.log_pos (show (1 : ℝ) < 10 by norm_num)).ne'
  by_cases h : canonical u = "Np"
  · refine ⟨⟨1/2 * Real.log x,canonical u,()⟩, ?_, rfl, ?_⟩
    · simp [fromLinear, method__canonical_units, h, not_le.mpr hx, makeLevel, method_log]
    · simp [linear, field__units,h, field__magnitude, call_float, method_exp]
      exact Real.exp_log hx
  · refine ⟨⟨Spec.factor (canonical u) * (Real.log x / Real.log 10),canonical u,()⟩,
      ?_, rfl, ?_⟩
    · simp [fromLinear, method__canonical_units, h, not_le.mpr hx, makeLevel,
        field__LOG_FACTOR, method_log10, index, Index.atKey]
    · simp [linear, field__units, h, field__magnitude, call_float, power,
        field__LOG_FACTOR, index, Index.atKey, Real.rpow_def_of_pos ten]
      field_simp
      exact Real.exp_log hx
end
end Pintrs.Levels
