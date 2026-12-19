import Pintrs.Public
import PyO3.Extract

/-! Independent first-order uncertainty, in exact real arithmetic. The
nominal quantity operations are parameters so that their choice of result
units (in particular, a delta unit on subtraction) is observable. -/
namespace Pintrs.Uncertainty
open Bindings
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000

structure Point where
  x : ℝ
  unit : String
  registry : Snapshot

structure Reading where
  value : Point
  error : ℝ

class Nominal where
  unsupported : Reading
  plus : Point → Point → Point
  minus : Point → Point → Point
  product : Point → Point → Point
  quotient : Point → Point → Point
  convert : Point → String → Point

abbrev field__value := Reading.value
abbrev field__error := Reading.error
abbrev field__registry := Point.registry
abbrev field_units := Point.unit
abbrev field_magnitude := Point.x
abbrev call_str := @id String
abbrev call_abs := @abs ℝ _ _
abbrev method_Quantity (r : Snapshot) (x : ℝ) (s : String) : Point := ⟨x,s,r⟩
abbrev method__is_log_unit (r : Snapshot) (s : String) :=
  Public.logarithmic r s = .ok True
abbrev method__get_conversion_factor (r : Snapshot) (a b : String) : ℝ :=
  match Public.ratio r a b with
  | .ok k => k
  | .error _ => 0
abbrev orElse (p : Prop) (q : Unit → Prop) := p ∨ q ()
abbrev global_math := ()
abbrev method_hypot (_ : Unit) (x y : ℝ) := Real.sqrt (x^2 + y^2)
abbrev call_Measurement (q : Point) (e : ℝ) : Reading := ⟨q,|e|⟩
abbrev global_Measurement := true
abbrev global_Quantity := false
abbrev global_int := ()
abbrev global_float := ()
class Matches (α : Type) where
  matchesReading : α → Prop
instance : Matches Bool := ⟨fun b => b = true⟩
instance : Matches (Unit × Unit) := ⟨fun _ => False⟩
abbrev call_isinstance {α : Type} [Matches α] (_ : Reading) (k : α) := Matches.matchesReading k
instance : Coe Reading Point := ⟨Reading.value⟩
instance : Coe Point ℝ := ⟨Point.x⟩

variable [Nominal]
instance : Add Point := ⟨Nominal.plus⟩
instance : Sub Point := ⟨Nominal.minus⟩
instance : Mul Point := ⟨Nominal.product⟩
instance : Div Point := ⟨Nominal.quotient⟩
abbrev global_NotImplemented := Nominal.unsupported
instance : HAdd Point Reading Point := ⟨fun x y => x + y.value⟩
instance : HSub Point Reading Point := ⟨fun x y => x - y.value⟩
instance : HMul Point Reading Point := ⟨fun x y => x * y.value⟩
instance : HDiv Point Reading Point := ⟨fun x y => x / y.value⟩
abbrev method_to := Nominal.convert

def method__convert_error : Reading → String → ℝ :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "Measurement._convert_error" using Uncertainty
def toUnits : Reading → String → Reading :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "Measurement.to" using Uncertainty
def add : Reading → Reading → Reading :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "Measurement.__add__" using Uncertainty
def subtract : Reading → Reading → Reading :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "Measurement.__sub__" using Uncertainty
def multiply : Reading → Reading → Reading :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "Measurement.__mul__" using Uncertainty
def divide : Reading → Reading → Reading :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "Measurement.__truediv__" using Uncertainty


/-- Successful resolution rules out the error branch of the ratio
projection. The scale may contain an offset. Only log units are excluded. -/
structure LinearChange (a : Point) (dst : String) (u v : Units) : Prop where
  src : a.registry.parse a.unit = .ok u
  target : a.registry.parse dst = .ok v
  ordinarySrc : ¬ ∃ k p, (k,p) ∈ u.entries ∧ (a.registry.registry k).log ≠ none
  ordinaryDst : ¬ ∃ k p, (k,p) ∈ v.entries ∧ (a.registry.registry k).log ≠ none
  compatible : dimension a.registry.registry u = dimension a.registry.registry v
  nonzero : factor a.registry.registry v ≠ 0

def scale (a : Point) := factor a.registry.registry

theorem preserves (a : Reading) (dst : String) {u v : Units}
    (h : LinearChange a.value dst u v) :
    (method__convert_error a dst * scale a.value v)^2 =
      (a.error * scale a.value u)^2 := by
  by_cases same : a.value.unit = dst
  · have hv := h.target
    rw [← same,h.src] at hv
    cases hv
    simp [method__convert_error,field__value,field_units,call_str,same,field__error]
  have ratio := (Public.compatibility _ _ _ _ _ h.src h.target).2.1
  rw [ite_eq_left h.compatible] at ratio
  have ha := (Public.classes _ _ _ h.src).2
  have hb := (Public.classes _ _ _ h.target).2
  rw [propext (iff_false_intro h.ordinarySrc)] at ha
  rw [propext (iff_false_intro h.ordinaryDst)] at hb
  simp [method__convert_error,field__value,field_units,call_str,same,
    field__registry,orElse,method__is_log_unit,ha,hb,
    method__get_conversion_factor,ratio,field__error,call_abs,scale]
  simp only [mul_pow,sq_abs]
  have nz := h.nonzero
  field_simp

theorem convert (a : Reading) (dst : String) {u v : Units}
    (h : LinearChange a.value dst u v) :
    ((toUnits a dst).error * scale a.value v)^2 = (a.error * scale a.value u)^2 := by
  simpa only [toUnits, call_Measurement, mul_pow, sq_abs] using preserves a dst h

omit [Nominal] in
private theorem hyp (x y : ℝ) :
    method_hypot () x y ^ 2 = x^2 + y^2 := by
  rw [method_hypot,Real.sq_sqrt (by positivity)]

theorem sumOrDifference (a b : Reading) (op : Reading → Reading → Reading)
    (choice : op = add ∨ op = subtract)
    {u w v : Units} (ha : LinearChange a.value (op a b).value.unit u v)
    (hb : LinearChange b.value (op a b).value.unit w v)
    (same : scale b.value v = scale a.value v) :
    ((op a b).error * scale a.value v)^2 =
      (a.error * scale a.value u)^2 + (b.error * scale b.value w)^2 := by
  rw [← preserves a _ ha,← preserves b _ hb,same,mul_pow,mul_pow,mul_pow,← add_mul]
  congr 1
  rcases choice with rfl | rfl <;>
    simp [add,subtract,call_isinstance,Matches.matchesReading,global_Measurement,
      call_Measurement,global_math,field_units,field__value,hyp]

theorem product (a b : Reading) :
    (multiply a b).error^2 =
      (a.error * b.value.x)^2 + (a.value.x * b.error)^2 := by
  simp [multiply,call_isinstance,Matches.matchesReading,global_Measurement,
    call_Measurement,global_math,field_magnitude,field__error,hyp]

theorem quotient (a b : Reading) (den : b.value.x ≠ 0)
    (nominal : (a.value / b.value).x = a.value.x / b.value.x) :
    (divide a b).error^2 =
      (a.error / b.value.x)^2 + (a.value.x * b.error / b.value.x^2)^2 := by
  simp [divide,call_isinstance,Matches.matchesReading,global_Measurement,
    call_Measurement,field_magnitude,field__error,field__value,call_abs,
    sq_abs,div_pow,method_hypot,nominal, Real.sq_sqrt (by positivity :
      0 ≤ a.error^2 + (a.value.x / b.value.x * b.error)^2)]
  field_simp

namespace Init
abbrev set__value (a : Reading) (q : Point) := {a with value := q}
abbrev set__error (a : Reading) (x : ℝ) := {a with error := x}
abbrev global_Quantity := ()
abbrev call_isinstance (_ : Point) (_ : Unit) := True
abbrev call_abs (x : ℝ) : Result ℝ := .ok |x|
abbrev call_str (s : String) : Result String := .ok s
abbrev call_float := Point.x
abbrev isNone (_ : String) := False
abbrev call_Quantity (x : ℝ) (s : String) : Result Point :=
  .ok ⟨x,s,Nominal.unsupported.value.registry⟩
export Uncertainty (field__value field__registry field_magnitude field_units method__get_conversion_factor
  method__is_log_unit method_to orElse)

def construct : Reading → Point → Point → String → Result Unit × Reading :=
  pythonStateFromFile% "../../python/pintrs/__init__.py" "Measurement.__init__" using Init

theorem initialized (s : Reading) (q e : Point) (unit : String) {u v : Units}
    (h : LinearChange {e with registry := q.registry} q.unit u v) :
    let a := construct s q e unit
    a.1 = .ok () ∧ a.2.value = q ∧ (a.2.error * scale q v)^2 = (e.x * scale q u)^2 := by
  have ha := (Public.classes _ _ _ h.src).2
  have hb := (Public.classes _ _ _ h.target).2
  rw [propext (iff_false_intro h.ordinarySrc)] at ha
  rw [propext (iff_false_intro h.ordinaryDst)] at hb
  have ratio := (Public.compatibility _ _ _ _ _ h.src h.target).2.1
  rw [ite_eq_left h.compatible] at ratio
  dsimp only at ha hb ratio
  simp [construct,call_isinstance,set__error,field__value,
    RustFragment.Fold.bindStateResult,field_magnitude,field_units,field__registry,
    orElse,method__is_log_unit,method__get_conversion_factor,ha,hb,ratio,scale,mul_pow]
  have nz : factor q.registry.registry v ≠ 0 := h.nonzero
  field_simp
end Init

namespace ExactOperand

/-- The right operand is a plain Quantity. Its representation keeps the
same nominal value slot as a measurement. The unused error slot can hold
any value, and the result is independent of it. -/
class MatchesQuantity (α : Type) where
  matchesType : α → Prop
instance : MatchesQuantity Bool := ⟨fun b => b = false⟩
instance : MatchesQuantity (Unit × Unit) := ⟨fun _ => False⟩
abbrev call_isinstance {α : Type} [MatchesQuantity α] (_ : Reading) (k : α) :=
  MatchesQuantity.matchesType k
export Uncertainty (field__value field__error field_magnitude field_units global_Measurement
  global_Quantity global_int global_float global_NotImplemented call_Measurement call_abs
  global_math method_hypot method__convert_error)
def mul : Reading → Reading → Reading :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "Measurement.__mul__" using ExactOperand
def div : Reading → Reading → Reading :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "Measurement.__truediv__" using ExactOperand

theorem product (a b : Reading) :
    (mul a b).error = |a.error * b.value.x| := by
  simp [mul,call_isinstance,MatchesQuantity.matchesType,global_Measurement,global_Quantity,
    call_Measurement,field__error,field_magnitude,call_abs]

theorem quotient (a b : Reading) (den : b.value.x ≠ 0) :
    (div a b).error * |b.value.x| = |a.error| := by
  simp [div,call_isinstance,MatchesQuantity.matchesType,global_Measurement,global_Quantity,
    call_Measurement,field__error,field_magnitude,call_abs]
  rw [abs_div,abs_abs,div_mul_cancel₀ _ (abs_ne_zero.mpr den)]

end ExactOperand
end
end Pintrs.Uncertainty
