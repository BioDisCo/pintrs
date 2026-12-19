import Pintrs.Preferences
import Pintrs.Containers

namespace Pintrs.ScalarOps
open Bindings RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

abbrev Scalar := ℝ
abbrev method_get_dimensionality := Bindings.method_get_dimensionality
abbrev method_is_empty := Units.isEmpty
abbrev call_UnitsContainer_new := Units.call_Self_new
abbrev method_is_non_multiplicative (r : Snapshot) := Rust.method_is_non_multiplicative r.registry
abbrev method_get_conversion_factor (r : Snapshot) := Rust.method_get_conversion_factor r.registry
abbrev method_pow := Units.pow
abbrev method_inv := Units.inv
abbrev method_clone {α : Type} := @id α
abbrev method_powf := Real.rpow
abbrev method_abs := @abs ℝ _
abbrev method_powi (v : ℝ) (n : Int) := v ^ n
abbrev method_unwrap_or := @Option.getD Int
abbrev method_round (v : ℝ) := if v < 0 then (⌈v - 1/2⌉ : ℝ) else (⌊v + 1/2⌋ : ℝ)
abbrev cast_i64 (v : ℝ) := max (-(2^63 : Int)) (min (2^63-1) (if v < 0 then ⌈v⌉ else ⌊v⌋))

export Pintrs.Bindings (method_rebuild field_magnitude field_units field_registry method_lock
  method_unwrap method_convert method_to_base_units)

inductive Failure where
  | domain (e : Error)
  | typeError
  | zero
  | invalid
  deriving DecidableEq

abbrev Py := Except Failure
abbrev method_to_py {α : Type} (r : Result α) := (Exceptions.toPython r).mapError Failure.domain
abbrev call_DimensionalityError_new_err (_ : String) := Failure.domain .dimension
abbrev call_OffsetUnitCalculusError_new_err (_ : String) := Failure.domain .ambiguous
abbrev call_PyTypeError_new_err (_ : String) := Failure.typeError
abbrev call_PyZeroDivisionError_new_err (_ : String) := Failure.zero
abbrev call_PyValueError_new_err (_ : String) := Failure.invalid
abbrev macro_format_1 := @id String
abbrev macro_format_2 (s t : String) := s ++ t

inductive Operand where
  | quantity (q : ScalarQuantity)
  | unit (u : ScalarQuantity)
  | number (n : ℝ)
  | foreignNumber (n : ℝ)
  | other

abbrev method_extract_PyQuantity : Operand → Py ScalarQuantity
  | .quantity q => .ok q
  | _ => .error .typeError
abbrev method_extract_PyUnit : Operand → Py ScalarQuantity
  | .unit u => .ok u
  | _ => .error .typeError
abbrev method_extract_f64 : Operand → Py ℝ
  | .number v | .foreignNumber v => .ok v
  | _ => .error .typeError
abbrev method_extract := method_extract_f64
abbrev method_is_instance_of_pyo3_types_PyFloat (x : Operand) := ∃ v, x = .number v
abbrev method_is_instance_of_pyo3_types_PyInt (x : Operand) := ∃ v, x = .number v
abbrev method_map {α β : Type} (r : Py α) (f : α → β) := r.map f

def call_ensure_units_multiplicative : Snapshot → Units → Py Unit :=
  rustFoldFromFile% "../../src/lib.rs" "ensure_units_multiplicative" using ScalarOps
def method_dimensionless_value : ScalarQuantity → Py ℝ :=
  rustFoldFromFile% "../../src/lib.rs" "PyQuantity::dimensionless_value" using ScalarOps
def method_require_dimensionless_factor : ScalarQuantity → Py ℝ :=
  rustFoldFromFile% "../../src/lib.rs" "PyQuantity::require_dimensionless_factor" using ScalarOps
def method_ensure_multiplicative : ScalarQuantity → Units → Py Unit :=
  rustFoldFromFile% "../../src/lib.rs" "PyQuantity::ensure_multiplicative" using ScalarOps
def magnitude : ScalarQuantity → ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::magnitude" using ScalarOps
abbrev method_magnitude := magnitude
def shortMagnitude : ScalarQuantity → ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::m" using ScalarOps
def method___float__ : ScalarQuantity → Py ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__float__" using ScalarOps
def toInt : ScalarQuantity → Py Int :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__int__" using ScalarOps
def negate : ScalarQuantity → ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__neg__" using ScalarOps
def absolute : ScalarQuantity → ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__abs__" using ScalarOps
def rounded : ScalarQuantity → Option Int → ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__round__" using ScalarOps
def truth : ScalarQuantity → Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__bool__" using ScalarOps
def power : ScalarQuantity → ℝ → Option Nat → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__pow__" using ScalarOps
def basePower : ScalarQuantity → ℝ → Option Nat → Py ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__rpow__" using ScalarOps
def method___mul__ : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__mul__" using ScalarOps
def rightMul : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__rmul__" using ScalarOps
def divide : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__truediv__" using ScalarOps
def rightDiv : ScalarQuantity → Operand → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__rtruediv__" using ScalarOps

theorem guard (q : ScalarQuantity) (u : Units) :
    method_ensure_multiplicative q u =
      if Special q.registry.registry u then .error (.domain .ambiguous) else .ok () := by
  simp [method_ensure_multiplicative, call_ensure_units_multiplicative, method_lock,
    field_registry, method_unwrap, method_is_non_multiplicative, special_iff,
    call_OffsetUnitCalculusError_new_err]

theorem scalar_value (q : ScalarQuantity) :
    method_dimensionless_value q =
    (Rust.convert q.registry.registry q.magnitude q.units ⟨[]⟩).mapError Failure.domain := by
  obtain ⟨d,hd,hv,he⟩ := dimensions q.registry.registry q.units
  have empty : method_is_empty d ↔
      dimension q.registry.registry q.units = dimension q.registry.registry ⟨[]⟩ := by
    rw [method_is_empty, Units.empty_iff d hv, ← he, funext_iff]
    simp [dimension]
  simp only [method_dimensionless_value, method_lock, method_unwrap, field_registry,
    field_units, field_magnitude, id_eq, method_get_dimensionality, Bindings.method_get_dimensionality,
    method_to_py, Exceptions.outcome_preserved, hd, Except.mapError, Except.bind,
    call_DimensionalityError_new_err, method_convert, empty]
  split
  · rename_i h
    rw [reject_incompatible h]
  · rfl

theorem casts (q : ScalarQuantity) {s : Scale}
    (hu : Denotes q.registry.registry q.units s) (hs : s.Valid)
    (h : dimension q.registry.registry q.units = dimension q.registry.registry ⟨[]⟩) :
    method___float__ q = .ok (s.physical q.magnitude) ∧
    toInt q = .ok (cast_i64 (s.physical q.magnitude)) ∧
    ∀ x n, basePower q x n = .ok (x ^ s.physical q.magnitude) := by
  have dst : Denotes q.registry.registry ⟨[]⟩ (.linear 1) := by
    simpa [factor] using Denotes.linear (r := q.registry.registry) (u := ⟨[]⟩)
      (by simp [Special])
  obtain ⟨y,hy,hp⟩ := convert_physical hu dst hs (by exact one_ne_zero) h
    q.magnitude (by trivial)
  change y * 1 = _ at hp
  rw [mul_one] at hp
  simp [method___float__, toInt, basePower, scalar_value, hy, hp, Except.mapError,
    Except.bind, method_powf]

theorem unary (q : ScalarQuantity) :
    magnitude q = q.magnitude ∧ shortMagnitude q = q.magnitude ∧
    (truth q ↔ q.magnitude ≠ 0) ∧
    negate q = ⟨-q.magnitude,q.units,q.registry⟩ ∧
    absolute q = ⟨|q.magnitude|,q.units,q.registry⟩ ∧
    ∀ n, (rounded q n).units = q.units ∧ (rounded q n).registry = q.registry :=
  ⟨rfl,rfl,Iff.rfl,rfl,rfl,fun _ => ⟨rfl,rfl⟩⟩

theorem power_spec (q : ScalarQuantity) (n : ℝ) (modulo : Option Nat) :
    power q n modulo =
      if n ≠ 0 ∧ n ≠ 1 ∧ Special q.registry.registry q.units then .error (.domain .ambiguous)
      else .ok ⟨q.magnitude ^ n, q.units.pow n, q.registry⟩ := by
  simp only [power, guard, field_units, field_magnitude, method_powf, method_pow,
    unequal_structural, Except.bind]
  by_cases hn : n = 0 <;> by_cases he : n = 1 <;>
    by_cases h : Special q.registry.registry q.units <;> simp [hn,he,h] <;> rfl

theorem rebuilt (q : ScalarQuantity) (v : ℝ) (u : Units) :
    method_rebuild q v u = (⟨v,u,q.registry⟩ : ScalarQuantity) := rfl

theorem products (q p : ScalarQuantity) :
    let invalid := Special q.registry.registry q.units ∨ Special p.registry.registry p.units
    let out := if invalid then .error (.domain .ambiguous) else
      (Except.ok (ε := Failure) (⟨q.magnitude*p.magnitude,q.units*p.units,q.registry⟩ : ScalarQuantity))
    method___mul__ q (.quantity p) = out ∧ rightMul q (.quantity p) = out ∧
    divide q (.quantity p) =
      if invalid then .error (.domain .ambiguous)
      else if p.magnitude = 0 then .error .zero
      else .ok ⟨q.magnitude/p.magnitude,q.units/p.units,q.registry⟩ := by
  simp [rightMul, method___mul__, divide, guard,
    method_is_instance_of_pyo3_types_PyFloat, method_is_instance_of_pyo3_types_PyInt,
    field_units, field_magnitude, rebuilt, Except.bind, call_PyZeroDivisionError_new_err]
  split_ifs <;> simp_all


end
end Pintrs.ScalarOps
