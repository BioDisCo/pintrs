import Pintrs.UnitAPI
import PyO3

namespace Pintrs.NativeOps
open Bindings RustFragment.Fold ScalarOps
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000

abbrev Vec := List ℝ
abbrev Q := ArrayQuantity
abbrev Scalar := ℝ
abbrev Output := Py (Option Q)
inductive Argument where
  | array (v : Q)
  | scalar (q : ScalarQuantity)
  | unit (u : Public.UnitObject)
  | number (v : ℝ)
  | other

export Bindings (field_magnitude field_units field_registry method_lock method_unwrap
  call_OnceCell_new call_Arc_clone method_get_dimensionality)
export ScalarOps (method_get_conversion_factor method_is_non_multiplicative
  call_ensure_units_multiplicative method_to_py method_clone method_is_empty)
export Public (record_PyUnit_units_registry_cached_registry_obj)
abbrev method_extract_PyRef_Self : Argument → Py Q
  | .array q => .ok q
  | _ => .error .typeError
abbrev method_extract_PyQuantity : Argument → Py ScalarQuantity
  | .scalar q => .ok q
  | _ => .error .typeError
abbrev method_extract_f64 : Argument → Py ℝ
  | .number v => .ok v
  | _ => .error .typeError

abbrev method_bind (v : Vec) (_ : Unit) := v
abbrev method_extract_PyUnit : Argument → Py Public.UnitObject
  | .unit u => .ok u
  | _ => .error .typeError
abbrev method_unbind {α : Type} := @id α
abbrev method_into_any {α : Type} := @id α
abbrev method_into_pyobject (q : Q) (_ : Unit) : Output := .ok (some q)
abbrev call_pyo3_exceptions_PyZeroDivisionError_new_err := ScalarOps.call_PyZeroDivisionError_new_err
abbrev method_NotImplemented (_ : Unit) := (none : Option Q)
abbrev method_shape (v : Vec) := [v.length]
abbrev method_ndim (_ : Vec) := 1
abbrev method_len := @List.length ℝ
abbrev method_to_vec := @id (List Nat)
abbrev method_format_units (_ : Snapshot) := @id Units
abbrev method_to_string := @id Units
abbrev method_py (_ : Vec) := ()
abbrev field_cached_registry_obj (_ : Q) : Option Unit := none
abbrev method_get := @id (Option Unit)
abbrev method_clone_ref {α : Type} (x : α) (_ : Unit) := x
abbrev method_set (_ _ : Unit) := ()
abbrev record_PyArrayQuantity_magnitude_units_registry_cached_registry_obj
    (v : Vec) (u : Units) (r : Snapshot) (_ : Unit) : Q := ⟨v,u,r⟩
abbrev call_PyQuantity_from_parts := call_Self_from_parts
abbrev call_Arc_ptr_eq (a b : Snapshot) := a = b
abbrev deref := @id Units
abbrev call_crate_units_container_UnitsContainer_new := Units.call_Self_new

inductive Value where
  | scalar (x : ℝ)
  | vec (xs : Vec)

def method_call_method0 (xs : Vec) (op : String) : Py Value :=
  match op with
  | "sum" => .ok (.scalar xs.sum)
  | "mean" => .ok (.scalar (xs.sum / xs.length))
  | "__neg__" => .ok (.vec (xs.map Neg.neg))
  | "copy" => .ok (.vec xs)
  | _ => .error .invalid

abbrev method_extract : Value → Py ℝ
  | .scalar v => .ok v
  | _ => .error .typeError
abbrev method_downcast_into : Value → Py Vec
  | .vec v => .ok v
  | _ => .error .typeError

def broadcast (f : ℝ → ℝ → ℝ) (xs ys : Vec) : Py Value :=
  if xs.length = ys.length then .ok (.vec (List.zipWith f xs ys))
  else match xs, ys with
  | [x], _ => .ok (.vec (ys.map (f x)))
  | _, [y] => .ok (.vec (xs.map (f · y)))
  | _, _ => .error .invalid

class Apply (α : Type) where
  run : (ℝ → ℝ → ℝ) → Vec → α → Py Value
instance : Apply Vec := ⟨broadcast⟩
instance : Apply ℝ := ⟨fun f xs v => .ok (.vec (xs.map (f · v)))⟩
def method_call_method1 {α : Type} [Apply α] (xs : Vec) (op : String)
    (arg : SingletonTuple α) : Py Value :=
  match op with
  | "__add__" => Apply.run (· + ·) xs arg.value
  | "__sub__" => Apply.run (· - ·) xs arg.value
  | "__mul__" => Apply.run (· * ·) xs arg.value
  | "__truediv__" => Apply.run (· / ·) xs arg.value
  | "__rtruediv__" => Apply.run (fun x y => y / x) xs arg.value
  | _ => .error .invalid

abbrev method_map_err (r : Py Vec) (f : Failure → Failure) := r.mapError f
abbrev variant_Into_into := @id Failure
def call_np_mul_scalar : Vec → ℝ → Py Vec :=
  rustFoldFromFile% "../../src/array_quantity.rs" "np_mul_scalar" using NativeOps

theorem scalar_contract (v : Vec) (r : ℝ) :
    call_np_mul_scalar v r = (Numeric.call_np_mul_scalar v r).mapError Failure.domain := rfl

def method_rebuild : Q → Vec → Units → Q :=
  rustFoldFromFile% "../../src/array_quantity.rs" "PyArrayQuantity::rebuild" using NativeOps
def method_ensure_multiplicative : Q → Units → Py Unit :=
  rustFoldFromFile% "../../src/array_quantity.rs" "PyArrayQuantity::ensure_multiplicative" using NativeOps
def method_conversion_factor_from : Q → Units → Py ℝ :=
  rustFoldFromFile% "../../src/array_quantity.rs" "PyArrayQuantity::conversion_factor_from" using NativeOps
def method_can_add_directly : Q → Snapshot → Units → Prop :=
  rustFoldFromFile% "../../src/array_quantity.rs" "PyArrayQuantity::can_add_directly" using NativeOps

def method_wrap : Q → Unit → Vec → Units → Output :=
  rustFoldFromFile% "../../src/array_quantity.rs" "PyArrayQuantity::wrap" using NativeOps

theorem wrap_spec (q : Q) (py : Unit) (v : Vec) (u : Units) :
    method_wrap q py v u = .ok (some (method_rebuild q v u)) := rfl

def method_add_sub : Q → Unit → Argument → String → Output :=
  rustFoldFromFile% "../../src/array_quantity.rs" "PyArrayQuantity::add_sub" using NativeOps
def mag : Q → Unit → Vec :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::magnitude" using NativeOps
def shortMag : Q → Unit → Vec :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::m" using NativeOps
def method_units : Q → Public.UnitObject :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::units" using NativeOps
def shortUnit : Q → Public.UnitObject :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::u" using NativeOps
def method_units_str : Q → Units :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::units_str" using NativeOps
def label : Q → Units :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::_units_str" using NativeOps
def shape : Q → Unit → List Nat :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::shape" using NativeOps
def rank : Q → Unit → Nat :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::ndim" using NativeOps
def size : Q → Unit → Nat :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__len__" using NativeOps
def dim : Q → Py Units :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::dimensionality" using NativeOps
def dimensionless : Q → Py Prop :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::dimensionless" using NativeOps
def sum : Q → Unit → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::sum" using NativeOps
def mean : Q → Unit → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::mean" using NativeOps
def negate : Q → Unit → Py Q :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__neg__" using NativeOps
def copy : Q → Unit → Py Q :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::copy" using NativeOps
def method___add__ : Q → Unit → Argument → Output :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__add__" using NativeOps
def subtract : Q → Unit → Argument → Output :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__sub__" using NativeOps
def rightSubtract : Q → Unit → Argument → Output :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__rsub__" using NativeOps
def rightAdd : Q → Unit → Argument → Output :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__radd__" using NativeOps
def method___mul__ : Q → Unit → Argument → Output :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__mul__" using NativeOps
def rightMul : Q → Unit → Argument → Output :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__rmul__" using NativeOps
def rightDiv : Q → Unit → Argument → Output :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__rtruediv__" using NativeOps

def divideBy : Q → Unit → Argument → Output :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__truediv__" using NativeOps

theorem quotients (q p : Q) (v : ℝ) (u : Public.UnitObject)
    (hq : ¬ Special q.registry.registry q.units)
    (hp : ¬ Special q.registry.registry p.units)
    (hu : ¬ Special q.registry.registry u.units)
    (len : q.magnitude.length = p.magnitude.length)
    (_nz : ∀ x ∈ p.magnitude, x ≠ 0) :
    divideBy q () (.number v) =
      (if v = 0 then .error .zero else .ok (some ⟨q.magnitude.map (· / v),q.units,q.registry⟩)) ∧
    divideBy q () (.unit u) = .ok (some ⟨q.magnitude,q.units / u.units,q.registry⟩) ∧
    divideBy q () (.array p) =
      .ok (some ⟨List.zipWith (· / ·) q.magnitude p.magnitude,q.units / p.units,q.registry⟩) := by
  have guard : ∀ b, ¬ Special q.registry.registry b →
      method_ensure_multiplicative q b = .ok () := by
    intro b hb
    simp [method_ensure_multiplicative, call_ensure_units_multiplicative, field_registry,
      method_lock, method_unwrap, method_is_non_multiplicative, special_iff, hb]
  simp only [divideBy, field_units, guard _ hq, guard _ hp, guard _ hu, Except.bind,
    method_call_method1, Apply.run, broadcast, method_bind, field_magnitude, len]
  by_cases h : v = 0 <;> simp [h] <;> first | rfl | exact ⟨rfl,rfl⟩

theorem reflected_difference (q : Q) (p : ScalarQuantity) (f : ℝ)
    (h : method_conversion_factor_from q p.units = .ok f) :
    rightSubtract q () (.scalar p) =
      .ok (some ⟨q.magnitude.map (fun x => p.magnitude * f - x), q.units, q.registry⟩) := by
  simp [rightSubtract, field_units, h, Except.bind, method_call_method0, method_downcast_into,
    method_call_method1, method_bind, field_magnitude, Apply.run, Function.comp_def,
    wrap_spec, sub_eq_neg_add]
  rfl

theorem observations (q : Q) :
    mag q () = q.magnitude ∧ shortMag q () = q.magnitude ∧
    method_units q = ⟨(),q.units,q.registry⟩ ∧ shortUnit q = method_units q ∧
    label q = q.units ∧ shape q () = [size q ()] ∧ size q () = q.magnitude.length ∧
    rank q () = 1 ∧ copy q () = .ok q ∧
    negate q () = .ok ⟨q.magnitude.map Neg.neg,q.units,q.registry⟩ :=
  ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩

theorem reductions (q : Q) (_hne : q.magnitude ≠ []) :
    sum q () = .ok ⟨q.magnitude.sum,q.units,q.registry⟩ ∧
    mean q () = .ok ⟨q.magnitude.sum/q.magnitude.length,q.units,q.registry⟩ :=
  ⟨rfl,rfl⟩

theorem decision (q : Q) (r : Snapshot) (u : Units) :
    method_can_add_directly q r u ↔ q.registry = r ∧
      ¬ Special q.registry.registry q.units ∧ ¬ Special q.registry.registry u := by
  simp [method_can_add_directly, method_lock, method_unwrap, field_registry,
    field_units, call_Arc_ptr_eq, method_is_non_multiplicative, special_iff]

theorem factor_spec (q : Q) (u : Units) (ne : ¬equal q.units u) :
    method_conversion_factor_from q u =
      if dimension q.registry.registry u = dimension q.registry.registry q.units then
        .ok (factor q.registry.registry u / factor q.registry.registry q.units)
      else .error (.domain .dimension) := by
  simp [method_conversion_factor_from, field_units, deref, ne, field_registry,
    method_lock, method_unwrap, method_get_conversion_factor, conversion_factor, method_to_py]
  split <;> rfl

theorem fallback (q p : Q) (h : ¬method_can_add_directly q p.registry p.units) :
    method___add__ q () (.array p) = .ok none ∧ subtract q () (.array p) = .ok none := by
  simp [method___add__, subtract, method_add_sub, field_registry, field_units, h,
    method_NotImplemented]

theorem pointwise (q p : Q) (h : method_can_add_directly q p.registry p.units)
    (len : q.magnitude.length = p.magnitude.length) (k : ℝ)
    (hfactor : method_conversion_factor_from q p.units = .ok k) :
    method___add__ q () (.array p) =
      .ok (some ⟨List.zipWith (· + ·) q.magnitude (p.magnitude.map (· * k)),q.units,q.registry⟩) ∧
    subtract q () (.array p) =
      .ok (some ⟨List.zipWith (· - ·) q.magnitude (p.magnitude.map (· * k)),q.units,q.registry⟩) := by
  by_cases hk : k = 1 <;> simp [method___add__, subtract, method_add_sub, field_registry,
    field_units, h, hfactor, field_magnitude, method_bind, Except.bind, hk,
    method_call_method1, Apply.run, scalar_contract, Except.mapError, broadcast, len, method_downcast_into, wrap_spec] <;> exact ⟨rfl,rfl⟩

theorem singleton (q p : Q) (h : method_can_add_directly q p.registry p.units)
    (value : ℝ) (singleton : p.magnitude = [value]) (len : q.magnitude.length ≠ 1)
    (k : ℝ) (hfactor : method_conversion_factor_from q p.units = .ok k) :
    method___add__ q () (.array p) =
      .ok (some ⟨q.magnitude.map (· + value*k),q.units,q.registry⟩) := by
  by_cases hk : k = 1 <;> simp [method___add__, method_add_sub, field_registry,
    field_units, h, hfactor, field_magnitude, method_bind, Except.bind, hk,
    method_call_method1, Apply.run, broadcast, singleton, len, wrap_spec] <;>
      cases q.magnitude <;> first | rfl | rename_i a xs; cases xs <;> rfl

theorem scalar (q : Q) (v : ℝ) (hs : ¬ Special q.registry.registry q.units)
    (_nz : ∀ x ∈ q.magnitude, x ≠ 0) :
    method___mul__ q () (.number v) = .ok (some ⟨q.magnitude.map (· * v),q.units,q.registry⟩) ∧
    rightMul q () (.number v) = method___mul__ q () (.number v) ∧
    rightDiv q () (.number v) = .ok (some ⟨q.magnitude.map (v / ·),⟨[]⟩ / q.units,q.registry⟩) := by
  have guard : method_ensure_multiplicative q q.units = .ok () := by
    simp [method_ensure_multiplicative, call_ensure_units_multiplicative, field_registry,
      method_lock, method_unwrap, method_is_non_multiplicative, special_iff, hs]
  simp only [rightMul, method___mul__, rightDiv, field_units, guard, Except.bind]
  exact ⟨rfl,trivial,rfl⟩

theorem dimension (q : Q) :
    ∃ d, dim q = .ok d ∧ d.get = Pintrs.dimension q.registry.registry q.units ∧
      dimensionless q = .ok (∀ k, d.get k = 0) := by
  obtain ⟨d,h,v,e⟩ := dimensions q.registry.registry q.units
  refine ⟨d, ?_, e, ?_⟩ <;>
    simp [dim, dimensionless, method_lock, method_unwrap, field_registry, field_units,
      method_get_dimensionality, method_to_py, Except.bind, h, method_is_empty, method_to_string,
      Units.empty_iff d v, Except.mapError]

namespace Router
abbrev Fallback := Q → Argument → Output
abbrev global_NotImplemented : Output := .ok none
abbrev identical (x y : Output) := x = y
abbrev call__raq_to_py {α : Type} := @id α
abbrev call_getattr (q : Q) (f : Fallback) := f q
abbrev field_m (x : Output) : Py Vec :=
  x.bind fun v => match v with
    | some q => .ok (shortMag q ())
    | none => .error .typeError
abbrev field__units_str := label
abbrev field__REGISTRY := @Quantity.registry Vec
abbrev call__PyArrayQuantity (v : Py Vec) (u : Units) (r : Snapshot) : Output :=
  v.map fun xs => some ⟨xs,u,r⟩

def route : Fallback → Fallback → Fallback :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "_make_raq_additive._binop@orig,method_name" using Router
def reflect : Fallback → Fallback :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "_make_raq_binop._binop@method_name" using Router

theorem reflected (f : Fallback) : reflect f = f := rfl

theorem fallback_to_python (q p : Q) (f : Fallback)
    (h : ¬method_can_add_directly q p.registry p.units) :
    route (fun a => method___add__ a ()) f q (.array p) = f q (.array p) ∧
    route (fun a => subtract a ()) f q (.array p) = f q (.array p) := by
  obtain ⟨ha,hb⟩ := fallback q p h
  simp [route, ha, hb, identical, global_NotImplemented, call_getattr, call__raq_to_py]

theorem public_add (q p : Q) (f : Fallback)
    (h : method_can_add_directly q p.registry p.units) (len : q.magnitude.length = p.magnitude.length)
    (k : ℝ) (hfactor : method_conversion_factor_from q p.units = .ok k) :
    route (fun a => method___add__ a ()) f q (.array p) =
      .ok (some ⟨List.zipWith (· + ·) q.magnitude (p.magnitude.map (· * k)),q.units,q.registry⟩) := by
  simp only [route, (pointwise q p h len k hfactor).1, identical, global_NotImplemented, Except.ok.injEq, reduceCtorEq, ite_false]
  rfl
end Router

end
end Pintrs.NativeOps
