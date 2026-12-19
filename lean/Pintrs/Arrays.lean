import Pintrs.Bridge

namespace Pintrs.Arrays
open Bindings
open scoped Classical
set_option linter.style.nameCheck false
noncomputable section

structure Data where
  shape : List Nat
  values : List ℝ

namespace Real
structure Environment where
  snapshot : Snapshot
  fallback : ℝ → String → String → ℝ

abbrev method__convert_array (r : Environment) (xs : Data) (a b : String) : Result Data :=
  (realArray r.snapshot () xs.values a b).map (fun vs => { xs with values := vs })
abbrev global_np := ()
abbrev global_float := ()
abbrev method_asarray (_ : Unit) (d : Data) (_ : Unit) := d
abbrev keywords_dtype := @id (Unit → Data → Unit → Data)
abbrev handle := @PyO3.handle Error Data _
abbrev exception_DimensionalityError := Error.dimension
abbrev field_size (d : Data) := d.values ≠ []
abbrev field_shape := Data.shape
abbrev method_ravel := Data.values
abbrev listMap := fun (xs : List ℝ) (f : ℝ → ℝ) => xs.map f
abbrev method_Quantity := Environment.fallback
abbrev method_to (f : String → ℝ) := f
abbrev field_magnitude := @id ℝ
abbrev call_float := @id ℝ
abbrev method_array (_ : Unit) := @id (List ℝ)
abbrev method_reshape (xs : List ℝ) (shape : List Nat) : Result Data := .ok ⟨shape,xs⟩

def convert : Data → String → String → Environment → Result Data :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "_convert_real_magnitude" using Real

theorem success (x : Data) (a b : String) (r : Environment) (ys : List ℝ)
    (h : realArray r.snapshot () x.values a b = .ok ys) :
    convert x a b r = .ok ⟨x.shape,ys⟩ := by
  simp only [convert, method__convert_array, keywords_dtype, method_asarray, id_eq, h]
  rfl

theorem fallback (x : Data) (a b : String) (r : Environment)
    (h : realArray r.snapshot () x.values a b = .error .dimension) :
    convert x a b r = if x.values = [] then .error .dimension else
      .ok ⟨x.shape,x.values.map fun v => r.fallback v a b⟩ := by
  simp [convert, method__convert_array, h, Except.map, handle, PyO3.handle,
    exception_DimensionalityError, field_size]

theorem propagate (x : Data) (a b : String) (r : Environment) (e : Error)
    (h : realArray r.snapshot () x.values a b = .error e) (he : e ≠ .dimension) :
    convert x a b r = .error e := by
  simp only [convert, method__convert_array, keywords_dtype, method_asarray, id_eq, h]
  exact PyO3.propagate he _

end Real

structure Environment where
  coerce : String → Result String
  convert : Data → String → String → Result Data
  construct : String → Result Units

structure Array where
  reg : Environment
  mag : Data
  label : String
  obj : Units

abbrev field__registry := Array.reg
abbrev field__magnitude := Array.mag
abbrev field__units_str := Array.label
abbrev field__unit_obj := Array.obj
abbrev field_shape := Data.shape
abbrev field_ndim (d : Data) := d.shape.length
abbrev call_int := @id Nat
abbrev method_Unit := Environment.construct
abbrev method__coerce_units (x : Array) := x.reg.coerce
abbrev method__convert_magnitude (x : Array) := x.reg.convert x.mag x.label
abbrev set__magnitude (x : Array) (d : Data) := {x with mag := d}
abbrev set__units_str (x : Array) (s : String) := {x with label := s}
abbrev set__unit_obj (x : Array) (u : Units) := {x with obj := u}

def update : Array → String → Result Unit × Array :=
  pythonStateFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.ito" using Arrays

def magnitude : Array → Data :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.magnitude" using Arrays
def shortMag : Array → Data :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.m" using Arrays
def units : Array → Units :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.units" using Arrays
def shortUnit : Array → Units :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.u" using Arrays
def label : Array → String :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.units_str" using Arrays
def registry : Array → Environment :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity._REGISTRY" using Arrays
def shape : Array → List Nat :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.shape" using Arrays
def rank : Array → Nat :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.ndim" using Arrays

theorem atomic (x : Array) (s : String) :
    update x s =
      match x.reg.coerce s with
      | .error e => (.error e,x)
      | .ok name =>
        match x.reg.convert x.mag x.label name with
        | .error e => (.error e,x)
        | .ok y =>
          match x.reg.construct name with
          | .error e => (.error e,x)
          | .ok u => (.ok (),⟨x.reg,y,name,u⟩) := by
  simp only [update, method__coerce_units, method__convert_magnitude,
    field__registry, method_Unit, RustFragment.Fold.bindStateResult]
  cases x.reg.coerce s with
  | error => rfl
  | ok a =>
    dsimp only
    cases x.reg.convert x.mag x.label a with
    | error => rfl
    | ok => dsimp only; cases x.reg.construct a <;> rfl

theorem unchanged (x : Array) (s : String) (e : Error)
    (h : (update x s).1 = .error e) : (update x s).2 = x := by
  rw [atomic] at *
  split at * <;> first | rfl | split at * <;> first | rfl | split at * <;> simp_all

theorem physical (x : Array) (s name : String) (r : Real.Environment)
    (path : x.reg.convert = fun d a b => Real.convert d a b r)
    (co : x.reg.coerce s = .ok name) (u v : Units)
    (ha : r.snapshot.parse x.label = .ok u) (hb : r.snapshot.parse name = .ok v)
    (ctor : x.reg.construct name = .ok v)
    {src dst : Scale} (hu : Denotes r.snapshot.registry u src)
    (hv : Denotes r.snapshot.registry v dst) (hs : src.Valid) (hd : dst.Valid)
    (h : dimension r.snapshot.registry u = dimension r.snapshot.registry v)
    (domain : ∀ a ∈ x.mag.values, dst.accepts (src.physical a)) :
    ∃ y, update x s = (.ok (),y) ∧ registry y = registry x ∧ units y = v ∧
        label y = name ∧ shape y = shape x ∧ rank y = rank x ∧ shortMag y = magnitude y ∧
        shortUnit y = units y ∧ (magnitude y).values.map dst.physical =
          (magnitude x).values.map src.physical := by
  obtain ⟨ys,hy,phys⟩ := real_array_physical r.snapshot _ _ _ _ ha hb hu hv hs hd h _ domain
  refine ⟨⟨x.reg,⟨x.mag.shape,ys⟩,name,v⟩, ?_, rfl,rfl,rfl,rfl,rfl,rfl,rfl,phys⟩
  rw [atomic, co]
  simp only [path, Real.success _ _ _ _ _ hy, ctor]

end
end Pintrs.Arrays
