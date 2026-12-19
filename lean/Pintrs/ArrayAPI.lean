import Pintrs.Arrays
import Pintrs.Public

namespace Pintrs.ArrayAPI
open Bindings
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 900000

inductive Buffer where
  | real (x : Arrays.Data)
  | complex (width : Nat) (shape : List Nat) (values : List ℂ)

structure Environment extends Arrays.Real.Environment where
  sampled : Buffer → String → String → Result Buffer

structure Array where
  mag : Buffer
  label : String
  reg : Environment

abbrev field__registry := Array.reg
abbrev field__magnitude := Array.mag
abbrev field__units_str := Array.label
abbrev global_np := ()
abbrev method_asarray (_ : Unit) := @id Buffer
abbrev field_complex128 (_ : Unit) := 16
abbrev method_dtype (_ : Unit) := @id Nat
abbrev field_dtype : Buffer → Nat
  | .real _ => 8
  | .complex n _ _ => n
abbrev field_itemsize := @id Nat
abbrev method_iscomplexobj (_ : Unit) : Buffer → Prop
  | .real _ => False
  | .complex .. => True
abbrev keywords_dtype (f : Unit → Buffer → Buffer) (u : Unit) (x : Buffer) (_ : Nat) := f u x
abbrev keywords_copy := @id (Buffer → Nat → Prop → Result Buffer)
abbrev method_astype (x : Buffer) (width : Nat) (_ : Prop) : Result Buffer :=
  match x with
  | .real _ => .ok x
  | .complex _ shape xs => .ok (.complex width shape xs)
abbrev orElse (p : Prop) (q : Unit → Prop) := p ∨ q ()
abbrev exception_DimensionalityError := Error.dimension
def handleThen (caught : Error) (r : Result Buffer) (ok : Buffer → Result Buffer)
    (handler : Error → Result Buffer) : Result Buffer :=
  match r with
  | .ok x => ok x
  | .error e => if e = caught then handler e else .error e
abbrev method__is_non_multiplicative (r : Environment) (s : String) :=
  Public.special r.snapshot s = .ok True
abbrev method__sampled_complex_conversion (q : Array) := q.reg.sampled
abbrev method__get_conversion_factor (r : Environment) := Public.ratio r.snapshot
def method__convert_complex_array (r : Environment) (x : Buffer) (a b : String) : Result Buffer :=
  match x with
  | .complex _ shape xs => (complexArray r.snapshot () xs a b).map (.complex 16 shape)
  | _ => .error .definition
def call__convert_real_magnitude (x : Buffer) (a b : String) (r : Environment) : Result Buffer :=
  match x with
  | .real d => (Arrays.Real.convert d a b r.toEnvironment).map Buffer.real
  | _ => .error .definition

instance : HMul Buffer (Result ℝ) (Result Buffer) where
  hMul x k := k.map fun v => match x with
    | .real d => .real {d with values := d.values.map (· * v)}
    | .complex n shape xs => .complex n shape (xs.map (· * v))

abbrev method__coerce_units (_ : Array) := @id String
abbrev call_ArrayQuantity (x : Result Buffer) (u : String) (r : Environment) :=
  x.map fun d => Array.mk d u r
def method__convert_magnitude : Array → String → Result Buffer :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity._convert_magnitude" using ArrayAPI
def magnitudeAs : Array → String → Result Buffer :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.m_as" using ArrayAPI
def toUnits : Array → String → Unit → Result Array :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.to" using ArrayAPI

theorem agrees (q : Array) (s : String) :
    toUnits q s () = (magnitudeAs q s).map (fun d => ⟨d,s,q.reg⟩) := rfl

theorem ordinary (q : Array) (s : String) (a b : Units)
    (ha : q.reg.snapshot.parse q.label = .ok a) (hb : q.reg.snapshot.parse s = .ok b)
    (oa : ¬Special q.reg.snapshot.registry a) (ob : ¬Special q.reg.snapshot.registry b) :
    magnitudeAs q s = q.mag * Public.ratio q.reg.snapshot q.label s := by
  simp [magnitudeAs, method__coerce_units, method__convert_magnitude, field__registry,
    field__units_str, method__is_non_multiplicative, (Public.classes _ _ _ ha).1,
    (Public.classes _ _ _ hb).1, orElse, oa, ob, field__magnitude, method__get_conversion_factor]

def Nonlinear (r : Environment) (a b : String) :=
  method__is_non_multiplicative r a ∨ method__is_non_multiplicative r b

theorem real_path (r : Environment) (a b : String) (x : Arrays.Data)
    (h : Nonlinear r a b) :
    magnitudeAs ⟨.real x,a,r⟩ b = (Arrays.Real.convert x a b r.toEnvironment).map Buffer.real := by
  unfold Nonlinear at h
  simp [magnitudeAs, method__coerce_units, method__convert_magnitude, field__registry,
    field__units_str, orElse, h, field__magnitude, method_asarray, method_iscomplexobj,
    call__convert_real_magnitude]

theorem complex_path (r : Environment) (a b : String) (xs ys : List ℂ) (shape : List Nat)
    (width : Nat) (hw : width ≤ 16) (h : Nonlinear r a b)
    (ok : complexArray r.snapshot () xs a b = .ok ys) :
    magnitudeAs ⟨.complex width shape xs,a,r⟩ b = .ok (.complex width shape ys) := by
  unfold Nonlinear at h
  simp [magnitudeAs, method__coerce_units, method__convert_magnitude, field__registry,
    field__units_str, orElse, h, field__magnitude, method_asarray, method_iscomplexobj,
    method_dtype, field_complex128, field_itemsize, field_dtype, not_lt.mpr hw,
    method__convert_complex_array, keywords_dtype, ok, handleThen, Except.map, keywords_copy,
    method_astype]

theorem complex_public (r : Environment) (a b : String) (xs : List ℂ) (shape : List Nat)
    (width : Nat) (hw : width ≤ 16) (path : Nonlinear r a b)
    (u v : Units) (ha : r.snapshot.parse a = .ok u) (hb : r.snapshot.parse b = .ok v)
    {s d : Scale} (hu : Denotes r.snapshot.registry u s) (hv : Denotes r.snapshot.registry v d)
    (hs : s.Valid) (hd : d.Valid) (h : dimension r.snapshot.registry u = dimension r.snapshot.registry v)
    (domain : ∀ x ∈ xs, d.acceptsComplex (s.complexPhysical x)) :
    ∃ ys, toUnits ⟨.complex width shape xs,a,r⟩ b () =
      .ok ⟨.complex width shape ys,b,r⟩ ∧ ys.map d.complexPhysical = xs.map s.complexPhysical := by
  obtain ⟨ys,hy,phys⟩ := complex_array_physical r.snapshot a b u v ha hb hu hv hs hd h xs domain
  refine ⟨ys, ?_, phys⟩
  rw [agrees, complex_path r a b xs ys shape width hw path hy]
  rfl

end
end Pintrs.ArrayAPI
