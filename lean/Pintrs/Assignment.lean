import Pintrs.NativeOps
import Pintrs.ArrayAPI

namespace Pintrs.Assignment
open Bindings RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1300000

abbrev Vec := List ℝ
abbrev Scalar := ℝ
inductive Arg where
  | scalar (q : ScalarQuantity)
  | array (q : ArrayQuantity)
  | labeled (convert : Units → Result Vec)
  | raw (xs : Vec)

-- Observe NumPy's final set_item request, before indexing, broadcasting or casting.
structure Write (κ : Type) where
  buffer : Vec
  key : κ
  values : Vec

export Bindings (field_magnitude field_units field_registry method_prepare_conversion
  method_convert method_get_dimensionality method_lock method_unwrap method_to_py
  method_as_array method_mapv method_apply method_into_pyarray)
export Bindings.Native (call_drop method_bind call_convert_array_magnitude)
export NativeOps (method_units_str)
export ScalarOps (method_is_empty call_UnitsContainer_new)
export Numeric (variant_Conversion_Multiplicative)

abbrev method_as_any := @id Vec
abbrev method_extract_PyQuantity : Arg → Result ScalarQuantity
  | .scalar q => .ok q
  | _ => .error .undefined
abbrev method_extract_PyRef_Self : Arg → Result ArrayQuantity
  | .array q => .ok q
  | _ => .error .undefined
abbrev method_hasattr (x : Arg) (s : String) : Result Prop :=
  .ok (s = "_units_str" ∧ ∃ g, x = .labeled g)
abbrev method_import (_ : Unit) (_ : String) : Result Unit := .ok ()
abbrev method_extract (xs : Vec) : Result Vec := .ok xs
class Call (α : Type) (β : outParam Type) where
  run : α → String → β → Result Vec
instance : Call Arg (SingletonTuple Units) where
  run x s a := match x with
    | .labeled g => if s = "m_as" then g a.value else .error .undefined
    | _ => .error .undefined
instance : Call Unit (Arg × String) where
  run _ s a := match a.1 with
    | .raw xs => if s = "asarray" ∧ a.2 = "float64" then .ok xs else .error .undefined
    | _ => .error .undefined
abbrev method_call_method1 {α β : Type} [Call α β] := @Call.run α β _
class Payload (α : Type) where
  values : α → Vec
instance : Payload ℝ := ⟨fun x => [x]⟩
instance : Payload Vec := ⟨id⟩
instance : Payload Arg := ⟨fun x => match x with | .raw xs => xs | _ => []⟩
abbrev method_set_item {κ α : Type} [Payload α] (arr : Vec) (key : κ) (v : α) :
    Result (Write κ) := .ok ⟨arr,key,Payload.values v⟩

def assign {κ : Type} : ArrayQuantity → Unit → κ → Arg → Result (Write κ) :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__setitem__" using Assignment

theorem scalar (q : ArrayQuantity) (key : κ) (p : ScalarQuantity) :
    assign q () key (.scalar p) =
      (Rust.convert q.registry.registry p.magnitude p.units q.units).map
        (fun v => ⟨q.magnitude,key,[v]⟩) := by
  simp only [assign, field_registry, field_magnitude, field_units, method_lock, method_unwrap,
    method_convert, method_to_py, Exceptions.outcome_preserved, id_eq]
  cases Rust.convert q.registry.registry p.magnitude p.units q.units <;> rfl

theorem scalar_physical (q : ArrayQuantity) (key : κ) (p : ScalarQuantity)
    {s d : Scale} (hu : Denotes q.registry.registry p.units s)
    (hv : Denotes q.registry.registry q.units d) (hs : s.Valid) (hd : d.Valid)
    (h : dimension q.registry.registry p.units = dimension q.registry.registry q.units)
    (domain : d.accepts (s.physical p.magnitude)) :
    ∃ v, assign q () key (.scalar p) = .ok ⟨q.magnitude,key,[v]⟩ ∧
        d.physical v = s.physical p.magnitude := by
  obtain ⟨y,hc,he⟩ := convert_physical hu hv hs hd h p.magnitude domain
  exact ⟨y, by rw [scalar,hc]; rfl, he⟩

theorem incompatible (q : ArrayQuantity) (key : κ) (p : ScalarQuantity)
    (h : dimension q.registry.registry p.units ≠ dimension q.registry.registry q.units) :
    assign q () key (.scalar p) = .error .dimension := by
  rw [scalar, reject_incompatible h]
  rfl

theorem native (q : ArrayQuantity) (key : κ) (p : ArrayQuantity) :
    assign q () key (.array p) =
      if equal p.units q.units then .ok ⟨q.magnitude,key,p.magnitude⟩
      else (Rust.method_prepare_conversion q.registry.registry p.units q.units).map
        (fun plan => ⟨q.magnitude,key,p.magnitude.map plan.apply⟩) := by
  simp only [assign, field_registry, field_magnitude, field_units, method_lock, method_unwrap,
    method_prepare_conversion, method_to_py, Exceptions.outcome_preserved, id_eq]
  split
  · rfl
  · cases Rust.method_prepare_conversion q.registry.registry p.units q.units with
    | error => rfl
    | ok plan => cases plan <;> rfl

theorem vector_physical (q : ArrayQuantity) (key : κ) (p : ArrayQuantity)
    {s d : Scale} (hu : Denotes q.registry.registry p.units s)
    (hv : Denotes q.registry.registry q.units d) (hs : s.Valid) (hd : d.Valid)
    (hp : p.units.Valid) (hq : q.units.Valid)
    (h : dimension q.registry.registry p.units = dimension q.registry.registry q.units)
    (domain : ∀ x ∈ p.magnitude, d.accepts (s.physical x)) :
    ∃ ys, assign q () key (.array p) = .ok ⟨q.magnitude,key,ys⟩ ∧
        ys.map d.physical = p.magnitude.map s.physical := by
  rw [native]
  split
  · rename_i he
    rw [QuantityKeys.same_scale hp hq he hu hv]
    exact ⟨_,rfl,rfl⟩
  obtain ⟨plan,hc,he⟩ := prepare_physical hu hv hs hd h
  rw [hc]
  refine ⟨p.magnitude.map plan.apply, rfl, ?_⟩
  rw [List.map_map]
  exact List.map_congr_left fun x hx => he x (domain x hx)


theorem labeled (q : ArrayQuantity) (key : κ) (f : Units → Result Vec) :
    assign q () key (.labeled f) =
      (f q.units).map (fun xs => ⟨q.magnitude,key,xs⟩) := by
  simp only [assign, and_self, Arg.labeled.injEq, exists_eq',
    ite_true, Except.bind, method_call_method1, Call.run, method_units_str, method_lock,
    method_unwrap, field_units, NativeOps.method_format_units, id_eq]
  cases f q.units <;> rfl

theorem raw (q : ArrayQuantity) (key : κ) (xs : Vec) {d : Scale}
    (hv : Denotes q.registry.registry q.units d) (hd : d.Valid)
    (h : ∀ k, dimension q.registry.registry q.units k = 0)
    (domain : ∀ x ∈ xs, d.accepts x) :
    ∃ ys, assign q () key (.raw xs) = .ok ⟨q.magnitude,key,ys⟩ ∧ ys.map d.physical = xs := by
  obtain ⟨a,ha,va,ea⟩ := dimensions q.registry.registry q.units
  have empty := (Units.empty_iff a va).mpr (by rw [ea]; exact h)
  have zero : Denotes q.registry.registry call_UnitsContainer_new (.linear 1) := by
    change Denotes _ ⟨[]⟩ _
    simpa [factor] using Denotes.linear (r := q.registry.registry) (u := ⟨[]⟩)
      (by simp [Special])
  have same : dimension q.registry.registry call_UnitsContainer_new =
      dimension q.registry.registry q.units := by
    funext k
    rw [h]
    rfl
  obtain ⟨plan,hp,he⟩ := prepare_physical zero hv one_ne_zero hd same
  refine ⟨xs.map plan.apply, ?_, ?_⟩
  · simp [assign, Except.bind, method_to_py, method_lock, method_unwrap,
      field_registry, field_units, field_magnitude, method_get_dimensionality, ha,
      method_is_empty, empty, method_prepare_conversion, hp,
      method_call_method1, Call.run, method_mapv, method_apply,
      method_into_pyarray, method_as_array, method_set_item, Payload.values]
    cases plan with
    | viaRoot => rfl
    | times f =>
      by_cases hf : f = 1
      · subst f
        simp [Plan.apply]
        change xs = xs.map (fun x => x * 1)
        simp
      · simp [hf]
  · rw [List.map_map]
    simpa [Function.comp_def, Scale.physical] using List.map_congr_left
      (l := xs) (f := fun x => d.physical (plan.apply x)) (g := id)
      (fun x hx => by simpa [Scale.physical] using he x (by simpa [Scale.physical] using domain x hx))

namespace Python
open ArrayAPI
export ArrayAPI (global_np method_asarray method__convert_magnitude orElse
  method__is_non_multiplicative method__get_conversion_factor)
abbrev isNone {α : Type} (_ : α) := False
abbrev global_list := ()
abbrev global_tuple := ()
abbrev global_float := ()
abbrev call_isinstance (_ : Buffer) (_ : Unit × Unit) := False
abbrev keywords_dtype (f : Unit → Buffer → Buffer) (u : Unit) (x : Buffer) (_ : Unit) := f u x
abbrev call_ArrayQuantity := ArrayAPI.Array.mk
local instance : Coe Buffer (Result Buffer) := ⟨Except.ok⟩

def align : Buffer → String → String → Environment → Result Buffer :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "_convert_mag" using Python

theorem delegated (r : Environment) (x : Buffer) (a b : String) (ne : a ≠ b)
    (h : Nonlinear r a b) :
    align x a b r = ArrayAPI.magnitudeAs ⟨x,a,r⟩ b := by
  unfold Nonlinear at h
  simp [align, orElse, isNone, h, ne, method_asarray, call_ArrayQuantity,
    ArrayAPI.magnitudeAs, method__coerce_units]

namespace Store
open ArrayAPI
abbrev andThen (x : Prop) (y : Unit → Prop) := x ∧ y ()
abbrev method_Unit (r : Environment) (s : String) := (r,s)
abbrev field_dimensionless (x : Environment × String) :=
  ∃ u, x.1.snapshot.parse x.2 = .ok u ∧ ∀ k, dimension x.1.snapshot.registry u k = 0
abbrev call_bool := @id Prop
class Null (α : Type) where
  test : α → Prop
instance : Null (Option String) := ⟨fun x => x = none⟩
instance : Null String := ⟨fun _ => False⟩
instance : Null Environment := ⟨fun _ => False⟩
abbrev isNone {α : Type} [Null α] := @Null.test α _
local instance : Coe (Option String) String := ⟨fun s => s.getD ""⟩
def call__bare_src : Option String → String → Environment → String :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "_bare_src" using Store

abbrev Operand := Buffer × Option String
abbrev method__get_other_mag_and_units (_ : ArrayAPI.Array) := @id Operand
export ArrayAPI (field__magnitude field__registry field__units_str)
abbrev call__convert_mag := align
def method__operand_in_self_units : ArrayAPI.Array → Operand → Result Buffer :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity._operand_in_self_units" using Store
abbrev setItem {κ : Type} (value : Result Buffer) (x : Buffer) (k : κ) :=
  value.map fun v => (x,k,v)
def store {κ : Type} : ArrayAPI.Array → κ → Operand → Result (Buffer × κ × Buffer) :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.__setitem__" using Store

theorem named (a b : String) (r : Environment) :
    call__bare_src (some a) b r = a := by
  simp [call__bare_src, isNone, Null.test]

theorem bare (r : Environment) (b : String) :
    call__bare_src none b r =
      if field_dimensionless (r,b) then "dimensionless" else b := by
  simp [call__bare_src, andThen, isNone, Null.test, call_bool, method_Unit]

theorem physical (q : ArrayAPI.Array) (k : κ) (x : Arrays.Data) (src : Option String)
    (a : String) (ha : call__bare_src src q.label q.reg = a)
    (ne : a ≠ q.label) (path : Nonlinear q.reg a q.label)
    (u v : Units) (hu : q.reg.snapshot.parse a = .ok u) (hv : q.reg.snapshot.parse q.label = .ok v)
    {s d : Scale} (hs : Denotes q.reg.snapshot.registry u s)
    (hd : Denotes q.reg.snapshot.registry v d) (vs : s.Valid) (vd : d.Valid)
    (h : dimension q.reg.snapshot.registry u = dimension q.reg.snapshot.registry v)
    (domain : ∀ t ∈ x.values, d.accepts (s.physical t)) :
    ∃ ys, store q k (.real x,src) = .ok (q.mag,k,.real ⟨x.shape,ys⟩) ∧
        ys.map d.physical = x.values.map s.physical := by
  obtain ⟨ys,hy,phys⟩ := real_array_physical q.reg.snapshot a q.label u v hu hv hs hd vs vd h x.values domain
  refine ⟨ys,?_,phys⟩
  change (align (.real x) (call__bare_src src q.label q.reg) q.label q.reg).map _ = _
  rw [ha, delegated _ _ _ _ ne path, real_path _ _ _ _ path, Arrays.Real.success _ _ _ _ _ hy]
  rfl
end Store
end Python

end
end Pintrs.Assignment
