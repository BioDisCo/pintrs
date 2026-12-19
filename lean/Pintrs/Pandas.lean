import Pintrs.ArrayAPI

namespace Pintrs.Pandas
open Bindings ArrayAPI
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000

structure Dtype where
  units : String
  registry : Environment

abbrev field__registry := Dtype.registry
abbrev field__units := Dtype.units
def label : Dtype → String :=
  pythonTypedFromFile% "../../python/pintrs/pandas_support.py" "PintDtype.units" using Pandas
def registry : Dtype → Environment :=
  pythonTypedFromFile% "../../python/pintrs/pandas_support.py" "PintDtype.registry" using Pandas
abbrev field_units := label
abbrev field_registry := registry
abbrev field__dtype (q : ArrayAPI.Array) := Dtype.mk q.label q.reg
abbrev field__data := ArrayAPI.Array.mag
abbrev call_PintDtype := Dtype.mk
abbrev call_PintArray (data : Result Buffer) (d : Dtype) :=
  data.map fun x => ArrayAPI.Array.mk x d.units d.registry
abbrev keywords_dtype := @id (Result Buffer → Dtype → Result ArrayAPI.Array)
export ArrayAPI (method__is_non_multiplicative orElse call__convert_real_magnitude
  method__get_conversion_factor)

def convert : ArrayAPI.Array → String → Result ArrayAPI.Array :=
  pythonTypedFromFile% "../../python/pintrs/pandas_support.py" "PintArray.to" using Pandas

theorem agrees (r : Environment) (a b : String) (x : Arrays.Data) :
    convert ⟨.real x,a,r⟩ b = ArrayAPI.toUnits ⟨.real x,a,r⟩ b () := by
  by_cases h : Nonlinear r a b
  · rw [ArrayAPI.agrees,real_path _ _ _ _ h]
    unfold Nonlinear at h
    simp [convert, field_registry, registry, field__registry, field_units, label,
      field__units, orElse, h, keywords_dtype, call_PintArray, call_PintDtype,
      call__convert_real_magnitude]
  · unfold Nonlinear at h
    simp only [ArrayAPI.agrees, ArrayAPI.magnitudeAs, id_eq, method__coerce_units, method__convert_magnitude,
      ArrayAPI.field__registry, field__units_str, orElse, h, ite_false, field__magnitude,
      convert, field_registry, registry, field__registry, field_units, label,
      field__units, keywords_dtype, call_PintArray, call_PintDtype]

/-- Every element of a real pandas column takes the same physical value
after conversion. This includes the linear shortcut on the Python side. -/
theorem physical (r : Environment) (a b : String) (x : Arrays.Data) (u v : Units)
    (ha : r.snapshot.parse a = .ok u) (hb : r.snapshot.parse b = .ok v)
    {src dst : Scale} (hu : Denotes r.snapshot.registry u src)
    (hv : Denotes r.snapshot.registry v dst) (hs : src.Valid) (hd : dst.Valid)
    (dim : dimension r.snapshot.registry u = dimension r.snapshot.registry v)
    (domain : ∀ z ∈ x.values, dst.accepts (src.physical z)) :
    ∃ ys, convert ⟨.real x,a,r⟩ b = .ok ⟨.real ⟨x.shape,ys⟩,b,r⟩ ∧
      ys.map dst.physical = x.values.map src.physical := by
  rw [agrees, ArrayAPI.agrees]
  by_cases h : Nonlinear r a b
  · obtain ⟨ys,hy,phys⟩ := real_array_physical r.snapshot _ _ _ _ ha hb hu hv hs hd dim _ domain
    refine ⟨ys,?_,phys⟩
    rw [real_path _ _ _ _ h, Arrays.Real.success _ _ _ _ _ hy]
    rfl
  · simp [Nonlinear, method__is_non_multiplicative, (Public.classes _ _ _ ha).1,
      (Public.classes _ _ _ hb).1] at h
    rw [ordinary _ _ _ _ ha hb h.1 h.2, (Public.compatibility _ _ _ _ _ ha hb).2.1, ite_eq_left dim]
    rw [(scale_of hu).2 h.1, (scale_of hv).2 h.2]
    rw [(scale_of hv).2 h.2] at hd
    change factor r.snapshot.registry v ≠ 0 at hd
    refine ⟨x.values.map (· * (factor r.snapshot.registry u / factor r.snapshot.registry v)),
      rfl,?_⟩
    rw [List.map_map]
    apply List.map_congr_left
    intro z _
    simp only [Function.comp_apply,Scale.physical]
    field_simp

namespace Take

abbrev Cells := List (Option ℝ)
structure Column where
  data : Cells
  dtype : Dtype

abbrev field__dtype := Column.dtype
abbrev field__data := Column.data
export Pandas (field_registry)
abbrev field_units (d : Dtype) := label d
def units : Column → String :=
  pythonTypedFromFile% "../../python/pintrs/pandas_support.py" "PintArray.units" using Take
def dtype : Column → Dtype :=
  pythonTypedFromFile% "../../python/pintrs/pandas_support.py" "PintArray.dtype" using Take
def reg : Column → Environment :=
  pythonTypedFromFile% "../../python/pintrs/pandas_support.py" "PintArray.registry" using Take

theorem metadata (x : Column) :
    units x = x.dtype.units ∧ dtype x = x.dtype ∧ reg x = x.dtype.registry :=
  ⟨rfl,rfl,rfl⟩

namespace Public

inductive Failure where
  | invalidIndex | outOfBounds | conversion (cause : Option Error)
inductive Fill where
  | bare (value : Option ℝ)
  | quantity (value : ScalarQuantity)
  | failed (cause : Option Error)
abbrev field_units := units
export Take (field__data field__dtype)
abbrev andThen (p : Prop) (q : Unit → Prop) := p ∧ q ()
abbrev call_hasattr (x : Fill) (key : String) : Prop :=
  key = "magnitude" ∧ match x with | .quantity _ => True | _ => False
class Context where
  current : Bridge.State
variable [Context]

abbrev method_to (x : Fill) (u : String) : Bridge.Output :=
  match x with
  | .quantity q => Bridge.via Context.current q (.ok u)
  | _ => .error none
abbrev field_magnitude : Bridge.Output → Fill
  | .ok q => .bare (some q.magnitude)
  | .error e => .failed e

abbrev global_pd := ()
abbrev field_api := @id Unit
abbrev field_extensions := @id Unit

/-- Contract of pandas.api.extensions.take on one-dimensional real data.
Missing cells and missing indices are different. -/
def gather (data : Cells) (indices : List Int) (allow : Prop) (fill : Option ℝ) :
    Except Failure Cells :=
  if allow ∧ ∃ i ∈ indices, i < -1 then .error .invalidIndex
  else if ∀ i ∈ indices, i < data.length ∧ (allow ∨ -(data.length : Int) ≤ i) then
    .ok (indices.map fun i =>
      if allow ∧ i = -1 then fill
      else data[if i < 0 then ((data.length : Int) + i).toNat else i.toNat]?.join)
  else .error .outOfBounds

def method_take (_ : Unit) (data : Cells) (indices : List Int) (allow : Prop)
    (fill : Fill) : Except Failure Cells :=
  if allow then
    match fill with
    | .failed e => .error (.conversion e)
    | .bare x => gather data indices allow x
    | .quantity _ => .error (.conversion none)
  else gather data indices allow none
abbrev keywords_allow_fill_fill_value := @id (Unit → Cells → List Int → Prop → Fill → Except Failure Cells)
abbrev call_PintArray (data : Except Failure Cells) (d : Dtype) :=
  data.map fun cells => Column.mk cells d
abbrev keywords_dtype := @id (Except Failure Cells → Dtype → Except Failure Column)

def take : Column → List Int → Prop → Fill → Except Failure Column :=
  pythonTypedFromFile% "../../python/pintrs/pandas_support.py" "PintArray.take" using Public

theorem no_fill (x : Column) (indices : List Int) (fill : Fill) :
    take x indices False fill = call_PintArray (gather x.data indices False none) x.dtype := by
  unfold take
  rw [ite_eq_right (fun h => h.1)]
  change call_PintArray (method_take () x.data indices False fill) x.dtype = _
  unfold method_take
  rw [ite_false]

theorem invalid (x : Column) (indices : List Int) (fill : Option ℝ)
    (bad : ∃ i ∈ indices, i < -1) :
    take x indices True (.bare fill) = .error .invalidIndex := by
  unfold take
  rw [ite_eq_right (fun h => h.2.2)]
  change call_PintArray (method_take () x.data indices True (.bare fill)) x.dtype = _
  unfold method_take
  rw [ite_true]
  change call_PintArray (gather x.data indices True fill) x.dtype = _
  unfold gather
  rw [ite_eq_left ⟨trivial,bad⟩]
  rfl

private theorem enter (x : Column) (indices : List Int) (q : ScalarQuantity) :
    take x indices True (.quantity q) =
      call_PintArray (method_take () x.data indices True
        (field_magnitude (Bridge.via Context.current q (.ok x.dtype.units)))) x.dtype := by
  unfold take
  rw [ite_eq_left (show andThen True (fun _ => call_hasattr (.quantity q) "magnitude")
    from ⟨trivial,rfl,trivial⟩)]
  rfl

theorem failed (x : Column) (indices : List Int) (q : ScalarQuantity) (err : Option Error)
    (h : Bridge.via Context.current q (.ok x.dtype.units) = .error err) :
    take x indices True (.quantity q) = .error (.conversion err) := by
  rw [enter,h]
  unfold method_take
  rw [ite_true]
  rfl

theorem physical (x : Column) (indices : List Int) (q : ScalarQuantity)
    (bounds : ∀ i ∈ indices, -1 ≤ i ∧ i < x.data.length)
    (v : Units) (parse : q.registry.parse x.dtype.units = .ok v)
    {src dst : Scale} (hu : Denotes q.registry.registry q.units src)
    (hv : Denotes q.registry.registry v dst) (hs : src.Valid) (hd : dst.Valid)
    (dim : dimension q.registry.registry q.units = dimension q.registry.registry v)
    (domain : dst.accepts (src.physical q.magnitude)) :
    ∃ y, dst.physical y = src.physical q.magnitude ∧
      take x indices True (.quantity q) =
        .ok ⟨indices.map (fun i => if i = -1 then some y else x.data[i.toNat]?.join),x.dtype⟩ := by
  obtain ⟨y,converted,he⟩ := Bridge.physical Context.current q _ v parse hu hv hs hd dim domain
  refine ⟨y,he,?_⟩
  have lower : ¬∃ i ∈ indices, i < -1 := by
    rintro ⟨i,hi,bad⟩
    exact (not_lt.mpr (bounds _ hi).1) bad
  have upper : ∀ i ∈ indices, i < x.data.length := fun i hi => (bounds i hi).2
  rw [enter,converted]
  unfold method_take
  rw [ite_true]
  change call_PintArray (gather x.data indices True (some y)) x.dtype = _
  unfold gather
  rw [ite_eq_right (fun h => lower h.2),
    ite_eq_left (fun i hi => ⟨upper i hi, Or.inl trivial⟩)]
  simp only [call_PintArray, Except.map, true_and, Except.ok.injEq, Column.mk.injEq, and_true]
  apply List.map_congr_left
  intro i hi
  have := (bounds i hi).1
  split <;> first | rfl | split <;> first | omega | rfl

end Public
end Take

end
end Pintrs.Pandas
