import Pintrs.Calls
import Pintrs.Iteration

namespace Pintrs.Views
open Bindings RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 650000

export Bindings (field_magnitude field_units field_registry method_lock method_unwrap
  method_parse_unit_expr method_get_dimensionality method_to_py call_Arc_clone call_drop)
export NativeOps (method_bind method_unbind method_into_any method_clone call_PyQuantity_from_parts)

namespace Index
open ScalarOps NativeOps
export Views (field_magnitude field_units field_registry call_Arc_clone method_bind
  method_unbind method_into_any method_clone call_PyQuantity_from_parts)
export NativeOps (method_extract method_downcast_into)
abbrev Selected := ScalarQuantity ⊕ ArrayQuantity
abbrev method_into_pyobject (q : ScalarQuantity) (_ : Unit) : Py Selected := .ok (.inl q)
abbrev method_call_method1 (xs : Vec) (op : String) (key : SingletonTuple (Vec → Py Value)) :=
  if op = "__getitem__" then key.value xs else .error .invalid
abbrev method_downcast := method_downcast_into
abbrev method_is_ok (v : Py Vec) := ∃ xs, v = .ok xs
abbrev method_wrap (q : ArrayQuantity) (py : Unit) (v : Vec) (u : Units) : Py Selected :=
  (NativeOps.method_wrap q py v u).bind (fun o => match o with
    | none => .error .typeError
    | some a => .ok (.inr a))
def select : ArrayQuantity → Unit → (Vec → Py Value) → Py Selected :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::__getitem__" using Index

theorem selected (q : ArrayQuantity) (key : Vec → Py Value) :
    select q () key = (key q.magnitude).map (fun
      | .scalar x => .inl ⟨x,q.units,q.registry⟩
      | .vec xs => .inr ⟨xs,q.units,q.registry⟩) := by
  cases h : key q.magnitude with
  | error =>
    simp [select, method_call_method1, field_magnitude, method_bind, h, Except.bind, Except.map]
  | ok v =>
    cases v <;>
      simp [select, method_call_method1, field_magnitude, method_bind, h, Except.bind, Except.map,
        method_downcast, method_downcast_into, method_is_ok, Index.method_wrap,
        wrap_spec] <;> rfl
end Index

variable [Catalog.Data] [Rendering.Numbers]
export DisplayAPI (method_format_units)
export UnitAPI (method_extract_String method_extract_PyUnit)
abbrev call_Some := @some String
def compatible : ArrayQuantity → UnitAPI.Arg → Result Prop :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::is_compatible_with" using Views

theorem compatible_text (q : ArrayQuantity) (s : String) (v : Units)
    (h : q.registry.parse s = .ok v) :
    compatible q (.text s) =
      .ok (dimension q.registry.registry q.units = dimension q.registry.registry v) := by
  obtain ⟨du,eu,vu,gu⟩ := dimensions q.registry.registry q.units
  obtain ⟨dv,ev,vv,gv⟩ := dimensions q.registry.registry v
  have eq : equal du dv ↔ dimension q.registry.registry q.units =
      dimension q.registry.registry v := by
    rw [Units.equal_iff vu vv, ← gu, ← gv, funext_iff]
  simp [compatible, method_lock, method_unwrap, field_registry,
    field_units, method_get_dimensionality, method_parse_unit_expr, h, method_to_py,
    Except.bind, eu, ev, eq, call_Some]

theorem compatible_unit (q : ArrayQuantity) (u : Public.UnitObject) :
    compatible q (.unit u) = compatible q (.text (DisplayAPI.strUnit u)) ∧
    compatible q .other = .ok False := ⟨rfl,rfl⟩

section
variable [Objects.Cache]
export Objects (method__registry)
export Calls (method_import method_getattr)
abbrev Shape := List Int
abbrev Tensor := List ℝ × Shape
abbrev Request := (String × String) × Tensor × String × Objects.Wrapper
class Numpy where
  reshape : List ℝ → Shape → Result Tensor
variable [Numpy]
abbrev method_call_method1 (xs : List ℝ) (op : String) (shape : SingletonTuple Shape) :
    Result Tensor :=
  if op = "reshape" then Numpy.reshape xs shape.value else .error .undefined
abbrev method_call1 (cls : String × String) (args : Tensor × String × Objects.Wrapper) :
    Result Request := .ok (cls,args)
def reshape : ArrayQuantity → Unit → Shape → Result Request :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::reshape" using Views

theorem reshaped (q : ArrayQuantity) (shape : Shape) :
    reshape q () shape = (Numpy.reshape q.magnitude shape).map
      (fun data => (("pintrs.numpy_support","ArrayQuantity"), data, Rendering.notationFor q.units id,
        (Objects.Cache.get q).getD (Objects.fresh q.registry none))) := by
  rw [← (Rendering.formats q.units (Catalog.Data.catalog q.registry)).2.1]
  cases h : Numpy.reshape q.magnitude shape <;>
    simp [reshape, method_bind, method_call_method1, field_magnitude, h, Except.bind,
      Except.map, method_getattr, Objects.array_reference]
end
end
end Pintrs.Views
