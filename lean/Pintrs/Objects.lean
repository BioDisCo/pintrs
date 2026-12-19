import Pintrs.Constructors
import Pintrs.DisplayAPI
import Pintrs.NativeOps

namespace Pintrs.Objects
open Bindings RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 650000

structure Wrapper where
  inner : Snapshot
  kwargs : Option Nat
  config : Option Nat
  contexts : Option Nat
  initialized : Prop

def fresh (r : Snapshot) (options : Option Nat) : Wrapper := ⟨r,options,none,none,False⟩

inductive Class where
  | registry | unit | quantity

export Bindings (field_magnitude field_units field_registry method_to_py method_lock method_unwrap
  method_parse_unit_expr call_Arc_clone call_OnceCell_new
  record_PyQuantity_magnitude_units_registry_cached_dim_cached_registry_obj)
export Public (record_PyUnit_units_registry_cached_registry_obj)
export NativeOps (method_clone_ref method_into_any method_unbind)
export ScalarOps (method_clone)
abbrev method_into_pyobject (r : Wrapper) (_ : Unit) : Result Wrapper := .ok r
abbrev method_get := @id (Option Wrapper)
abbrev method_set (_ : Option Wrapper) (_ : Wrapper) := ()
abbrev record_PyUnitRegistry_inner__init_kwargs__config__contexts__initialized := Wrapper.mk
abbrev field_cached_dim (_ : ScalarQuantity) := ()
abbrev field__init_kwargs := Wrapper.kwargs
abbrev method_as_ref := @id (Option Nat)
abbrev method_map (x : Option Nat) (f : Nat → Nat) := x.map f
abbrev method_get_type_PyUnitRegistry (_ : Unit) := Class.registry
abbrev method_get_type_PyQuantity (_ : Unit) := Class.quantity
abbrev method_get_type_PyUnit (_ : Unit) := Class.unit
abbrev call_Python_with_gil {α : Type} (f : Unit → α) := f ()
abbrev call_Vec_new : List String := []

def call_registry_pyobject : Unit → Snapshot → Option Wrapper → Result Wrapper :=
  rustFoldFromFile% "../../src/lib.rs" "registry_pyobject" using Objects
def cloneScalar : ScalarQuantity → ScalarQuantity :=
  rustFoldFromFile% "../../src/lib.rs" "PyQuantity::Clone::clone" using Objects
def cloneUnit : Public.UnitObject → Public.UnitObject :=
  rustFoldFromFile% "../../src/lib.rs" "PyUnit::Clone::clone" using Objects
def systems : Public.UnitObject → List String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::systems" using Objects
def registryArgs : Wrapper → Unit → Result (Class × SingletonTuple (Option Nat)) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::__reduce__" using Objects

theorem copies (q : ScalarQuantity) (u : Public.UnitObject) :
    cloneScalar q = q ∧ cloneUnit u = u ∧ systems u = [] := ⟨rfl,rfl,rfl⟩

theorem registry_reference (r : Snapshot) (cached : Option Wrapper) :
    call_registry_pyobject () r cached = .ok (cached.getD (fresh r none)) := by
  cases cached <;> rfl

class Cache where
  get : {α : Type} → Quantity α → Option Wrapper
variable [Cache]
abbrev field_cached_registry_obj {α : Type} := @Cache.get _ α
def scalarRegistry : ScalarQuantity → Unit → Result Wrapper :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::_registry" using Objects
def unitRegistry : Public.UnitObject → Unit → Result Wrapper :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::_registry" using Objects
def method__registry : ArrayQuantity → Unit → Result Wrapper :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::_registry" using Objects
def arrayRegistry : ArrayQuantity → Unit → Result Wrapper :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::_REGISTRY" using Objects

theorem array_reference (a : ArrayQuantity) :
    method__registry a () = .ok ((Cache.get a).getD (fresh a.registry none)) :=
  registry_reference _ _

theorem references (q : ScalarQuantity) (u : Public.UnitObject) (a : ArrayQuantity) :
    scalarRegistry q () = .ok ((Cache.get q).getD (fresh q.registry none)) ∧
    unitRegistry u () = .ok ((Cache.get u).getD (fresh u.registry none)) ∧
    arrayRegistry a () = .ok ((Cache.get a).getD (fresh a.registry none)) ∧
    method__registry a () = arrayRegistry a () :=
  ⟨registry_reference _ _, registry_reference _ _, array_reference a, rfl⟩

section
variable [Constructors.DefaultRegistry]
export Constructors (call_RustRegistry_new call_Arc_new call_Mutex_new)
def newRegistry : Unit → Option Nat → Result Wrapper :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::new" using Objects
abbrev call_Self_new := call_RustRegistry_new
abbrev method_expect (r : Result Snapshot) (_ : String) := r.toOption
def defaultRegistry : Option Snapshot :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::Default::default" using Objects

omit [Cache] in
theorem constructed (r : Snapshot) (h : Constructors.DefaultRegistry.make = .ok r)
    (kwargs : Option Nat) :
    defaultRegistry = some r ∧ newRegistry () kwargs = .ok (fresh r kwargs) ∧
    registryArgs (fresh r kwargs) () = .ok (.registry,⟨kwargs⟩) := by
  cases kwargs <;> simp only [defaultRegistry, method_expect, call_Self_new, newRegistry,
    call_RustRegistry_new, method_to_py, Exceptions.outcome_preserved, h, Except.bind] <;>
      exact ⟨rfl,rfl,rfl⟩
end

section
variable [Catalog.Data] [Rendering.Numbers]
export DisplayAPI (method_format_units)
def scalarArgs : ScalarQuantity → Result (Class × ℝ × String) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__reduce__" using Objects
def unitArgs : Public.UnitObject → Result (Class × SingletonTuple String) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::__reduce__" using Objects

omit [Cache] in
theorem arguments (q : ScalarQuantity) (u : Public.UnitObject) :
    scalarArgs q = .ok (.quantity,q.magnitude,Rendering.notationFor q.units id) ∧
    unitArgs u = .ok (.unit,⟨Rendering.notationFor u.units id⟩) := by
  rw [← (Rendering.formats q.units (Catalog.Data.catalog q.registry)).2.1,
      ← (Rendering.formats u.units (Catalog.Data.catalog u.registry)).2.1]
  exact ⟨rfl,rfl⟩
end

namespace Array
export NativeOps (method_bind method_unbind method_into_any record_PyArrayQuantity_magnitude_units_registry_cached_registry_obj)
export Bindings (field_inner field_magnitude method_to_py method_lock method_unwrap
  method_parse_unit_expr call_Arc_clone call_OnceCell_new)
export Constructors (call_RustRegistry_new call_Mutex_new call_Arc_new)
export ScalarOps (method_clone)
abbrev method_downcast := @id (Result (List ℝ))
abbrev method_borrow := @id Snapshot
abbrev method_as_any := @id Snapshot
abbrev method_set (_ : Unit) (_ : Snapshot) := ()
abbrev method_to_owned := @id (List ℝ)
abbrev method_dtype (_ : List ℝ) := "float64"
def dtype : ArrayQuantity → Unit → Result String :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::dtype" using Array

variable [Constructors.DefaultRegistry]
def new : Unit → Result (List ℝ) → String → Option Snapshot → Result ArrayQuantity :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::new" using Array

omit [Cache] in
theorem with_registry (xs : List ℝ) (s : String) (r : Snapshot) (u : Units)
    (h : r.parse s = .ok u) :
    new () (.ok xs) s (some r) = .ok ⟨xs,u,r⟩ ∧ dtype ⟨xs,u,r⟩ () = .ok "float64" := by
  simp only [new, method_downcast, id_eq, Except.bind, method_lock, method_unwrap,
    field_inner, method_borrow, call_Arc_clone, method_parse_unit_expr, method_to_py,
    Exceptions.outcome_preserved, h]
  exact ⟨trivial,rfl⟩

omit [Cache] in
theorem with_default (xs : List ℝ) (s : String) (r : Snapshot)
    (h : Constructors.DefaultRegistry.make = .ok r) :
    new () (.ok xs) s none = new () (.ok xs) s (some r) := by
  simp only [new, call_RustRegistry_new, method_to_py, Exceptions.outcome_preserved, h,
    method_downcast, id_eq, Except.bind]

omit [Cache] in
theorem rejects (err : Error) (s : String) (r : Option Snapshot) :
    new () (.error err) s r = .error err := rfl
end Array
end
end Pintrs.Objects
