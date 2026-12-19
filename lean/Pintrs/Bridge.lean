import Pintrs.Public
import PyO3

/-! Composition of the Python context wrapper with the extracted Rust binding.
The methods and globals are interpreted for a fixed registry snapshot and
successfully resolved active contexts. -/
namespace Pintrs.Bridge
-- Extracted Python names retain their leading underscore.
set_option linter.style.nameCheck false
open Bindings
open scoped Classical
noncomputable section

namespace Argument
structure UnitObject where
  registry : Units → String
  units : Units

inductive Target where
  | text (s : String)
  | unit (u : UnitObject)
  | quantity (q : UnitObject)
  | other

inductive Failure where
  | typeError

abbrev method_extract_String : Target → Except Failure String
  | .text s => .ok s
  | _ => .error .typeError
abbrev method_extract_PyUnit : Target → Except Failure UnitObject
  | .unit u => .ok u
  | _ => .error .typeError
abbrev method_extract_PyQuantity : Target → Except Failure UnitObject
  | .quantity q => .ok q
  | _ => .error .typeError

abbrev field_registry := UnitObject.registry
abbrev field_units := UnitObject.units
abbrev method_lock := @id (Units → String)
abbrev method_unwrap := @id (Units → String)
abbrev call_PyTypeError_new_err (_ : String) := Failure.typeError
abbrev method_format_units (f : Units → String) := f

def decode : Target → Except Failure String :=
  rustFoldFromFile% "../../src/lib.rs" "extract_units_string" using Argument

theorem decoded (arg : Target) :
    decode arg = match arg with
      | .text t => .ok t
      | .unit obj | .quantity obj => .ok (obj.registry obj.units)
      | .other => .error .typeError := by cases arg <;> rfl

end Argument

abbrev Output := Except (Option Error) ScalarQuantity

def guarded : PythonFragment.Expr :=
  pythonGuardedCall% "../../python/pintrs/__init__.py" "_quantity_to_with_context"

theorem dispatch :
    (pythonDispatch% "../../python/pintrs/__init__.py" "_original_quantity_to") =
      ["_RustQuantity", "to", "_quantity_to_with_context"] := rfl

def entry (q : ScalarQuantity) (arg : Result String) :=
  PyO3.invoke guarded "_original_quantity_to" "self" "units" toUnits q arg

theorem invocation (q : ScalarQuantity) (arg : Result String) :
    entry q arg = .ok (.result (toUnits q arg)) := by rfl

def call__original_quantity_to (q : ScalarQuantity) (arg : Result String) : Output :=
  match entry q arg with
  | .ok (.result r) => r.mapError some
  | _ => .error none

theorem call_result (q : ScalarQuantity) (arg : Result String) :
    call__original_quantity_to q arg = (toUnits q arg).mapError some := by
  rw [call__original_quantity_to, invocation]

abbrev Dim := String → ℝ
structure ContextRegistry where
  dimensionOf : Result String → Dim
  snapshot : Snapshot
  unresolved : ℝ × Public.UnitObject

inductive Transform where
  | absent
  | convertible (run : Result String → Output)
  | number (value : ℝ)

structure Active where
  present : Prop
  enabled : Prop
  find : ContextRegistry → ScalarQuantity → Dim → Dim → Transform

abbrev State := ContextRegistry × Active
class Nullable (α : Type) where
  missing : α → Prop
instance : Nullable State := ⟨fun s => ¬s.2.present⟩
instance : Nullable Transform := ⟨fun r => r = .absent⟩
abbrev isNone {α : Type} [Nullable α] := Nullable.missing (α := α)
abbrev field_active := Active.enabled
abbrev method_find_transform := Active.find
abbrev field_dimensionality (q : ScalarQuantity) := dimension q.registry.registry q.units
abbrev method_get_dimensionality := ContextRegistry.dimensionOf
abbrev handle := @PyO3.handle (Option Error) ScalarQuantity _
abbrev exception_DimensionalityError := some Error.dimension
abbrev exception_UndefinedUnitError := some Error.undefined
abbrev call_hasattr (x : Transform) (name : String) :=
  name = "to" ∧ ∃ f, x = Transform.convertible f
abbrev method_to (x : Transform) (arg : Result String) : Output :=
  match x with
  | .convertible f => f arg
  | _ => .error none
abbrev call_float (x : Transform) : ℝ :=
  match x with
  | .number v => v
  | _ => 0
def method_get_base_units (r : ContextRegistry) (arg : Result String) : ℝ × Public.UnitObject :=
  match arg.bind (Public.root r.snapshot) with
  | .ok pair => pair
  | .error _ => r.unresolved
abbrev method_Quantity (_ : ContextRegistry) (v : ℝ) (u : Public.UnitObject) : ScalarQuantity :=
  ⟨v,u.units,u.registry⟩
abbrev call_getattr (q : ScalarQuantity) (_ : String) (_ : Option Unit) := q.registry
abbrev call_get_application_registry (_ : Unit) := ()
abbrev orElse (x : Snapshot) (_ : Unit → Unit) := x
abbrev spread := @id Prop
abbrev call__ureg_context (r : Snapshot) (args : Prop) := (r,args)
abbrev within (_ : Snapshot × Prop) (body : Unit → Output) := body ()

def wrapper : (Unit → State) → (ScalarQuantity → Result String → Output) →
    ScalarQuantity → Result String → Prop → Output :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py"
    "_quantity_to_with_context@_get_context_registry,_quantity_to_with_context" using Bridge

/-- Caller-supplied contexts delegate once to the recursive call in the new scope. -/
theorem explicit (s : Unit → State) (retry : ScalarQuantity → Result String → Output)
    (q : ScalarQuantity) (arg : Result String) : wrapper s retry q arg True = retry q arg := by
  simp [wrapper, within]

def via (s : State) (q : ScalarQuantity) (arg : Result String) :=
  wrapper (fun _ => s) (fun _ _ => .error none) q arg False

theorem success (s : State) {q out : ScalarQuantity} {arg : Result String}
    (h : toUnits q arg = .ok out) : via s q arg = .ok out := by
  simp [via, wrapper, call_result, h, Except.mapError, handle, PyO3.handle]

theorem propagate (s : State) {q : ScalarQuantity} {arg : Result String} {e : Error}
    (h : toUnits q arg = .error e) (hne : e ≠ .dimension) :
    via s q arg = .error (some e) := by
  simp [via, wrapper, call_result, h, Except.mapError, handle, PyO3.handle,
    exception_DimensionalityError, hne]

def fallback (s : State) (q : ScalarQuantity) (arg : Result String) : Output :=
  if s.2.present ∧ s.2.enabled then
    match s.2.find s.1 q (field_dimensionality q) (s.1.dimensionOf arg) with
    | .absent => .error (some .dimension)
    | .convertible f => f arg
    | .number v => (toUnits (method_Quantity s.1 v (method_get_base_units s.1 arg).2) arg).mapError some
  else .error (some .dimension)

theorem dimensional (s : State) {q : ScalarQuantity} {arg : Result String}
    (h : toUnits q arg = .error .dimension) :
    via s q arg = fallback s q arg := by
  simp only [via, wrapper, ite_false, call_result, h, Except.mapError, handle, PyO3.handle,
    exception_DimensionalityError, ite_true, fallback, isNone, Nullable.missing,
    field_active, method_find_transform, method_get_dimensionality]
  by_cases hp : s.2.present <;> by_cases he : s.2.enabled <;> simp [hp, he]
  obtain ⟨x,hx⟩ : ∃ x, s.2.find s.1 q (field_dimensionality q) (s.1.dimensionOf arg) = x :=
    ⟨_,rfl⟩
  cases x <;> simp [hx,call_hasattr, method_to, call_float]

/-- For every parsed destination and numeric transformation the wrapper
passes the value unchanged to a quantity in the Rust-resolved root units.
No lookup table of supported dimensions is needed. -/
theorem numeric_context (s : State) {q : ScalarQuantity} {name : String} {u : Units}
    (h : toUnits q (.ok name) = .error .dimension) (enabled : s.2.present ∧ s.2.enabled)
    (parsed : s.1.snapshot.parse name = .ok u) (x : ℝ)
    (found : s.2.find s.1 q (field_dimensionality q) (s.1.dimensionOf (.ok name)) = .number x) :
    ∃ w : Units, w.Valid ∧ w.get = rootPower s.1.snapshot.registry u ∧
      via s q (.ok name) =
        (toUnits ⟨x,w,s.1.snapshot⟩ (.ok name)).mapError some := by
  obtain ⟨w,_,root,valid,powers⟩ := Public.roots _ _ _ parsed
  refine ⟨w,valid,powers,?_⟩
  rw [dimensional s h]
  simp [fallback,enabled,found,method_get_base_units,Except.bind,root,method_Quantity]

theorem physical (s : State) (q : ScalarQuantity) (name : String) (v : Units)
    (parse : q.registry.parse name = .ok v) {src dst : Scale}
    (hu : Denotes q.registry.registry q.units src) (hv : Denotes q.registry.registry v dst)
    (hs : src.Valid) (hd : dst.Valid)
    (h : dimension q.registry.registry q.units = dimension q.registry.registry v)
    (hx : dst.accepts (src.physical q.magnitude)) :
    ∃ y, via s q (.ok name) = .ok ⟨y,v,q.registry⟩ ∧
      dst.physical y = src.physical q.magnitude := by
  obtain ⟨y,ht,_,_,hp⟩ := scalar_physical q name v parse hu hv hs hd h hx
  exact ⟨y, success s ht, hp⟩

theorem alias_update (heap : Nat → ScalarQuantity) (obj : Nat) (arg : Result String) :
    PyO3.mutate heap obj (fun q => inPlace q arg) =
      match toUnits (heap obj) arg with
      | .ok q => (.ok (), fun key => if key = obj then q else heap key)
      | .error e => (.error e, heap) := by
  simp only [PyO3.mutate]
  rw [atomic]
  cases toUnits (heap obj) arg <;> simp
  funext k
  split <;> simp_all

def publicCall (s : State) (q : ScalarQuantity) (arg : Argument.Target) :
    Except Argument.Failure Output :=
  (Argument.decode arg).map fun name => via s q (.ok name)

theorem public_physical (s : State) (q : ScalarQuantity) (arg : Argument.Target)
    (name : String) (decoded : Argument.decode arg = .ok name) (v : Units)
    (parse : q.registry.parse name = .ok v) {src dst : Scale}
    (hu : Denotes q.registry.registry q.units src) (hv : Denotes q.registry.registry v dst)
    (hs : src.Valid) (hd : dst.Valid)
    (h : dimension q.registry.registry q.units = dimension q.registry.registry v)
    (hx : dst.accepts (src.physical q.magnitude)) :
    ∃ y, publicCall s q arg = .ok (.ok ⟨y,v,q.registry⟩) ∧
      dst.physical y = src.physical q.magnitude := by
  obtain ⟨y,hv,hy⟩ := physical s q name v parse hu hv hs hd h hx
  exact ⟨y, by simp [publicCall, decoded, Except.map, hv], hy⟩

end
end Pintrs.Bridge
