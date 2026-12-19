import Pintrs.Public
import Pintrs.Bridge
import Pintrs.NumberText

namespace Pintrs.Factory
open Bindings ScalarOps RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000

inductive Tag where
  | float | int | complex | quantity | unit | text | ndarray | pythonArray | rustArray | custom
  deriving DecidableEq

structure Input where
  tag : Tag
  value : ℝ
  text : String
  quantity : ScalarQuantity
  duck : Prop
  array : List ℂ

class Parser where
  number : String → Except Unit ℝ

variable [Parser]
abbrev Scalar := ℝ
export Bindings (field_inner method_lock method_unwrap method_parse_unit_expr method_convert
  call_Arc_clone call_OnceCell_new record_PyQuantity_magnitude_units_registry_cached_dim_cached_registry_obj
  field_magnitude field_units)
export ScalarOps (method_clone method_to_py call_UnitsContainer_new call_PyValueError_new_err macro_format_2)
abbrev method_is_empty (s : String) := s = ""
abbrev method_trim := ExpressionCache.method_trim
abbrev method_parse := Parser.number
abbrev method_map_err (r : Except Unit ℝ) (f : Unit → Failure) := r.mapError f
abbrev call_parse_quantity_string := NumberText.parse
abbrev method_borrow := @id Snapshot
abbrev method_as_any := @id Snapshot
abbrev method_unbind := @id Snapshot
abbrev method_set (_ : Unit) (_ : Snapshot) := ()
abbrev method_unwrap_or := @Option.getD String
abbrev method_is_some (x : Option String) := x ≠ none
abbrev method_extract_PyQuantity (x : Input) : Py ScalarQuantity :=
  if x.tag = .quantity then .ok x.quantity else .error .typeError
abbrev method_extract_String (x : Input) : Py String :=
  if x.tag = .text then .ok x.text else .error .typeError
abbrev method_extract (x : Input) : Py ℝ :=
  if x.tag = .float ∨ x.tag = .int ∨ x.tag = .custom then .ok x.value else .error .typeError

def method_parse_expression : Snapshot → String → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::parse_expression" using Factory
def fast : Snapshot → ℝ → Option String → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::f64_quantity" using Factory
def scalar : Snapshot → Input → Option String → Py ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::quantity" using Factory

omit [Parser] in
theorem fast_spec (r : Snapshot) (x : ℝ) (s : Option String) :
    fast r x s = ((r.parse (s.getD "dimensionless")).mapError Failure.domain).map
      (fun u => ⟨x,u,r⟩) := by
  simp only [fast, method_unwrap_or, method_borrow, field_inner, method_lock, method_unwrap,
    method_parse_unit_expr, id_eq, method_to_py, Exceptions.outcome_preserved]
  cases r.parse (s.getD "dimensionless") <;> rfl

theorem scalar_spec (r : Snapshot) (x : Input) (s : Option String)
    (h : x.tag = .float ∨ x.tag = .int) : scalar r x s = fast r x.value s := by
  rcases h with h | h <;> simp [scalar, fast, method_extract_PyQuantity,
    method_extract_String, method_extract, h, Except.bind]

theorem copy_spec (r : Snapshot) (x : Input) (h : x.tag = .quantity) :
    scalar r x none = .ok ⟨x.quantity.magnitude,x.quantity.units,r⟩ ∧
    ∀ a, scalar r x (some a) = ((r.parse a).mapError Failure.domain).bind fun u =>
      ((Rust.convert r.registry x.quantity.magnitude x.quantity.units u).mapError Failure.domain).map
        (fun v => ⟨v,u,r⟩) := by
  simp only [scalar, method_extract_PyQuantity, h, ite_true, field_magnitude,
    field_units, method_borrow, method_lock, method_unwrap, field_inner, id_eq,
    method_parse_unit_expr, method_to_py, Exceptions.outcome_preserved, method_convert]
  refine ⟨trivial,fun a => ?_⟩
  cases r.parse a with
  | error => rfl
  | ok u =>
    simp only [Except.bind, Except.mapError]
    cases Rust.convert r.registry x.quantity.magnitude x.quantity.units u <;> rfl

structure Config where
  reg : Snapshot
  force : Prop
  custom : Option Tag

inductive Built where
  | reading (r : Py ScalarQuantity)
  | array (x : Input) (u : String) (r : Snapshot)
  | preserved (x : Input)
  | generic (x : Input) (u : String) (r : Snapshot)

abbrev import_numpy := ()
abbrev available_numpy := True
abbrev global_float := Tag.float
abbrev global_int := Tag.int
abbrev global_complex := Tag.complex
abbrev global_Quantity := Tag.quantity
abbrev global_str := Tag.text
abbrev global_Unit := Tag.unit
abbrev global__RustArrayQuantity := some Tag.rustArray
abbrev import_pintrs_numpy_support_ArrayQuantity := Tag.pythonArray
abbrev field_ndarray (_ : Unit) := Tag.ndarray
abbrev call_type := Input.tag
abbrev call_float := Input.value
abbrev call__get_config := @id Config
abbrev orElse (p : Prop) (q : Unit → Prop) := p ∨ q ()
abbrev andThen (p : Prop) (q : Unit → Prop) := p ∧ q ()
abbrev isNone {α : Type} (x : Option α) := x = none
abbrev identical := @Eq Tag
class Kind (α : Type) where
  tag : α → Option Tag
instance : Kind Tag := ⟨some⟩
instance : Kind (Option Tag) := ⟨id⟩
instance : Kind (SingletonTuple Tag) := ⟨fun a => some a.value⟩
abbrev call_isinstance {α : Type} [Kind α] (x : Input) (k : α) := some x.tag = Kind.tag k
abbrev method_asarray (_ : Unit) := @id Input
abbrev call__is_duck_array := Input.duck
class Text (α : Type) where
  string : α → String
instance : Text (Option String) := ⟨fun u => u.getD ""⟩
instance : Text Input := ⟨Input.text⟩
abbrev call_str {α : Type} [Text α] := @Text.string α _
structure Field where
  test : Prop
  choose : Tag → Tag
instance : CoeSort Field Prop := ⟨Field.test⟩
instance : CoeFun Field (fun _ => Tag → Tag) := ⟨Field.choose⟩
abbrev method_get (c : Config) (key : String) : Field :=
  ⟨key = "force_ndarray" ∧ c.force, fun t => if key = "non_int_type" then c.custom.getD t else t⟩
abbrev method__f64_quantity (c : Config) (x : ℝ) (s : Option String) :=
  Built.reading (fast c.reg x s)
class Construct (α : Type) (β : outParam Type) where
  run : Config → α → β → Built
instance : Construct Input (Option String) := ⟨fun c x s => .reading (scalar c.reg x s)⟩
instance : Construct ℝ String := ⟨fun c x s => .reading (fast c.reg x (some s))⟩
abbrev method__scalar_quantity {α β : Type} [Construct α β] := @Construct.run α β _
abbrev call__make_array_quantity (x : Input) (u : String) (c : Config) := Built.array x u c.reg
abbrev call_GenericQuantity (x : Input) (u : String) (c : Config) := Built.generic x u c.reg
class ArrayConversion where
  run : Input → String → Input
variable [ArrayConversion]
abbrev method_to := ArrayConversion.run
instance : Coe Input Built := ⟨Built.preserved⟩

def make : Config → Input → Option String → Built :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "_ureg_quantity" using Factory

theorem direct (c : Config) (x : Input) (s : Option String) (normal : ¬c.force ∧ c.custom.getD .float = .float)
    (h : x.tag = .float ∨ x.tag = .int) :
    make c x s = .reading (fast c.reg x.value s) := by
  cases s <;> simp [make, call_type, global_float, global_int, orElse, call__get_config,
    andThen, identical, h, normal.1, normal.2, isNone,
    method__f64_quantity, call_float, call_str, Text.string]

theorem forced (c : Config) (x : Input) (s : Option String) (force : c.force)
    (numeric : x.tag = .float ∨ x.tag = .int) (scalar : ¬x.duck) :
    make c x s = .array x (s.getD "dimensionless") c.reg := by
  rcases numeric with h | h <;> cases s <;>
    simp [make, call_type, global_float, global_int, call__get_config, orElse,
      andThen, identical, h, force, isNone, global_Quantity, global_str, global_complex,
      call_isinstance, Kind.tag, global__RustArrayQuantity, import_pintrs_numpy_support_ArrayQuantity,
      global_Unit, call__is_duck_array, scalar, available_numpy, call__make_array_quantity,
      method_asarray, call_str, Text.string]

theorem create_and_convert (c : Config) (x : Input) (normal : ¬c.force ∧ c.custom.getD .float = .float)
    (h : x.tag = .float ∨ x.tag = .int) (state : Bridge.State) (a b : String) (u v : Units)
    (ha : c.reg.parse a = .ok u) (hb : c.reg.parse b = .ok v)
    {s d : Scale} (hu : Denotes c.reg.registry u s) (hv : Denotes c.reg.registry v d)
    (hs : s.Valid) (hd : d.Valid) (sameDim : dimension c.reg.registry u = dimension c.reg.registry v)
    (domain : d.accepts (s.physical x.value)) :
    ∃ q y, make c x (some a) = .reading (.ok q) ∧
      Bridge.publicCall state q (.text b) = .ok (.ok ⟨y,v,c.reg⟩) ∧
      d.physical y = s.physical x.value := by
  let q : ScalarQuantity := ⟨x.value,u,c.reg⟩
  obtain ⟨y,result,he⟩ := Bridge.public_physical state q (.text b) b rfl v hb hu hv hs hd sameDim domain
  refine ⟨q,y,?_,result,he⟩
  rw [direct c x _ normal h, fast_spec]
  simp [ha, q, Except.map, Except.mapError]

end
end Pintrs.Factory
