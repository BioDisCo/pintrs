import Pintrs.Effects
import Pintrs.Factory

namespace Pintrs.Exports

set_option maxHeartbeats 4000000
set_option maxRecDepth 8192

def exports : List (List String) :=
  (rustExports% "../../src/array_quantity.rs") ++ (rustExports% "../../src/lib.rs")
def bindings : List (List String) := pythonBindings% "../../python/pintrs/__init__.py"
def methods : List (String × String × String) := exports.filterMap fun row =>
  match row with
  | ["method", owner, name, attr] => some (owner,name,attr)
  | _ => none

/-- All methods in the PyO3 scan have a unique exposed name per class,
including renames and constructors. A later Python assignment can replace it. -/
theorem methods_complete :
    methods.map (fun (c,n,_) => c ++ "::" ++ n) =
      (Effects.rust.filter PyO3.Effects.Body.exposed).map PyO3.Effects.Body.name ∧
    (methods.map fun (c,_,n) => (c,n)).Nodup := by decide

theorem classes :
    ["register","_core","m","PyUnitRegistry"] ∈ exports ∧
    ["register","_core","m","PyQuantity"] ∈ exports ∧
    ["register","_core","m","PyUnit"] ∈ exports ∧
    ["register","_core","m","array_quantity::PyArrayQuantity"] ∈ exports ∧
    ["class","PyQuantity","pintrs._core","Quantity"] ∈ exports ∧
    ["class","PyUnit","pintrs._core","Unit"] ∈ exports ∧
    ["class","PyUnitRegistry","pintrs._core","UnitRegistry"] ∈ exports ∧
    ["class","PyArrayQuantity","pintrs._core","RustArrayQuantity"] ∈ exports := by decide

def linked : Prop :=
    ["import","pintrs._core","UnitRegistry","UnitRegistry"] ∈ bindings ∧
    ["import","pintrs._core","Quantity","_RustQuantity"] ∈ bindings ∧
    ["set","UnitRegistry","Quantity","_ureg_quantity"] ∈ bindings ∧
    ["set","_RustQuantity","to","_quantity_to_with_context"] ∈ bindings ∧
    ("PyUnitRegistry","f64_quantity","_f64_quantity") ∈ methods ∧
    ("PyUnitRegistry","quantity","_scalar_quantity") ∈ methods ∧
    ("PyUnitRegistry","convert_val","convert") ∈ methods ∧
    ("PyQuantity","to","to") ∈ methods ∧
    ("PyUnitRegistry","_convert_array","_convert_array") ∈ methods ∧
    ("PyUnitRegistry","_convert_complex_array","_convert_complex_array") ∈ methods

theorem linked_names : linked := by unfold linked; decide

theorem exceptions :
    ["import","pintrs._core","DimensionalityError","_RustDimensionalityError"] ∈ bindings ∧
    ["alias","DimensionalityError","_RustDimensionalityError"] ∈ bindings ∧
    (∀ e ∈ ["DimensionalityError","UndefinedUnitError","OffsetUnitCalculusError",
        "DefinitionSyntaxError","RedefinitionError"],
      ["exception","_core","m",e,e] ∈ exports) := by
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  decide

end Pintrs.Exports
