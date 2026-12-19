import PyO3.Control
import Pintrs.Effects

namespace Pintrs.PythonControl
open PyO3.Control
set_option maxRecDepth 40000
set_option maxHeartbeats 6000000

noncomputable section

def pyInit : List Body := pythonControlFile% "../../python/pintrs/__init__.py"
def pyContext : List Body := pythonControlFile% "../../python/pintrs/context.py"
def pyDefinitions : List Body := pythonControlFile% "../../python/pintrs/definitions.py"
def pyErrors : List Body := pythonControlFile% "../../python/pintrs/errors.py"
def pyFacetsInit : List Body := pythonControlFile% "../../python/pintrs/facets/__init__.py"
def pyFacetsNumpyInit : List Body := pythonControlFile% "../../python/pintrs/facets/numpy/__init__.py"
def pyFacetsNumpyQuantity : List Body := pythonControlFile% "../../python/pintrs/facets/numpy/quantity.py"
def pyFacetsPlainInit : List Body := pythonControlFile% "../../python/pintrs/facets/plain/__init__.py"
def pyFormatting : List Body := pythonControlFile% "../../python/pintrs/formatting.py"
def pyGroup : List Body := pythonControlFile% "../../python/pintrs/group.py"
def pyLogarithmic : List Body := pythonControlFile% "../../python/pintrs/logarithmic.py"
def pyMatplotlibSupport : List Body := pythonControlFile% "../../python/pintrs/matplotlib_support.py"
def pyNumpySupport : List Body := pythonControlFile% "../../python/pintrs/numpy_support.py"
def pyPandasSupport : List Body := pythonControlFile% "../../python/pintrs/pandas_support.py"
def pySystem : List Body := pythonControlFile% "../../python/pintrs/system.py"
def pyTesting : List Body := pythonControlFile% "../../python/pintrs/testing.py"

def library := [pyInit, pyContext, pyDefinitions, pyErrors, pyFacetsInit, pyFacetsNumpyInit, pyFacetsNumpyQuantity, pyFacetsPlainInit, pyFormatting, pyGroup, pyLogarithmic, pyMatplotlibSupport, pyNumpySupport, pyPandasSupport, pySystem, pyTesting].flatten

theorem complete : library.map Body.name = Effects.python.map PyO3.Effects.Body.name := by decide

private def storage := ["self._magnitude","self._units_str","self._unit_obj",
  "self._dtype","self._units","self._data","self._value","self._error"]

def constructors := ["GenericQuantity.__init__","LogarithmicQuantity.__init__",
  "ArrayQuantity.__init__","Measurement.__init__","PintArray.__init__",
  "PintDtype.__init__","Group.__init__","_SystemLister.__init__"]

def stable (k : String) (a : Action) : Bool :=
  if constructors.contains k then true
  else a.targets.all fun field =>
    if field == "self._registry" || field == "self._ureg" then false
    else if field == "self._magnitude[]" then
      k == "ArrayQuantity.__setitem__" && a.rhs == "self._operand_in_self_units()" &&
        a.arguments == ["value"]
    else if field == "self._data[]" then k == "PintArray.__setitem__"
    else !storage.contains field ||
      (k == "Group.remove_units" && field == "self._units") ||
      (k == "ArrayQuantity.ito" &&
        [( "self._magnitude","converted"),("self._units_str","u"),("self._unit_obj","unit")].contains
          (field,a.rhs))

def aligned (a : Action) : Bool :=
  (!a.calls.contains "self._magnitude.fill" ||
    (a.rhs == "self._magnitude.fill()" && a.arguments == ["self._operand_in_self_units()"])) &&
  (!a.calls.contains "self._magnitude.put" ||
    (a.rhs == "self._magnitude.put()" && a.arguments == ["indices","self._operand_in_self_units()"]))

def allowed (k : String) (a : Action) := stable k a && aligned a

private theorem checked : library.all (fun b => b.code.scoped false && b.code.all (allowed b.name)) :=
  by decide

variable {S V : Type} {m : Machine S V} {s t : S} {out : Exit V} {trace : List Action}
  {b : Body}

theorem executions (member : b ∈ library) (run : Run m none b.code s out t trace) :
    Completes out ∧ ∀ a ∈ trace, stable b.name a ∧ aligned a := by
  obtain ⟨scopeOk,ok⟩ := Bool.and_eq_true_iff.mp (List.all_eq_true.mp checked b member)
  refine ⟨run.completes scopeOk,fun a ha => ?_⟩
  exact Bool.and_eq_true_iff.mp (List.all_eq_true.mp (run.checked _ ok) a ha)

theorem registry (member : b ∈ library) (notInit : b.name ∉ constructors)
    (run : Run m none b.code s out t trace)
    (read : S → α)
    (outside : ∀ a : Action, "self._registry" ∉ a.targets → "self._ureg" ∉ a.targets →
      ∀ e s r t, m a e s r t → read t = read s) :
    read t = read s := by
  refine run.invariant (fun z => read z = read s) ?_ rfl
  intro a ha e x r y step eq
  have invariant := ((executions member run).2 a ha).1
  simp only [stable,List.contains_iff_mem,notInit,ite_false,List.all_eq_true] at invariant
  apply Eq.trans _ eq
  apply outside _ _ _ _ _ _ _ step
  · intro h
    simpa using invariant _ h
  · intro h
    simpa using invariant _ h
end
end Pintrs.PythonControl
