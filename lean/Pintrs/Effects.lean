import PyO3.Effects

/-! Every non-test source file is a tracked Lake input. We distinguish direct
field rebinding from mutation through calls, data buffers and object aliases. -/
namespace Pintrs.Effects
open PyO3.Effects

def rustArrayQuantity : List Body := effectsFromFile% "../../src/array_quantity.rs"
def rustDefinition : List Body := effectsFromFile% "../../src/definition.rs"
def rustErrors : List Body := effectsFromFile% "../../src/errors.rs"
def rustLib : List Body := effectsFromFile% "../../src/lib.rs"
def rustParser : List Body := effectsFromFile% "../../src/parser.rs"
def rustRegistry : List Body := effectsFromFile% "../../src/registry.rs"
def rustUnitsContainer : List Body := effectsFromFile% "../../src/units_container.rs"
def pyInit : List Body := effectsFromFile% "../../python/pintrs/__init__.py"
def pyContext : List Body := effectsFromFile% "../../python/pintrs/context.py"
def pyDefinitions : List Body := effectsFromFile% "../../python/pintrs/definitions.py"
def pyErrors : List Body := effectsFromFile% "../../python/pintrs/errors.py"
def pyFacetsInit : List Body := effectsFromFile% "../../python/pintrs/facets/__init__.py"
def pyFacetsNumpyInit : List Body := effectsFromFile% "../../python/pintrs/facets/numpy/__init__.py"
def pyFacetsNumpyQuantity : List Body := effectsFromFile% "../../python/pintrs/facets/numpy/quantity.py"
def pyFacetsPlainInit : List Body := effectsFromFile% "../../python/pintrs/facets/plain/__init__.py"
def pyFormatting : List Body := effectsFromFile% "../../python/pintrs/formatting.py"
def pyGroup : List Body := effectsFromFile% "../../python/pintrs/group.py"
def pyLogarithmic : List Body := effectsFromFile% "../../python/pintrs/logarithmic.py"
def pyMatplotlibSupport : List Body := effectsFromFile% "../../python/pintrs/matplotlib_support.py"
def pyNumpySupport : List Body := effectsFromFile% "../../python/pintrs/numpy_support.py"
def pyPandasSupport : List Body := effectsFromFile% "../../python/pintrs/pandas_support.py"
def pySystem : List Body := effectsFromFile% "../../python/pintrs/system.py"
def pyTesting : List Body := effectsFromFile% "../../python/pintrs/testing.py"

def rust := [rustArrayQuantity, rustDefinition, rustErrors, rustLib, rustParser, rustRegistry, rustUnitsContainer].flatten
def python := [pyInit, pyContext, pyDefinitions, pyErrors, pyFacetsInit, pyFacetsNumpyInit, pyFacetsNumpyQuantity, pyFacetsPlainInit, pyFormatting, pyGroup, pyLogarithmic, pyMatplotlibSupport, pyNumpySupport, pyPandasSupport, pySystem, pyTesting].flatten

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

theorem inventory : rust.length = 311 ∧ python.length = 499 ∧
    (rust.filter Body.exposed).length = 165 := by decide

theorem safe_rust : ∀ b ∈ rust, b.unchecked = 0 := by
  have check : rust.all (fun b => b.unchecked == 0) = true := by decide
  simpa using List.all_eq_true.mp check

private def fields := ["registry", "_registry", "units", "_units_str", "magnitude",
  "_magnitude", "_unit_obj"]
private def initNames := ["GenericQuantity.__init__", "LogarithmicQuantity.__init__",
  "ArrayQuantity.__init__", "PintDtype.__init__"]

def live (b : Body) := b ∈ rust ++ python ∧ b.name ∉ initNames

private def stable (b : Body) : Bool :=
  initNames.contains b.name || (b.writes.all fun k =>
    if k == "registry" || k == "_registry" then false
    else !fields.contains k || b.name == "PyQuantity::assign_from" ||
      b.name == "ArrayQuantity.ito")

private theorem checked : (rust ++ python).all stable = true := by decide

/-- No sequence of direct field rebindings in already initialized objects,
including in-place conversions, can replace their underlying registry. -/
theorem registry_stable {s t : String → α} (run : Calls live s t) :
    t "registry" = s "registry" ∧ t "_registry" = s "_registry" := by
  constructor <;> apply calls_frame run <;> rintro b ⟨hb,hn⟩ hw <;>
    have h := List.all_eq_true.mp checked b hb <;>
    simp [stable, hn, List.all_eq_true] at h <;> simpa using h _ hw

def outsideUpdate (b : Body) := live b ∧ b.name ≠ "PyQuantity::assign_from" ∧
  b.name ≠ "ArrayQuantity.ito"

/-- The only direct replacements of a live quantity's magnitude or unit
bindings are in the two update operations. This includes nested functions. -/
theorem fields_stable {s t : String → α} (run : Calls outsideUpdate s t)
    {k : String} (hk : k ∈ fields) : t k = s k := by
  apply calls_frame run
  rintro b ⟨⟨hb,hn⟩,hr,hp⟩ hw
  have h := List.all_eq_true.mp checked b hb
  simp [stable, hn, List.all_eq_true, hr, hp] at h
  have bad := h k hw
  simp [hk] at bad

theorem native_writers :
    ((rust.filter Body.exposed).filter fun b => !b.writes.isEmpty) = [] := by decide

theorem scalar_update_sites :
    ((rust.filter Body.exposed).filter fun b => b.calls.contains "assign_from").map
      Body.name = ["PyQuantity::ito", "PyQuantity::ito_base_units",
        "PyQuantity::ito_preferred", "PyQuantity::ito_unprefixed"] := by decide

end Pintrs.Effects
