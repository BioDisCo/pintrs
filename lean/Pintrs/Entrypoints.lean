import Pintrs.ParseAPI
import Pintrs.DisplayAPI
import Pintrs.Exports

namespace Pintrs.Entrypoints
open Bindings ParseAPI ScalarOps
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

theorem dispatch :
    ["set","UnitRegistry","__call__","_ureg_call"] ∈ Exports.bindings ∧
    ["set","_RustQuantity","__format__","_quantity_format"] ∈ Exports.bindings ∧
    ["set","Unit","__format__","_unit_format"] ∈ Exports.bindings := by decide

section
variable [Factory.Parser]
abbrev method_parse_expression := ParseAPI.expression
abbrev unpackKeywords (f : RegistryView → String → Py ScalarQuantity)
    (r : RegistryView) (s : String) (kw : List (String × Nat)) :=
  if kw = [] then f r s else .error .typeError
def call : RegistryView → String → List (String × Nat) → Py ScalarQuantity :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "_ureg_call" using Entrypoints

theorem forwarded (r : RegistryView) (s : String) :
    call r s [] = Factory.method_parse_expression r.snapshot (preprocess r s) ∧
    ∀ kw, kw ≠ [] → call r s kw = .error .typeError := by
  refine ⟨(ordered r s).1,fun kw h => ?_⟩
  simp [call,unpackKeywords,h]

theorem public_reading (r : RegistryView) (s m u : String) (x : ℝ) (v : Units)
    (ne : ExpressionCache.method_trim (preprocess r s) ≠ "")
    (found : NumberText.parse (ExpressionCache.method_trim (preprocess r s)) = (m,u))
    (number : Factory.Parser.number m = .ok x) (unit : u ≠ "")
    (parsed : r.snapshot.parse u = .ok v) :
    call r s [] = .ok ⟨x,v,r.snapshot⟩ :=
  reading r s m u x v ne found number unit parsed
end

structure Spec where
  text : String
local instance : CoeSort Spec Prop := ⟨fun s => s.text ≠ ""⟩
class Custom where
  unit : Public.UnitObject → Spec → String
  quantity : ScalarQuantity → Spec → String
variable [Custom] [Rendering.Numbers] [Catalog.Data]

namespace UnitFormat
abbrev call_str := DisplayAPI.strUnit
abbrev call__format_unit := Custom.unit
def format : Public.UnitObject → Spec → String :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "_unit_format" using UnitFormat

theorem route (u : Public.UnitObject) (s : Spec) :
    format u s = if s.text = "" then Rendering.notationFor u.units id else Custom.unit u s := by
  rw [← (DisplayAPI.unit_formats u s.text).1]
  by_cases h : s.text = "" <;> simp [format, call_str, call__format_unit, h]
end UnitFormat

namespace QuantityFormat
variable [DisplayAPI.DebugText]
abbrev call_str := DisplayAPI.Reading.str
abbrev call__format_quantity := Custom.quantity
def format : ScalarQuantity → Spec → String :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "_quantity_format" using QuantityFormat

theorem route (q : ScalarQuantity) (s : Spec) :
    format q s = if s.text = "" then
      Rendering.Numbers.decimal q.magnitude ++ " " ++ Rendering.notationFor q.units id
      else Custom.quantity q s := by
  rw [← (DisplayAPI.Reading.text q).1]
  by_cases h : s.text = "" <;> simp [format, call_str, call__format_quantity, h]
end QuantityFormat
end
end Pintrs.Entrypoints
