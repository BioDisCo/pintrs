import Pintrs.Factory

namespace Pintrs.ParseAPI
open Bindings NumberText ScalarOps
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1300000

abbrev Step := String → String
structure RegistryView where
  snapshot : Snapshot
  steps : List Step

abbrev emptyList : List Step := []
abbrev call__get_config := @id RegistryView
abbrev method_get (r : RegistryView) (name : String) (fallback : List Step) :=
  if name = "preprocessors" then r.steps else fallback
abbrev call__original_parse_expression [Factory.Parser] (r : RegistryView) :=
  Factory.method_parse_expression r.snapshot
abbrev call__original_parse_units (r : RegistryView) := Public.parse r.snapshot

variable [Factory.Parser]
def expression : RegistryView → String → Py ScalarQuantity :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py"
    "_ureg_parse_expression_with_preprocessors" using ParseAPI
def units : RegistryView → String → Result Public.UnitObject :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py"
    "_ureg_parse_units_with_preprocessors" using ParseAPI

omit [Factory.Parser] in
theorem aliases :
    (pythonDispatch% "../../python/pintrs/__init__.py" "_original_parse_expression") =
      ["UnitRegistry","parse_expression","_ureg_parse_expression_with_preprocessors"] ∧
    (pythonDispatch% "../../python/pintrs/__init__.py" "_original_parse_units") =
      ["UnitRegistry","parse_units","_ureg_parse_units_with_preprocessors"] := ⟨rfl,rfl⟩

abbrev preprocess (r : RegistryView) (s : String) :=
  r.steps.foldl (fun text f => f text) s

theorem ordered (r : RegistryView) (s : String) :
    expression r s = Factory.method_parse_expression r.snapshot (preprocess r s) ∧
    units r s = (r.snapshot.parse (preprocess r s)).map (fun u => ⟨(),u,r.snapshot⟩) :=
  ⟨rfl,(Public.parsed r.snapshot _).1⟩

theorem reading (r : RegistryView) (s m u : String) (x : ℝ) (v : Units)
    (ne : ExpressionCache.method_trim (preprocess r s) ≠ "")
    (found : NumberText.parse (ExpressionCache.method_trim (preprocess r s)) = (m,u))
    (number : Factory.Parser.number m = .ok x) (unit : u ≠ "")
    (parsed : r.snapshot.parse u = .ok v) :
    expression r s = .ok ⟨x,v,r.snapshot⟩ := by
  rw [(ordered r s).1]
  simp [Factory.method_parse_expression, Factory.method_trim, Factory.method_is_empty, ne,
    Factory.call_parse_quantity_string, found, Factory.method_parse, number,
    Factory.method_map_err, Except.mapError, Except.bind, unit, field_inner, method_lock,
    method_unwrap, method_parse_unit_expr, parsed, ScalarOps.method_to_py]

theorem adjacent_unit (r : RegistryView) (s : String) (x : ℝ) (v : Units)
    (m pre integral frac rest : Text) (c : Char)
    (ne : ExpressionCache.method_trim (preprocess r s) ≠ "")
    (trim : NumberText.method_trim (ExpressionCache.method_trim (preprocess r s)).toList =
      m ++ c :: rest)
    (nonempty : m ≠ []) (signpart : signed (m ++ c :: rest) = integral ++ pre)
    (whole : ∀ t ∈ integral, t.isDigit = true)
    (decimal : pre = c :: rest ∨
      (pre = '.' :: (frac ++ c :: rest) ∧ ∀ t ∈ frac, t.isDigit = true))
    (hc : c = 'e' ∨ c = 'E') (noexp : noDigits (signed rest))
    (number : Factory.Parser.number (String.ofList m) = .ok x)
    (untrimmed : NumberText.method_trim (c :: rest) = c :: rest)
    (parsed : r.snapshot.parse (String.ofList (c :: rest)) = .ok v) :
    expression r s = .ok ⟨x,v,r.snapshot⟩ := by
  apply reading r s _ _ x v ne _ number _ parsed
  · unfold NumberText.parse
    rw [adjacent_marker _ _ _ _ _ _ _ trim nonempty signpart whole decimal hc noexp, untrimmed]
  · intro h
    have := congrArg String.toList h
    simp at this
end
end Pintrs.ParseAPI
