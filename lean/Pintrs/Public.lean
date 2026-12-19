import Pintrs.Resolution
import Pintrs.QuantityKeys

namespace Pintrs.Public
open Bindings RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

abbrev UnitObject := Quantity Unit
abbrev record_PyUnit_units_registry_cached_registry_obj (u : Units) (r : Snapshot) (_ : Unit) :
    UnitObject := ⟨(),u,r⟩
export Bindings (field_inner field_units field_registry field_magnitude method_to_py
  method_parse_unit_expr method_lock method_unwrap method_get_dimensionality
  call_Arc_clone call_OnceCell_new method_get_root_units method_has_log_units method_convert)
abbrev method_is_non_multiplicative := ScalarOps.method_is_non_multiplicative
abbrev method_get_conversion_factor := ScalarOps.method_get_conversion_factor
abbrev method_to_string {α : Type} := @id α
abbrev method_format_units (_ : Snapshot) := @id Units

def method_unit : Snapshot → String → Result UnitObject :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::unit" using Public
def parse : Snapshot → String → Result UnitObject :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::parse_units" using Public
def convert : Snapshot → ℝ → String → String → Result ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::convert_val" using Public
def special : Snapshot → String → Result Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::_is_non_multiplicative" using Public
def logarithmic : Snapshot → String → Result Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::_is_log_unit" using Public
def ratio : Snapshot → String → String → Result ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::_get_conversion_factor" using Public
def base : Snapshot → String → Result (ℝ × Units) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::_get_root_units" using Public
def method__get_dimensionality : Snapshot → String → Result Units :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::_get_dimensionality" using Public
def format : Snapshot → String → Result Units :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::_format_units" using Public
def method_get_base_units : Snapshot → String → Result (ℝ × UnitObject) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::get_base_units" using Public
def root : Snapshot → String → Result (ℝ × UnitObject) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::get_root_units" using Public
def dim : Snapshot → String → Result Units :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::get_dimensionality" using Public
def compatible : Snapshot → String → String → Result Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::is_compatible_with" using Public
def defaultFormat : Snapshot → String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::default_format" using Public
def reduce : Snapshot → Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::auto_reduce_dimensions" using Public

theorem parsed (r : Snapshot) (a : String) :
    parse r a = (r.parse a).map (fun u => ⟨(),u,r⟩) ∧ format r a = r.parse a ∧
    defaultFormat r = "D" ∧ ¬ reduce r := by
  simp only [parse, method_unit, format, method_lock, method_unwrap, field_inner, id_eq,
    method_parse_unit_expr, method_to_py, Exceptions.outcome_preserved]
  cases r.parse a <;> exact ⟨rfl,rfl,rfl,id⟩

theorem classes (r : Snapshot) (a : String) (u : Units) (ha : r.parse a = .ok u) :
    special r a = .ok (Special r.registry u) ∧
    logarithmic r a = .ok (∃ k p, (k,p) ∈ u.entries ∧ (r.registry k).log ≠ none) := by
  simp [special, logarithmic, method_lock, method_unwrap, field_inner, method_parse_unit_expr,
    method_to_py, ha, Except.bind, method_is_non_multiplicative, ScalarOps.method_is_non_multiplicative,
    special_iff, method_has_log_units, Rust.method_has_log_units, Rust.method_any, Rust.method_iter,
    Rust.method_is_log_unit, Rust.method_get_unit_log, Rust.method_is_some]

theorem roots (r : Snapshot) (a : String) (u : Units) (ha : r.parse a = .ok u) :
    ∃ w, base r a = .ok (factor r.registry u,w) ∧
      root r a = .ok (factor r.registry u,⟨(),w,r⟩) ∧ w.Valid ∧ w.get = rootPower r.registry u := by
  obtain ⟨w,e,v,h⟩ := root_units r.registry u
  refine ⟨w,?_,?_,v,h⟩ <;>
    simp only [base, root, method_get_base_units, method_lock, method_unwrap, field_inner,
      method_parse_unit_expr, id_eq, method_to_py, Exceptions.outcome_preserved, ha, Except.bind,
      method_get_root_units, e]

theorem compatibility (r : Snapshot) (a b : String) (u v : Units)
    (ha : r.parse a = .ok u) (hb : r.parse b = .ok v) :
    let sameDim := dimension r.registry u = dimension r.registry v
    compatible r a b = .ok sameDim ∧
    ratio r a b = (if sameDim then .ok (factor r.registry u / factor r.registry v)
      else .error .dimension) ∧
    (∃ d, dim r a = .ok d ∧ d.Valid ∧ d.get = dimension r.registry u) := by
  obtain ⟨du,eu,vu,gu⟩ := dimensions r.registry u
  obtain ⟨dv,ev,vv,gv⟩ := dimensions r.registry v
  have eq : equal du dv ↔ dimension r.registry u = dimension r.registry v := by
    rw [Units.equal_iff vu vv, ← gu, ← gv, funext_iff]
  refine ⟨?_,?_,du,?_,vu,gu⟩ <;>
    simp [compatible, ratio, dim, method__get_dimensionality, method_lock, method_unwrap,
      field_inner, method_parse_unit_expr, method_to_py, ha, hb, Except.bind,
      method_get_dimensionality, eu, ev, eq, method_get_conversion_factor,
      ScalarOps.method_get_conversion_factor, conversion_factor, method_to_string]

theorem convert_result (r : Snapshot) (x : ℝ) (a b : String) :
    convert r x a b = (r.parse a).bind (fun u => (r.parse b).bind (Rust.convert r.registry x u)) := by
  simp [convert, method_lock, method_unwrap, field_inner, method_parse_unit_expr,
    method_to_py, method_convert]

theorem conservation (r : Snapshot) (x : ℝ) (a b : String) (u v : Units)
    (ha : r.parse a = .ok u) (hb : r.parse b = .ok v)
    {s d : Scale} (hu : Denotes r.registry u s) (hv : Denotes r.registry v d)
    (hs : s.Valid) (hd : d.Valid) (h : dimension r.registry u = dimension r.registry v)
    (domain : d.accepts (s.physical x)) :
    ∃ y, convert r x a b = .ok y ∧ d.physical y = s.physical x := by
  simp only [convert_result, ha, hb, Except.bind]
  exact convert_physical hu hv hs hd h x domain

end
end Pintrs.Public
