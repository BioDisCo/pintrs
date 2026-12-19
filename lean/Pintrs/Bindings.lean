import Pintrs.Complex
import Pintrs.Exceptions

/-! Rust methods exposed by PyO3. Parsing and Python argument extraction are
interfaces. A snapshot observes the same registry through each lock and clone. -/
namespace Pintrs.Bindings
open scoped Classical
noncomputable section

structure Snapshot where
  registry : Registry
  parse : String → Result Units

structure Quantity (α : Type) where
  magnitude : α
  units : Units
  registry : Snapshot

abbrev ScalarQuantity := Quantity ℝ
abbrev ArrayQuantity := Quantity (List ℝ)
abbrev field_registry {α : Type} := @Quantity.registry α
abbrev field_magnitude {α : Type} := @Quantity.magnitude α
abbrev field_units {α : Type} := @Quantity.units α
abbrev field_inner := @id Snapshot
abbrev method_lock := @id Snapshot
abbrev method_unwrap := @id Snapshot
abbrev method_to_py {α : Type} := @Exceptions.toPython α
abbrev method_parse_unit_expr := Snapshot.parse
abbrev method_convert (r : Snapshot) := Rust.convert r.registry
abbrev method_prepare_conversion (r : Snapshot) := Rust.method_prepare_conversion r.registry
abbrev method_get_root_units (r : Snapshot) := Rust.method_get_root_units r.registry
abbrev method_has_offset_units (r : Snapshot) := Rust.method_has_offset_units r.registry
abbrev method_has_log_units (r : Snapshot) := Rust.method_has_log_units r.registry
abbrev call_extract_units_string := @id (Result String)
abbrev call_Arc_clone := @id Snapshot
abbrev call_OnceCell_new := ()
abbrev record_PyQuantity_magnitude_units_registry_cached_dim_cached_registry_obj
    (x : ℝ) (u : Units) (r : Snapshot) (_ _ : Unit) : ScalarQuantity := ⟨x,u,r⟩
abbrev set_magnitude (q : ScalarQuantity) (v : ℝ) := {q with magnitude := v}
abbrev set_units (q : ScalarQuantity) (u : Units) := {q with units := u}
abbrev method_map (q : Result ScalarQuantity) (f : ScalarQuantity → ℝ) := q.map f

def call_Self_from_parts : ℝ → Units → Snapshot → ScalarQuantity :=
  rustFoldFromFile% "../../src/lib.rs" "PyQuantity::from_parts" using Bindings
def method_rebuild : ScalarQuantity → ℝ → Units → ScalarQuantity :=
  rustFoldFromFile% "../../src/lib.rs" "PyQuantity::rebuild" using Bindings
def method_assign_from : ScalarQuantity → ScalarQuantity → Unit × ScalarQuantity :=
  rustStateFromFile% "../../src/lib.rs" "PyQuantity::assign_from" using Bindings
-- The extractor prefixes the Rust name `_to` with `method_`.
set_option linter.style.nameCheck false in
def method__to : ScalarQuantity → String → Result ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::_to" using Bindings
def toUnits : ScalarQuantity → Result String → Result ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::to" using Bindings
def magnitudeAs : ScalarQuantity → Result String → Result ℝ :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::m_as" using Bindings
def inPlace : ScalarQuantity → Result String → Result Unit × ScalarQuantity :=
  rustPyO3StateFromFile% "../../src/lib.rs" "PyQuantity::ito" using Bindings
def method_to_base_units : ScalarQuantity → Result ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::to_base_units" using Bindings
def toRoot : ScalarQuantity → Result ScalarQuantity :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::to_root_units" using Bindings
def method_ito_base_units : ScalarQuantity → Result Unit × ScalarQuantity :=
  rustPyO3StateFromFile% "../../src/lib.rs" "PyQuantity::ito_base_units" using Bindings
def inPlaceRoot : ScalarQuantity → Result Unit × ScalarQuantity :=
  rustPyO3StateFromFile% "../../src/lib.rs" "PyQuantity::ito_root_units" using Bindings

/-- Conversion in place is atomic, even if extracting or parsing the target fails. -/
theorem atomic (q : ScalarQuantity) (arg : Result String) :
    inPlace q arg = match toUnits q arg with
      | .ok q' => (.ok (), q')
      | .error e => (.error e, q) := by
  cases arg with
  | error => rfl
  | ok name =>
    cases hp : q.registry.parse name with
    | error => simp [inPlace, toUnits, method__to, RustFragment.Fold.bindStateResult,
        call_extract_units_string, method_lock, method_unwrap, field_registry,
        method_to_py, method_parse_unit_expr, hp, Except.bind]
    | ok v =>
      cases hc : Rust.convert q.registry.registry q.magnitude q.units v <;>
        simp [inPlace, toUnits, method__to, RustFragment.Fold.bindStateResult,
          call_extract_units_string, method_lock, method_unwrap, field_registry, field_units,
          field_magnitude, method_to_py, method_parse_unit_expr, hp, method_convert,
          hc, Except.bind]
      rfl

theorem scalar_physical (q : ScalarQuantity) (name : String) (v : Units)
    (parse : q.registry.parse name = .ok v) {s d : Scale}
    (hu : Denotes q.registry.registry q.units s) (hv : Denotes q.registry.registry v d)
    (hs : s.Valid) (hd : d.Valid)
    (h : dimension q.registry.registry q.units = dimension q.registry.registry v)
    (hx : d.accepts (s.physical q.magnitude)) :
    ∃ y, toUnits q (.ok name) = .ok ⟨y,v,q.registry⟩ ∧ magnitudeAs q (.ok name) = .ok y ∧
      inPlace q (.ok name) = (.ok (), ⟨y,v,q.registry⟩) ∧ d.physical y = s.physical q.magnitude := by
  obtain ⟨y,hy,phys⟩ := convert_physical hu hv hs hd h _ hx
  have ht : toUnits q (.ok name) = .ok ⟨y,v,q.registry⟩ := by
    simp [toUnits, method__to, call_extract_units_string, method_lock, method_unwrap,
      field_registry, field_units, field_magnitude, method_to_py, method_parse_unit_expr,
      parse, method_convert, hy, Except.bind]
    rfl
  refine ⟨y, ht, ?_, by rw [atomic, ht], phys⟩
  change (toUnits q (.ok name)).map Quantity.magnitude = _
  rw [ht]
  rfl

/-- Registry consistency for a compound expression. Its declared root units
are multiplicative, have unit factor, and span the original dimension. -/
def RootBasis (r : Registry) (u : Units) : Prop :=
  ∀ w : Units, w.Valid → w.get = rootPower r u →
    Denotes r w (.linear 1) ∧ dimension r u = dimension r w

theorem base_physical (q : ScalarQuantity) {s : Scale}
    (hu : Denotes q.registry.registry q.units s) (hs : s.Valid)
    (basis : RootBasis q.registry.registry q.units) :
    ∃ w, w.Valid ∧ w.get = rootPower q.registry.registry q.units ∧
      let out : ScalarQuantity := ⟨s.physical q.magnitude, w, q.registry⟩
      method_to_base_units q = .ok out ∧ toRoot q = .ok out ∧
      method_ito_base_units q = (.ok (), out) ∧ inPlaceRoot q = (.ok (), out) := by
  obtain ⟨w, hw, valid, coords⟩ := root_units q.registry.registry q.units
  obtain ⟨hd, dim⟩ := basis w valid coords
  refine ⟨w, valid, coords, ?_⟩
  have converted : method_to_base_units q =
      .ok ⟨s.physical q.magnitude, w, q.registry⟩ := by
    have guard : (if Rust.method_has_offset_units q.registry.registry q.units then True
        else Rust.method_has_log_units q.registry.registry q.units) ↔
        Special q.registry.registry q.units := special_iff _ _
    simp only [method_to_base_units, Exceptions.outcome_preserved, method_lock, method_unwrap, method_to_py,
      method_get_root_units, field_registry, field_units, field_magnitude, hw,
      method_has_offset_units, method_has_log_units, method_convert, guard, id_eq, Except.bind]
    by_cases h : Special q.registry.registry q.units
    · obtain ⟨y,hy,hp⟩ := convert_physical hu hd hs (by exact one_ne_zero) dim
        q.magnitude (by trivial)
      simp only [Scale.physical, mul_one] at hp
      rw [ite_eq_left h, hy, hp]
      rfl
    · rw [ite_eq_right h, (scale_of hu).2 h]
      rfl
  refine ⟨converted, converted, ?_, ?_⟩ <;>
    simp only [inPlaceRoot, method_ito_base_units, RustFragment.Fold.bindStateResult,
      converted] <;> rfl

abbrev method_as_array {α : Type} := @id (List α)
abbrev method_into_pyarray {α : Type} (xs : List α) (_ : Unit) := xs
abbrev method_mapv {α : Type} (xs : List α) (f : α → α) := xs.map f
abbrev method_apply := Plan.apply
abbrev method_apply_complex := Plan.applyComplex

def method_array_conversion : Snapshot → String → String → Result Plan :=
  rustFoldFromFile% "../../src/lib.rs" "PyUnitRegistry::array_conversion" using Bindings
def realArray : Snapshot → Unit → List ℝ → String → String → Result (List ℝ) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::_convert_array" using Bindings
def complexArray : Snapshot → Unit → List ℂ → String → String → Result (List ℂ) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::_convert_complex_array" using Bindings

private theorem plan_eq (r : Snapshot) (a b : String) (u v : Units)
    (ha : r.parse a = .ok u) (hb : r.parse b = .ok v) :
    method_array_conversion r a b = Rust.method_prepare_conversion r.registry u v := by
  simp [method_array_conversion, field_inner, method_lock, method_unwrap,
    method_parse_unit_expr, method_to_py, ha, hb, Except.bind, method_prepare_conversion]

theorem real_array_physical (r : Snapshot) (a b : String) (u v : Units)
    (ha : r.parse a = .ok u) (hb : r.parse b = .ok v) {s d : Scale}
    (hu : Denotes r.registry u s) (hv : Denotes r.registry v d) (hs : s.Valid) (hd : d.Valid)
    (h : dimension r.registry u = dimension r.registry v)
    (xs : List ℝ) (domain : ∀ x ∈ xs, d.accepts (s.physical x)) :
    ∃ ys, realArray r () xs a b = .ok ys ∧ ys.map d.physical = xs.map s.physical := by
  obtain ⟨p,hp,e⟩ := prepare_physical hu hv hs hd h
  refine ⟨xs.map p.apply, ?_, ?_⟩
  · rw [realArray, plan_eq r a b u v ha hb, hp]
    rfl
  · rw [List.map_map]
    exact List.map_congr_left (fun x hx => e x (domain x hx))

theorem complex_array_physical (r : Snapshot) (a b : String) (u v : Units)
    (ha : r.parse a = .ok u) (hb : r.parse b = .ok v) {s d : Scale}
    (hu : Denotes r.registry u s) (hv : Denotes r.registry v d) (hs : s.Valid) (hd : d.Valid)
    (h : dimension r.registry u = dimension r.registry v)
    (xs : List ℂ) (domain : ∀ x ∈ xs, d.acceptsComplex (s.complexPhysical x)) :
    ∃ ys, complexArray r () xs a b = .ok ys ∧
      ys.map d.complexPhysical = xs.map s.complexPhysical := by
  obtain ⟨p,hp,e⟩ := prepare_correct hu hv h
  refine ⟨xs.map p.applyComplex, ?_, ?_⟩
  · rw [complexArray, plan_eq r a b u v ha hb, hp]
    rfl
  · rw [List.map_map]
    exact List.map_congr_left (fun x hx => complex_physical e hs hd x (domain x hx))

namespace Native
export Pintrs.Bindings (field_magnitude field_registry field_units method_lock method_unwrap
  method_to_py method_parse_unit_expr method_prepare_conversion method_get_root_units)
abbrev call_crate_extract_units_string := call_extract_units_string
abbrev call_drop (_ : Snapshot) := ()
abbrev method_bind (xs : List ℝ) (_ : Unit) := xs
abbrev method_unbind := @id (List ℝ)
abbrev call_convert_array_magnitude := convertArray
abbrev method_rebuild (q : ArrayQuantity) (xs : List ℝ) (u : Units) : ArrayQuantity :=
  ⟨xs,u,q.registry⟩

def toUnits : ArrayQuantity → Unit → Result String → Result ArrayQuantity :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::to" using Native
def magnitudeAs : ArrayQuantity → Unit → Result String → Result (List ℝ) :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::m_as" using Native
def toBase : ArrayQuantity → Unit → Result ArrayQuantity :=
  rustPyO3FromFile% "../../src/array_quantity.rs" "PyArrayQuantity::to_base_units" using Native

theorem base_physical (q : ArrayQuantity) {s : Scale}
    (hu : Denotes q.registry.registry q.units s) (hs : s.Valid)
    (basis : RootBasis q.registry.registry q.units) :
    ∃ w, w.Valid ∧ w.get = rootPower q.registry.registry q.units ∧
      toBase q () = .ok ⟨q.magnitude.map s.physical, w, q.registry⟩ := by
  obtain ⟨w, hw, valid, coords⟩ := root_units q.registry.registry q.units
  obtain ⟨hd, dim⟩ := basis w valid coords
  obtain ⟨p,ys,hp,hy,_,ep⟩ := batch_physical hu hd hs (by exact one_ne_zero) dim
    q.magnitude (fun _ _ => by trivial)
  have he : Scale.physical (.linear 1) = id := funext fun _ => mul_one _
  rw [he, List.map_id] at ep
  refine ⟨w, valid, coords, ?_⟩
  simp [toBase, field_registry, field_units, field_magnitude, method_lock, method_unwrap,
    method_to_py, method_get_root_units, hw, method_prepare_conversion, hp, Except.bind,
    call_convert_array_magnitude, method_bind, hy, method_rebuild, ep]

/-- The native one-dimensional fast path agrees with scalar conversion at every index. -/
theorem array_physical (q : ArrayQuantity) (name : String) (v : Units)
    (parse : q.registry.parse name = .ok v) {s d : Scale}
    (hu : Denotes q.registry.registry q.units s) (hv : Denotes q.registry.registry v d)
    (hs : s.Valid) (hd : d.Valid)
    (h : dimension q.registry.registry q.units = dimension q.registry.registry v)
    (domain : ∀ x ∈ q.magnitude, d.accepts (s.physical x)) :
    ∃ ys, toUnits q () (.ok name) = .ok ⟨ys,v,q.registry⟩ ∧ magnitudeAs q () (.ok name) = .ok ys ∧
      ys.map Except.ok = q.magnitude.map (fun x => Rust.convert q.registry.registry x q.units v) ∧
      ys.map d.physical = q.magnitude.map s.physical := by
  obtain ⟨p,ys,hp,hy,es,ep⟩ := batch_physical hu hv hs hd h _ domain
  refine ⟨ys, ?_, ?_, es, ep⟩ <;>
    simp [toUnits, magnitudeAs, call_crate_extract_units_string, call_extract_units_string,
      method_lock, method_unwrap, field_registry, field_magnitude, field_units, method_to_py,
      method_parse_unit_expr, parse, method_prepare_conversion, hp, method_bind,
      call_convert_array_magnitude, hy, Except.bind, method_unbind, method_rebuild]

end Native
end
end Pintrs.Bindings
