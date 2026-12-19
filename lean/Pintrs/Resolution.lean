import Pintrs.Addition

namespace Pintrs.Resolution
open scoped Classical
noncomputable section

structure Definition where
  factor : ℝ
  root : Units
  dim : Units
  offset : ℝ
  base : Option ℝ
  multiplier : Option ℝ

abbrev Prefix := String × ℝ
structure Table where
  names : String → Option String
  units : String → Option Definition
  prefixes : List Prefix
  sensitive : Prop

abbrev Scalar := ℝ
abbrev field_name_map := Table.names
abbrev field_units := Table.units
abbrev field_sorted_prefixes := Table.prefixes
abbrev field_case_sensitive := Table.sensitive
abbrev field_root_units := Definition.root
abbrev field_dimensionality := Definition.dim
abbrev field_factor := Definition.factor
abbrev field_offset := Definition.offset
abbrev field_logbase := Definition.base
abbrev field_logfactor := Definition.multiplier
abbrev method_get {α : Type} := @id (String → Option α)
abbrev method_contains_key {α : Type} (f : String → Option α) (s : String) := f s ≠ none
abbrev method_is_empty (s : String) := s = ""
abbrev method_clone {α : Type} := @id α
abbrev method_to_string := @id String
abbrev call_Box_new := @id Error
abbrev record_PintError_UndefinedUnitError_unit_name (_ : String) := Error.undefined
abbrev method_iter := @id (List Prefix)
abbrev method_find_map (xs : List Prefix) (f : Prefix → Option (ℝ × String)) := xs.findSome? f
abbrev deref := @id ℝ
abbrev call_Some {α : Type} := @some α
abbrev method_is_some {α : Type} (x : Option α) := x ≠ none
abbrev method_to_lowercase := String.toLower
abbrev macro_format_2 (s t : String) := s.replace "{}" t

def method_strip_prefix (s p : String) : Option String :=
  if s.startsWith p then some (s.drop p.length).toString else none

def method_prefix_candidate : Table → String → String → ℝ → Option (ℝ × String) :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::prefix_candidate" using Resolution
def method_try_strip_prefix : Table → String → Option (ℝ × String) :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::try_strip_prefix" using Resolution
def resolve : Table → String → Result (ℝ × Units × Units) :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::resolve_unit_ref" using Resolution
def canonical : Table → String → Result String :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::resolve_to_canonical" using Resolution
def display : Table → String → Result String :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_canonical_name" using Resolution
def offset : Table → String → ℝ :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_unit_offset" using Resolution
def logParams : Table → String → Option (ℝ × ℝ) :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_unit_log" using Resolution
def known : Table → String → Prop :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::is_known_unit" using Resolution

theorem first_hit (t : Table) (s : String) (ps qs : List Prefix) (p : Prefix)
    (order : t.prefixes = ps ++ p :: qs) (k : String)
    (miss : ∀ a ∈ ps, method_prefix_candidate t s a.1 a.2 = none)
    (hit : method_prefix_candidate t s p.1 p.2 = some (p.2,k)) :
    method_try_strip_prefix t s = some (p.2,k) := by
  simp only [method_try_strip_prefix, field_sorted_prefixes, method_find_map, method_iter,
    id_eq, deref, order]
  clear order
  induction ps with
  | nil => simp [hit]
  | cons a ps ih =>
    simp [miss a (by simp), ih (fun x hx => miss x (by simp [hx]))]

theorem candidate (t : Table) (s p tail k : String) (f : ℝ)
    (h : method_strip_prefix s p = some tail) (ne : tail ≠ "")
    (ha : t.names tail = some k) (reg : t.units k ≠ none) :
    method_prefix_candidate t s p f = some (f,k) := by
  simp [method_prefix_candidate, h, field_name_map, method_get, ha, field_units, reg,
    method_contains_key, method_is_empty, ne, method_clone, call_Some]

theorem direct (t : Table) (name k : String) (d : Definition)
    (ha : t.names name = some k) (decl : t.units k = some d) :
    known t name ∧ canonical t name = .ok k ∧ resolve t name = .ok (d.factor,d.root,d.dim) ∧
    offset t name = d.offset ∧ logParams t name = d.base.bind (fun b =>
      d.multiplier.map fun f => (b,f)) := by
  simp [known, canonical, resolve, offset, logParams, field_name_map, method_get, ha,
    field_units, decl, method_contains_key, method_clone, field_logbase, field_logfactor,
    field_root_units, field_factor, field_dimensionality, field_offset]
  cases d.base <;> cases d.multiplier <;> rfl

theorem prefixed (t : Table) (name k : String) (d : Definition) (p : ℝ)
    (miss : t.names name = none) (hit : method_try_strip_prefix t name = some (p,k))
    (decl : t.units k = some d) :
    known t name ∧ canonical t name = .ok name ∧
    resolve t name = .ok (p*d.factor,d.root,d.dim) := by
  simp [known, canonical, resolve, field_name_map, method_get, miss, hit, field_units,
    decl, method_is_some, method_clone, method_to_string, field_root_units, field_factor,
    field_dimensionality]

theorem unknown (t : Table) (name : String) (ne : name ≠ "dimensionless")
    (miss : t.names name = none) (noPrefix : method_try_strip_prefix t name = none) :
    ¬known t name ∧ canonical t name = .error .undefined ∧ resolve t name = .error .undefined := by
  simp [known, canonical, resolve, method_contains_key, field_name_map, method_get, miss,
    noPrefix, method_is_some, ne, call_Box_new, record_PintError_UndefinedUnitError_unit_name]

theorem direct_name (t : Table) (name k : String) (hs : t.sensitive)
    (ha : t.names name = some k) : display t name = .ok k := by
  simp [display, field_case_sensitive, hs, field_name_map, method_get, method_to_string,
    ha, method_clone, Except.bind]

end
end Pintrs.Resolution
