import Pintrs.UnitAPI

namespace Pintrs.Catalog
open Bindings RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

structure Table where
  definitions : List (String × Entry)
  prefixes : List Resolution.Prefix
  names : Resolution.Table
  symbol : String → Option String

namespace Index
abbrev field_units := Table.definitions
abbrev field_prefixes := Table.prefixes
abbrev field_dimensionality := Entry.dim
abbrev field_factor := @id ℝ
abbrev method_iter {α : Type} := @id (List α)
abbrev method_keys (l : List (String × Entry)) := l.map Prod.fst
abbrev method_filter {α : Type} (xs : List α) (test : α → Prop) :=
  xs.filter fun x => decide (test x)
abbrev method_map {α β : Type} (xs : List α) (f : α → β) := xs.map f
abbrev method_collect {α : Type} := @id (List α)
abbrev method_clone {α : Type} := @id α
abbrev method_cloned {α : Type} := @id (List α)
abbrev deref := @id Units

def compatibles : Table → Units → List String :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_units_by_dimensionality" using Index
def names : Table → List String :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_all_unit_names" using Index
def prefixes : Table → List Resolution.Prefix :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_all_prefixes" using Index

theorem mem (t : Table) (d : Units) (hd : d.Valid) (k : String) :
    k ∈ compatibles t d ↔ ∃ e, (k,e) ∈ t.definitions ∧ e.dim.get = d.get := by
  simp [compatibles, method_collect, method_map, method_filter, method_iter,
    field_units, field_dimensionality, deref, List.mem_map, Units.equal_iff,
    Entry.valid, hd, funext_iff]

end Index

namespace Symbols
abbrev field_units := Table.symbol
abbrev method_get (s : String → Option String) (k : String) := some (s k)
abbrev field_symbol := @id (Option String)
abbrev method_clone := @id String
abbrev method_to_string := @id String
def render : Table → String → Prop → String :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::get_display_name" using Symbols
end Symbols

class Data where
  catalog : Snapshot → Table
variable [Data]
export Bindings (field_units field_registry field_inner method_to_py method_lock method_unwrap
  method_parse_unit_expr method_get_dimensionality call_Arc_clone call_OnceCell_new)
export Public (record_PyUnit_units_registry_cached_registry_obj)
abbrev method_get_units_by_dimensionality (r : Snapshot) := Index.compatibles (Data.catalog r)
abbrev method_get_all_prefixes (r : Snapshot) := Index.prefixes (Data.catalog r)
abbrev method_is_known_unit (r : Snapshot) := Resolution.known (Data.catalog r).names
abbrev method_get_canonical_name (r : Snapshot) := Resolution.display (Data.catalog r).names
abbrev method_get_display_name (r : Snapshot) := Symbols.render (Data.catalog r)
abbrev method_borrow := @id Snapshot
abbrev method_as_any := @id Snapshot
abbrev method_unbind := @id Snapshot
abbrev method_clone {α : Type} := @id α
abbrev method_set (_ : Unit) (_ : Snapshot) := ()
abbrev method_starts_with (s : String) (c : Char) := s.toList.head? = some c
abbrev macro_format_2 := ScalarOps.macro_format_2
abbrev call_pyo3_exceptions_PyAttributeError_new_err (_ : String) := Error.undefined

def attrs : Snapshot → String → Result Public.UnitObject :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::__getattr__" using Catalog
def copy : Snapshot → Result Snapshot :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::__copy__" using Catalog
def deepcopy : Snapshot → Unit → Result Snapshot :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::__deepcopy__" using Catalog
def contains : Snapshot → String → Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::__contains__" using Catalog
def name : Snapshot → String → Result String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::get_name" using Catalog
def symbol : Snapshot → String → Result String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::get_symbol" using Catalog
def prefixes : Snapshot → List Resolution.Prefix :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::_get_prefixes" using Catalog
def byName : Snapshot → String → Result (List String) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::get_compatible_units" using Catalog
def byQuantity : ScalarQuantity → Result (List String) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::compatible_units" using Catalog
def byUnit : Public.UnitObject → Result (List String) :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnit::compatible_units" using Catalog

theorem enumerate (r : Snapshot) (s : String) (u : Units) (h : r.parse s = .ok u) (x : ℝ) :
    ∃ xs, byName r s = .ok xs ∧ byQuantity ⟨x,u,r⟩ = .ok xs ∧ byUnit ⟨(),u,r⟩ = .ok xs ∧
      ∀ k, k ∈ xs ↔ ∃ e, (k,e) ∈ (Data.catalog r).definitions ∧
        e.dim.get = dimension r.registry u := by
  obtain ⟨d,hd,hv,he⟩ := dimensions r.registry u
  refine ⟨Index.compatibles (Data.catalog r) d, ?_, ?_, ?_, fun k => ?_⟩
  · simp [byName, field_inner, method_lock, method_unwrap, method_parse_unit_expr, h,
      method_to_py, method_get_dimensionality, hd, Except.bind, method_get_units_by_dimensionality]
  · simp [byQuantity, field_registry, field_units, method_lock, method_unwrap,
      method_to_py, method_get_dimensionality, hd, Except.bind, method_get_units_by_dimensionality]
  · simp [byUnit, field_registry, field_units, method_lock, method_unwrap,
      method_to_py, method_get_dimensionality, hd, Except.bind, method_get_units_by_dimensionality]
  · rw [Index.mem _ _ hv, he]


theorem registry (r : Snapshot) (s : String) :
    copy r = .ok r ∧ deepcopy r () = .ok r ∧
    prefixes r = (Data.catalog r).prefixes ∧
    Index.names (Data.catalog r) = (Data.catalog r).definitions.map Prod.fst ∧
    (contains r s ↔ Resolution.known (Data.catalog r).names s) := by
  refine ⟨rfl,rfl,?_,rfl,Iff.rfl⟩
  change List.map id (Data.catalog r).prefixes = _
  simp

theorem lookup_attribute (r : Snapshot) (s : String) (h : s.toList.head? ≠ some '_')
    (known : contains r s) (u : Units) (parsed : r.parse s = .ok u) :
    attrs r s = .ok ⟨(),u,r⟩ := by
  change method_is_known_unit r s at known
  simp [attrs, method_starts_with, h, method_borrow, method_lock, method_unwrap,
    field_inner, known, method_parse_unit_expr, parsed, method_to_py, Except.bind]

theorem display (r : Snapshot) (s k : String) (h : (Data.catalog r).names.sensitive)
    (ha : (Data.catalog r).names.names s = some k) :
    name r s = .ok k ∧ symbol r s = .ok (((Data.catalog r).symbol k).getD k) := by
  have found := Resolution.direct_name _ s k h ha
  simp only [name, symbol, method_to_py, method_lock, method_unwrap, field_inner,
    method_get_canonical_name, id_eq, found, Exceptions.outcome_preserved, Except.bind,
    method_get_display_name, Symbols.render, Symbols.field_units, Symbols.method_get,
    Symbols.field_symbol]
  cases (Data.catalog r).symbol k <;> simp [Option.elim]


namespace Labels
export Bindings (field_registry field_units method_get_dimensionality method_lock
  method_unwrap method_to_py)
class Format where
  cache : ScalarQuantity → Option String
  render : Units → String
  compact : Snapshot → Units → String
variable [Format]
abbrev field_cached_dim := Format.cache
abbrev method_get := @id (Option String)
abbrev method_set (_ : Option String) (_ : String) := ()
abbrev method_clone := @id String
abbrev method_to_string := Format.render
abbrev method_format_units_compact := Format.compact

def method_dimensionality : ScalarQuantity → Result String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::dimensionality" using Labels
def method_dimensionless : ScalarQuantity → Result Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::dimensionless" using Labels
def unitless : ScalarQuantity → Result Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::unitless" using Labels
def check : ScalarQuantity → String → Result Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::check" using Labels
def compact : ScalarQuantity → String :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::_units_str" using Labels

omit [Data] in
theorem render_label (q : ScalarQuantity) (d : Units)
    (computed : method_get_dimensionality q.registry q.units = .ok d)
    (coherent : ∀ s, Format.cache q = some s → s = Format.render d) :
    method_dimensionality q = .ok (Format.render d) := by
  cases hc : Format.cache q with
  | none => simp [method_dimensionality, method_get, field_cached_dim, hc, method_lock,
      method_unwrap, method_to_py, field_registry, field_units, computed, method_to_string,
      Except.bind]
  | some s => simp [method_dimensionality, method_get, field_cached_dim, hc, method_clone,
      coherent s hc]

omit [Data] in
theorem dimension (q : ScalarQuantity) (d : Units)
    (computed : method_get_dimensionality q.registry q.units = .ok d)
    (coherent : ∀ s, Format.cache q = some s → s = Format.render d)
    (empty : Format.render d = "dimensionless" ↔ ∀ k, d.get k = 0) :
    method_dimensionality q = .ok (Format.render d) ∧
    method_dimensionless q = .ok (∀ k, d.get k = 0) ∧ unitless q = method_dimensionless q ∧
    compact q = Format.compact q.registry q.units ∧
    ∀ label, check q label = .ok (Format.render d = label) := by
  have eq := render_label q d computed coherent
  refine ⟨eq,?_,rfl,rfl,fun _ => ?_⟩
  · simp [method_dimensionless, eq, Except.bind, empty]
  · simp [check, method_lock, method_unwrap, method_to_py, field_registry, field_units,
      computed, method_to_string, Except.bind]
end Labels

end
end Pintrs.Catalog
