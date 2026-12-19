import Pintrs.Calls
import Pintrs.Resolution

namespace Pintrs.NameParts
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1300000

structure Index where
  table : Resolution.Table
  prefixNames : String → Option String

abbrev Parts := Calls.Names.Parts
abbrev field_name_map (t : Index) := t.table.names
abbrev field_units (t : Index) := t.table.units
abbrev field_sorted_prefixes (t : Index) := t.table.prefixes
abbrev field_prefix_map := Index.prefixNames
export Resolution (method_iter method_to_string method_contains_key deref method_get method_clone)
abbrev method_prefix_candidate (t : Index) := Resolution.method_prefix_candidate t.table
abbrev method_find_map {α β : Type} (xs : List α) (f : α → Option β) := xs.findSome? f
abbrev method_map {α β : Type} (v : Option α) (f : α → β) := v.map f
abbrev method_unwrap_or := @Option.getD String

def splitName : Index → String → Parts :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::parse_prefix_and_unit" using NameParts
abbrev field_inner := @id Index
abbrev method_lock := @id Index
abbrev method_unwrap := @id Index
abbrev method_get_canonical_name (t : Index) := Resolution.display t.table
abbrev method_parse_prefix_and_unit := splitName
export Bindings (method_to_py)
def publicName : Index → String → Result Parts :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::parse_unit_name" using NameParts

theorem checked (t : Index) (s : String) :
    publicName t s = (Resolution.display t.table s).map (fun _ => splitName t s) := by
  simp only [publicName,field_inner,method_lock,method_unwrap,method_to_py,
    id_eq,Exceptions.outcome_preserved,method_parse_prefix_and_unit,method_get_canonical_name]
  cases Resolution.display t.table s <;> rfl

theorem direct (t : Index) (s k : String) (sensitive : t.table.sensitive)
    (key : t.table.names s = some k) (declared : t.table.units k ≠ none) :
    publicName t s = .ok [("",k,"")] := by
  rw [checked, Resolution.direct_name _ _ _ sensitive key]
  simp [splitName,field_name_map,field_units,Resolution.method_get,key,
    Resolution.method_contains_key,declared,Resolution.method_clone,Resolution.method_to_string,Except.map]

theorem prefixed (t : Index) (s : String) (sensitive : t.table.sensitive)
    (miss : t.table.names s = none) (ps qs : List Resolution.Prefix)
    (p : Resolution.Prefix) (order : t.table.prefixes = ps ++ p :: qs) (k : String)
    (earlier : ∀ a ∈ ps, method_prefix_candidate t s a.1 a.2 = none)
    (hit : method_prefix_candidate t s p.1 p.2 = some (p.2,k)) :
    publicName t s = .ok [((t.prefixNames p.1).getD p.1,k,"")] := by
  have found := Resolution.first_hit t.table s ps qs p order k earlier hit
  rw [checked]
  simp only [Resolution.display,Resolution.field_case_sensitive,sensitive,ite_true,
    Resolution.field_name_map,Resolution.method_to_string,Resolution.method_get,miss,
    Except.bind,found,Option.elim_none,Option.elim_some,id_eq,Except.map,splitName,field_name_map,
    method_find_map,Resolution.method_iter,method_map,Resolution.deref,field_sorted_prefixes,order]
  clear order
  induction ps with
  | nil => simp [hit]
  | cons a ps ih =>
    simpa [earlier a (by simp)] using ih (fun x hx => earlier x (by simp [hx]))

end
end Pintrs.NameParts
