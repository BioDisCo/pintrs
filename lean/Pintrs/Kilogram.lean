import Pintrs.Loading
namespace Pintrs.Kilogram
open RustFragment.Fold Registration
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

namespace Entry
abbrev Scalar := ℝ
abbrev field_root_units (e : UnitRecord) := e.data.root
abbrev field_factor (e : UnitRecord) := e.data.factor
abbrev set_root_units (e : UnitRecord) (u : Units) := {e with data.root := u}
abbrev set_factor (e : UnitRecord) (f : ℝ) := {e with data.factor := f}
abbrev method_powf := Real.rpow
abbrev method_get := Units.get
abbrev method_iter := Units.iter
abbrev method_clone := @id String
abbrev method_to_string := @id String
abbrev call_indexmap_IndexMap_new : Entries ℝ := []
abbrev call_UnitsContainer_from_map := Units.normalize

def promote : UnitRecord → ℝ → Unit × UnitRecord :=
  rustStateFromFile% "../../src/registry.rs" "UnitEntry::promote_gram" using Entry

theorem absent (e : UnitRecord) (k : ℝ) (zero : e.data.root.get "gram" = 0) :
    promote e k = ((),e) := by
  simp [promote,method_get,field_root_units,zero]

private def put (xs : Entries ℝ) (item : String × ℝ) :=
  if item.1 = "gram" then insert xs "kilogram" item.2 else insert xs item.1 item.2

private theorem keys (xs acc : Entries ℝ) (ok : UniqueKeys acc) :
    UniqueKeys (xs.foldl put acc) := by
  induction xs generalizing acc with
  | nil => exact ok
  | cons p xs ih =>
    apply ih
    unfold put
    split <;> exact unique_insert _ _ _ ok

def original (key : String) := if key = "kilogram" then "gram" else key

private theorem find (xs acc : Entries ℝ) (query : String)
    (absent : lookup xs "kilogram" = none)
    (hu : UniqueKeys xs) :
    lookup (xs.foldl put acc) query =
      if query = "gram" then lookup acc query
      else (lookup xs (original query)).or (lookup acc query) := by
  induction xs generalizing acc with
  | nil => simp [lookup]
  | cons p xs ih =>
    obtain ⟨j,r⟩ := p
    have ne : "kilogram" ≠ j := by intro eq; simp [lookup,eq] at absent
    have tail : lookup xs "kilogram" = none := by simpa [lookup,ne] using absent
    obtain ⟨missing,unique⟩ := List.nodup_cons.mp hu
    have no := lookup_absent xs j missing
    rw [List.foldl_cons,ih _ tail unique]
    by_cases g : j = "gram"
    · subst j
      by_cases q : query = "gram" <;> by_cases k : query = "kilogram" <;>
        simp_all [put,lookup,original]
    · by_cases q : query = "gram" <;> by_cases k : query = "kilogram" <;>
        by_cases c : query = j <;> simp_all [put,lookup,original,Ne.symm]

private theorem collect (e : UnitRecord) (acc xs : Entries ℝ) :
    xs.foldl (fun (s : UnitRecord × Entries ℝ) x =>
      if x.1 = "gram" then (s.1,insert s.2 "kilogram" x.2)
      else (s.1,insert s.2 x.1 x.2)) (e,acc) = (e,xs.foldl put acc) := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldl_cons,List.foldl_cons]
    by_cases h : x.1 = "gram" <;> simp only [put,h,ite_false,ite_true] <;> apply ih

private theorem promoted (e : UnitRecord) (k : ℝ) (nz : e.data.root.get "gram" ≠ 0) :
    let root := Units.normalize (e.data.root.entries.foldl put [])
    let factor := e.data.factor * (1 / k ^ e.data.root.get "gram")
    promote e k = ((),{e with data := {e.data with root, factor}}) := by
  simp only [promote,method_get,field_root_units,equal_structural,nz,ite_false,
    method_to_string,method_clone,id_eq,collect]
  rfl

theorem exponents (e : UnitRecord) (k : ℝ) (valid : e.data.root.Valid)
    (fresh : lookup e.data.root.entries "kilogram" = none) (q : String) :
    (promote e k).2.data.root.get q =
      if q = "gram" then 0 else e.data.root.get (original q) := by
  by_cases z : e.data.root.get "gram" = 0
  · rw [absent _ _ z]
    by_cases g : q = "gram"
    · simp [g,z]
    by_cases kg : q = "kilogram"
    · subst q; simp [original,Units.get_eq,getD,fresh] at z ⊢; exact z.symm
    · simp [g,original,kg]
  rw [promoted e k z]
  simp only [Units.get_eq,getD,Units.normalize_lookup _ (keys e.data.root.entries [] (by simp [UniqueKeys])),
    find _ _ q fresh valid.1,lookup]
  split
  · rfl
  · cases h : lookup e.data.root.entries (original q) with
    | none => rfl
    | some v => by_cases hv : v = 0 <;> simp [hv,Option.filter]

theorem physical (e : UnitRecord) (k : ℝ) (hk : 0 < k) :
    let v := (promote e k).2
    v.data.factor * k ^ e.data.root.get "gram" = e.data.factor ∧
    v.data.dim = e.data.dim ∧ v.data.offset = e.data.offset ∧
    v.data.base = e.data.base ∧ v.data.multiplier = e.data.multiplier ∧
    v.name = e.name ∧ v.symbol = e.symbol ∧ v.aliases = e.aliases := by
  by_cases z : e.data.root.get "gram" = 0
  · simp [absent e k z,z]
  simp [promoted e k z,(Real.rpow_pos_of_pos hk (e.data.root.get "gram")).ne']
end Entry

structure State where
  data : Registration.State
  info : Entries Pintrs.Entry
  cache : Entries Units

abbrev field_name_map (s : State) := s.data.names
abbrev field_units (s : State) := s.data.units
abbrev field_prefixes (s : State) := s.data.prefixes
abbrev field_factor := @Prod.fst ℝ (Option String × List String)
abbrev set_name_map (s : State) (m : Entries String) := {s with data.names := m}
abbrev set_units (s : State) (u : Entries UnitRecord) := {s with data.units := u}
abbrev set_unit_expr_cache (s : State) (u : Entries Units) := {s with cache := u}
abbrev set_unit_info_cache (s : State) (v : Entries Pintrs.Entry) := {s with info := v}
abbrev method_contains_key {α : Type} (m : Entries α) (k : String) := lookup m k ≠ none
abbrev method_get := @lookup (ℝ × Option String × List String)
abbrev method_to_string := @id String
abbrev update_promote_gram (e : UnitRecord) (k : ℝ) := (Entry.promote e k).2

def promote : State → Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::promote_kilogram" using Kilogram

theorem skipped (s : State)
    (missing : lookup s.data.prefixes "kilo" = none ∨ lookup s.data.units "gram" = none) :
    promote s = ((),s) := by
  rcases missing with h|h
  · simp [promote,field_prefixes,method_get,h]
  · cases hp : lookup s.data.prefixes "kilo" <;>
      simp [promote,field_prefixes,method_get,hp,field_units,method_contains_key,h]

theorem registered (s : State) (p : PrefixOrder.Item)
    (hp : lookup s.data.prefixes "kilo" = some p)
    (hg : lookup s.data.units "gram" ≠ none) (key : String) :
    let out := (promote s).2
    out.info = [] ∧ out.cache = [] ∧
    lookup out.data.units key =
      (lookup s.data.units key).map (fun e => (Entry.promote e p.1).2) ∧
    lookup out.data.names key =
      if lookup s.data.names "kilogram" = none ∧ key ∈ ["kg","kilograms","kilogram"]
      then some "kilogram" else lookup s.data.names key := by
  have indexed (xs : Entries UnitRecord) :
      lookup (mapValues (fun e => update_promote_gram e p.1) xs) key =
        (lookup xs key).map (fun e => (Entry.promote e p.1).2) := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      rcases x with ⟨k,v⟩
      by_cases h : key = k <;> simp_all [lookup,mapValues,update_promote_gram]
  by_cases h : lookup s.data.names "kilogram" = none <;>
    simp [promote,field_prefixes,method_get,hp,field_units,method_contains_key,hg,
      field_name_map,field_factor,method_to_string,h,
      set_unit_expr_cache,indexed]
  grind

end
end Pintrs.Kilogram
