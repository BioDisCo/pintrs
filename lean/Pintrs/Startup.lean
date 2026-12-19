import Pintrs.DefinitionFile
import Pintrs.DependencyPass
import Pintrs.Kilogram
namespace Pintrs.Startup
open RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 2400000
set_option maxRecDepth 8192

abbrev Row := DefinitionFile.Entry
abbrev Input := DependencyPass.Input
abbrev Alias := String × List String

structure State where
  data : Registration.State
  raw : Input
  sensitive : Prop
  cache : Entries Units
  info : Entries Entry

class Files where
  read : String → String
abbrev macro_include_str [Files] := Files.read
abbrev call_HashMap_new {α : Type} : Entries α := []
abbrev call_Vec_new {α : Type} : List α := []
abbrev record_UnitRegistry_units_prefixes_name_map_prefix_map_raw_unit_defs_dimensions_case_sensitive_unit_expr_cache_unit_info_cache_sorted_prefixes
    (units : Entries Registration.UnitRecord) (prefixes : Entries PrefixOrder.Item)
    (names pm : Entries String) (raw : Input) (dims : Entries (Option String))
    (caseSensitive : Prop) (cache : Entries Units) (info : Entries Entry)
    (order : List Resolution.Prefix) : State :=
  ⟨⟨names,pm,units,prefixes,dims,order⟩,raw,caseSensitive,cache,info⟩
@[match_pattern] abbrev variant_Definition_Unit := DefinitionFile.Entry.unit
@[match_pattern] abbrev variant_Definition_Dimension := DefinitionFile.Entry.dimension
@[match_pattern] abbrev variant_Definition_Alias := DefinitionFile.Entry.aliases
@[match_pattern] abbrev variant_Definition_Prefix := DefinitionFile.Entry.pref
@[match_pattern] abbrev variant_Definition_Import := DefinitionFile.Entry.file
abbrev field_name {α : Type} := @Prod.fst String α
abbrev field_relation := @Prod.snd String (Option String)
abbrev field_aliases := @Prod.snd String (List String)
abbrev field_dimensions (s : State) := s.data.dimensions
abbrev field_name_map (s : State) := s.data.names
abbrev method_get := @lookup String
abbrev method_clone {α : Type} := @id α
abbrev method_cloned := @id (Option String)
abbrev set_dimensions (s : State) (dims : Entries (Option String)) := {s with data.dimensions := dims}
abbrev set_raw_unit_defs (s : State) (raw : Input) := {s with raw}
abbrev method_add_prefix (s : State) (p : Registration.PrefixRecord) :=
  ((),{s with data := (Registration.addPrefix s.data p).2})
abbrev method_rebuild_sorted_prefixes (s : State) :=
  ((),{s with data := (PrefixOrder.rebuild s.data).2})
abbrev method_register_name (s : State) (a k : String) :=
  ((),{s with data := (Registration.method_register_name s.data a k).2})
abbrev method_promote_kilogram (s : State) :=
  let t := (Kilogram.promote ⟨s.data,s.info,s.cache⟩).2
  ((),{s with data := t.data, cache := t.cache, info := t.info})
variable [Definitions.Grammar] [Loading.Relations]
abbrev method_resolve_all (s : State) (ds : Input) :=
  ((),{s with data := (DependencyPass.solve s.data ds).2})
abbrev call_parser_parse_definitions := DefinitionFile.parse

def start : State → String → String → Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::initialize" using Startup
abbrev update_initialize (s : State) (d c : String) := (start s d c).2
def create [Files] : Result State :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::new" using Startup

def empty : State := ⟨⟨[],[],[],[],[],[]⟩,[],True,[],[]⟩

theorem construct [Files] :
    create = .ok (start empty (Files.read "default_en.txt") (Files.read "constants_en.txt")).2 :=
  rfl

abbrev Batch := State × List Row × Input × List Alias

def includeRow (constants : List Row) (row : Row) : List Row :=
  match row with
  | .file path => if path = "constants_en.txt" then constants else [row]
  | _ => [row]

def prefixOf : Row → Option Registration.PrefixRecord
  | .pref p => some p
  | _ => none
def dimOf : Row → Option (String × Option String)
  | .dimension d => some d
  | _ => none
def unitOf : Row → Option Loading.Declaration
  | .unit d => some d
  | _ => none
def aliasesOf : Row → Option Alias
  | .aliases a => some a
  | _ => none

def prefixes (s : State) (rows : List Row) : State :=
  let registered := (rows.filterMap prefixOf).foldl (fun r p => (method_add_prefix r p).2) s
  (method_rebuild_sorted_prefixes registered).2

def dimensions (s : State) (rows : List Row) : State :=
  (rows.filterMap dimOf).foldl
    (fun r d => set_dimensions r (insert r.data.dimensions d.1 d.2)) s

def aliases (s : State) (entry : Alias) : State :=
  match lookup s.data.names entry.1 with
  | none => s
  | some name => entry.2.foldl (fun r a => (method_register_name r a name).2) s

section
omit [Definitions.Grammar] [Loading.Relations]
private theorem imports (s : State) (xs acc replacement : List Row)
    (step : State × List Row → Row → State × List Row)
    (ok : ∀ t prev d, step (t,prev) d = (t,prev ++ includeRow replacement d)) :
    xs.foldl step (s,acc) = (s,acc ++ xs.flatMap (includeRow replacement)) := by
  induction xs generalizing acc with
  | nil => simp
  | cons d ds ih => rw [List.foldl_cons,ok,ih]; simp

private theorem index_rows (s : State) (xs keep : List Row)
    (step : State × List Row → Row → State × List Row)
    (ok : ∀ t prev d, step (t,prev) d =
      ((prefixOf d).elim t (fun p => (method_add_prefix t p).2),prev)) :
    xs.foldl step (s,keep) =
      ((xs.filterMap prefixOf).foldl (fun t p => (method_add_prefix t p).2) s,keep) := by
  induction xs generalizing s with
  | nil => rfl
  | cons d ds ih =>
    rw [List.foldl_cons,ok,List.filterMap_cons]
    cases prefixOf d <;> apply ih

private theorem collect_rows (s : State) (xs keep : List Row) (us : Input) (as : List Alias)
    (step : Batch → Row → Batch)
    (ok : ∀ t prev units names d, step (t,prev,units,names) d =
      (dimensions t [d],prev,units ++ (unitOf d).toList,names ++ (aliasesOf d).toList)) :
    xs.foldl step (s,keep,us,as) =
      (dimensions s xs,keep,us ++ xs.filterMap unitOf,as ++ xs.filterMap aliasesOf) := by
  induction xs generalizing s us as with
  | nil => simp [dimensions]
  | cons d ds ih =>
    rw [List.foldl_cons,ok,ih]
    simp only [dimensions,List.filterMap_cons]
    cases dimOf d <;> cases unitOf d <;> cases aliasesOf d <;> simp

private theorem act {α : Type} (s : State) (xs : List α) (keep : List Row × Input × List Alias)
    (step : Batch → α → Batch) (applyOne : State → α → State)
    (ok : ∀ t prev d, step (t,prev) d = (applyOne t d,prev)) :
    xs.foldl step (s,keep) = (xs.foldl applyOne s,keep) := by
  induction xs generalizing s with
  | nil => rfl
  | cons d ds ih => rw [List.foldl_cons,ok,ih,List.foldl_cons]
end

def ready (rows : List Row) : State :=
  set_raw_unit_defs (dimensions (prefixes empty rows) rows) (rows.filterMap unitOf)

def finish (s : State) (rows : List Row) : State :=
  let solved := (method_resolve_all s (rows.filterMap unitOf)).2
  (rows.filterMap aliasesOf).foldl aliases (method_promote_kilogram solved).2

theorem order (d c : String) :
    let rows := (DefinitionFile.parse d).flatMap (includeRow (DefinitionFile.parse c))
    start empty d c = ((),finish (ready rows) rows) := by
  unfold start
  dsimp only [call_Vec_new,call_parser_parse_definitions]
  rw [imports empty _ [] (DefinitionFile.parse c)]
  case ok =>
    intro s prev row
    cases row <;> try rfl
    simp only [includeRow,equal_structural]
    split <;> rfl
  simp only [List.nil_append]
  rw [index_rows]
  case ok => intro s prev row; cases row <;> rfl
  dsimp only
  rw [collect_rows]
  case ok => intro t prev us as d; cases d <;> simp [unitOf,aliasesOf,dimensions,dimOf] <;> rfl
  simp only [List.nil_append]
  rw [act _ _ _ _ aliases]
  · rfl
  intro t prev entry
  simp only [method_get,field_name_map,field_name,method_cloned,id_eq,aliases]
  cases lookup t.data.names entry.1 with
  | none => rfl
  | some name =>
    simp only [Option.elim_some,field_aliases]
    rw [act _ _ _ _ (fun t a => (method_register_name t a name).2)]
    intros; rfl

/-- Initialization accepts arbitrary contents for the embedded files.
The dependency solver runs before root promotion and alias registration. -/
theorem loaded [Files] :
    ∃ defaults constants t,
      DefinitionFile.Reads DefinitionFile.normal
        (DefinitionFile.method_lines (Files.read "default_en.txt")) defaults ∧
      DefinitionFile.Reads DefinitionFile.normal
        (DefinitionFile.method_lines (Files.read "constants_en.txt")) constants ∧
      let rows := defaults.flatMap (includeRow constants)
      let s := ready rows
      DependencyPass.Fixed s.data (rows.filterMap unitOf) t ∧
        create = .ok ((rows.filterMap aliasesOf).foldl aliases
          (method_promote_kilogram {s with data := t}).2) := by
  refine ⟨_,_,_,(DefinitionFile.specification _ _).mp rfl,
    (DefinitionFile.specification _ _).mp rfl,DependencyPass.fixed_point _ _,?_⟩
  rw [construct,order]
  rfl

omit [Definitions.Grammar] [Loading.Relations] in
theorem indexed (rows : List Row) : (ready rows).data.order.Pairwise PrefixOrder.Longer := by
  have invariant (ds : List (String × Option String)) (s : State) :
      (ds.foldl (fun r d => set_dimensions r (insert r.data.dimensions d.1 d.2)) s).data.order =
        s.data.order := by
    induction ds generalizing s with
    | nil => rfl
    | cons d ds ih => rw [List.foldl_cons,ih]
  change (dimensions (prefixes empty rows) rows).data.order.Pairwise _
  unfold dimensions
  rw [invariant]
  apply PrefixOrder.ordered

end
end Pintrs.Startup
