import Pintrs.Resolution

namespace Pintrs.Registration
open RustFragment.Fold
open scoped Classical
noncomputable section

structure Named (α : Type) where
  name : String
  symbol : Option String
  aliases : List String
  data : α

abbrev UnitRecord := Named Resolution.Definition
abbrev PrefixRecord := Named ℝ
structure State where
  names : Entries String
  prefixMap : Entries String
  units : Entries UnitRecord
  prefixes : Entries (ℝ × Option String × List String)
  dimensions : Entries (Option String)
  order : List Resolution.Prefix

abbrev field_name_map := State.names
abbrev field_prefix_map := State.prefixMap
abbrev field_units := State.units
abbrev field_prefixes := State.prefixes
abbrev field_name {α : Type} := @Named.name α
abbrev field_symbol {α : Type} := @Named.symbol α
abbrev field_aliases {α : Type} := @Named.aliases α
abbrev field_factor := @Named.data ℝ
abbrev set_name_map (s : State) (xs : Entries String) := {s with names := xs}
abbrev set_prefix_map (s : State) (xs : Entries String) := {s with prefixMap := xs}
abbrev set_units (s : State) (xs : Entries UnitRecord) := {s with units := xs}
abbrev set_prefixes (s : State) (xs : Entries (ℝ × Option String × List String)) :=
  {s with prefixes := xs}
abbrev method_contains_key (xs : Entries String) (key : String) := lookup xs key ≠ none
abbrev method_to_string := @id String
abbrev method_clone {α : Type} := @id α
abbrev macro_format_2 (fmt name : String) :=
  match fmt.toList with
  | '{' :: '}' :: xs => name ++ String.ofList xs
  | _ => fmt.replace "{}" name
abbrev record_PrefixEntry_factor_symbol_aliases (x : ℝ) (s : Option String) (a : List String) :=
  (x,s,a)

def method_register_name : State → String → String → Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::register_name" using Registration
def register : State → UnitRecord → Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::register_unit" using Registration
def addPrefix : State → PrefixRecord → Unit × State :=
  rustStateFromFile% "../../src/registry.rs" "UnitRegistry::add_prefix" using Registration

def ProtectedName (s : State) (q : String) : Prop :=
  lookup s.names q ≠ none ∨ ∀ p : String, q = p ++ "s" → lookup s.prefixMap p ≠ none

def Preserved (s t : State) (q : String) : Prop :=
  lookup t.names q = lookup s.names q ∧ t.prefixMap = s.prefixMap ∧ t.units = s.units

theorem Preserved.trans {s t u : State} {q : String}
    (h : Preserved s t q) (g : Preserved t u q) : Preserved s u q :=
  ⟨g.1.trans h.1, g.2.1.trans h.2.1, g.2.2.trans h.2.2⟩

theorem Preserved.protect {s t : State} {q : String}
    (h : Preserved s t q) (g : ProtectedName s q) : ProtectedName t q := by
  simpa only [ProtectedName, h.1, h.2.1] using g

theorem register_name_preserves (s : State) (q name k : String)
    (guarded : ProtectedName s q) (ne : q ≠ name) :
    Preserved s (method_register_name s name k).2 q := by
  have fmt : macro_format_2 "{}s" name = name ++ "s" := by rfl
  simp only [method_register_name, field_name_map, field_prefix_map, method_to_string, id_eq,
    set_name_map, method_contains_key, fmt, ne_eq, not_not]
  split
  · rename_i hp
    simp only [ensure]
    split
    · simp [Preserved, ne]
    · rename_i hn
      have diff : q ≠ name ++ "s" := by
        intro e
        rcases guarded with old | pre
        · apply old
          simpa [← e, ne] using hn
        · exact pre name e hp
      simp [Preserved, ne, diff]
  · simp [Preserved, ne]

theorem prefix_protected (s : State) (p : String) (known : lookup s.prefixMap p ≠ none) :
    ProtectedName s (p ++ "s") := by
  right
  intro r e
  have same := (String.append_left_inj "s").mp e
  exact same ▸ known

private theorem aliases_preserve (s : State) (aliases : List String) (q k : String)
    (guarded : ProtectedName s q) (ne : q ∉ aliases) :
    Preserved s (aliases.foldl (fun t a => (method_register_name t a k).2) s) q := by
  induction aliases generalizing s with
  | nil => exact ⟨rfl,rfl,rfl⟩
  | cons a rest ih =>
    simp at ne
    have h := register_name_preserves s q a k guarded ne.1
    exact h.trans (ih _ (h.protect guarded) ne.2)

def Implicit {α : Type} (e : Named α) (q : String) : Prop :=
  q ≠ e.name ∧ e.symbol ≠ some q ∧ q ∉ e.aliases

theorem register_preserves (s : State) (e : UnitRecord) (q : String)
    (guarded : ProtectedName s q) (ne : Implicit e q) :
    let t := (register s e).2
    lookup t.names q = lookup s.names q ∧ t.prefixMap = s.prefixMap ∧
    t.units = insert s.units e.name e := by
  obtain ⟨name,symbol,aliases,d⟩ := e
  obtain ⟨hn,hs,ha⟩ := ne
  have h := register_name_preserves s q name name guarded hn
  cases symbol with
  | none =>
    have g := h.trans (aliases_preserve _ aliases q name (h.protect guarded) ha)
    exact ⟨g.1, g.2.1, congrArg (fun xs => insert xs name (⟨name,none,aliases,d⟩ : UnitRecord)) g.2.2⟩
  | some sym =>
    let t := (method_register_name s name name).2
    have neq : q ≠ sym := fun eq => hs (congrArg some eq.symm)
    have hsym : Preserved t {t with names := insert t.names sym name} q :=
      ⟨by simp [neq], rfl,rfl⟩
    have f := h.trans hsym
    have g := f.trans (aliases_preserve _ aliases q name (f.protect guarded) ha)
    exact ⟨g.1, g.2.1, congrArg (fun xs => insert xs name (⟨name,some sym,aliases,d⟩ : UnitRecord)) g.2.2⟩

private theorem prefix_aliases (s : State) (aliases : List String) (p k : String)
    (h : p ∈ aliases ∨ lookup s.prefixMap p = some k) :
    lookup (aliases.foldl (fun t a => set_prefix_map t (insert t.prefixMap a k)) s).prefixMap p =
      some k := by
  induction aliases generalizing s with
  | nil => simpa using h
  | cons a rest ih =>
    apply ih
    by_cases ha : p = a
    · simp [ha]
    · simpa [set_prefix_map, ha] using h

theorem prefix_installed (s : State) (e : PrefixRecord) (p : String)
    (spelling : p = e.name ∨ e.symbol = some p ∨ p ∈ e.aliases) :
    lookup (addPrefix s e).2.prefixMap p = some e.name := by
  obtain ⟨k,symbol,aliases,f⟩ := e
  cases symbol with
  | none =>
    apply prefix_aliases (set_prefix_map s (insert s.prefixMap k k)) aliases p k
    simp at spelling
    rcases spelling with rfl | ha
    · simp
    · exact .inl ha
  | some sym =>
    apply prefix_aliases (set_prefix_map s (insert (insert s.prefixMap k k) sym k)) aliases p k
    simp at spelling
    rcases spelling with rfl | rfl | ha
    · simp
    · simp
    · exact .inl ha

theorem no_plural_collision (s : State) (prefixDef : PrefixRecord) (p : String)
    (spelling : p = prefixDef.name ∨ prefixDef.symbol = some p ∨ p ∈ prefixDef.aliases)
    (e : UnitRecord) (ne : Implicit e (p ++ "s")) :
    let t := (addPrefix s prefixDef).2
    lookup (register t e).2.names (p ++ "s") = lookup t.names (p ++ "s") := by
  have installed := prefix_installed s prefixDef p spelling
  exact (register_preserves _ e _ (prefix_protected _ p (by simp [installed])) ne).1

def table (s : State) (order : List Resolution.Prefix) : Resolution.Table where
  names := lookup s.names
  units k := (lookup s.units k).map Named.data
  prefixes := order
  sensitive := True

theorem strip_join (p suffix : String) :
    Resolution.method_strip_prefix (p ++ suffix) p = some suffix := by
  have starts : (p ++ suffix).startsWith p := by simp [String.startsWith_string_iff]
  have drop : ((p ++ suffix).drop p.length).copy = suffix := by
    apply String.toList_inj.mp
    rw [String.toList_copy_drop, String.toList_append, ← String.length_toList, List.drop_left]
  simp [Resolution.method_strip_prefix, starts, drop]

/-- Registration cannot redirect a previously free prefixed spelling of seconds.
The prefix order is supplied separately by the registry's sorting step. -/
theorem resolve_seconds (s : State) (p k : String) (f : ℝ) (seconds e : UnitRecord)
    (registered : lookup s.prefixMap p ≠ none) (fresh : lookup s.names (p ++ "s") = none)
    (symbolLookup : lookup s.names "s" = some k) (decl : lookup s.units k = some seconds)
    (diff : k ≠ e.name) (free : Implicit e (p ++ "s")) (keep : Implicit e "s")
    (before after : List Resolution.Prefix)
    (skip : ∀ a ∈ before, Resolution.method_prefix_candidate
      (table (register s e).2 (before ++ (p,f) :: after)) (p ++ "s") a.1 a.2 = none) :
    let t := table (register s e).2 (before ++ (p,f) :: after)
    Resolution.known t (p ++ "s") ∧ Resolution.canonical t (p ++ "s") = .ok (p ++ "s") ∧
    Resolution.resolve t (p ++ "s") =
      .ok (f * seconds.data.factor, seconds.data.root, seconds.data.dim) := by
  let t := table (register s e).2 (before ++ (p,f) :: after)
  have pres := register_preserves s e _ (prefix_protected s p registered) free
  have ha := register_preserves s e "s" (.inl (by simp [symbolLookup])) keep
  have hd : t.units k = some seconds.data := by simp [t, table, pres.2.2, diff, decl]
  have ok := Resolution.candidate t (p ++ "s") p "s" k f (strip_join p "s") (by decide)
    (ha.1.trans symbolLookup) (by simp [hd])
  have hit := Resolution.first_hit t _ before after (p,f) rfl k skip ok
  exact Resolution.prefixed t _ k _ _ (pres.1.trans fresh) hit hd

theorem explicit_name (s : State) (name k : String) :
    lookup (method_register_name s name k).2.names name = some k := by
  have ne : name ≠ name ++ "s" := by
    intro eq
    have := congrArg String.length eq
    simp at this
  have fmt : macro_format_2 "{}s" name = name ++ "s" := rfl
  simp only [method_register_name, field_name_map, set_name_map, method_to_string, id_eq, fmt]
  split
  · simp only [ensure]
    split <;> simp [ne]
  · simp

theorem fresh_plural (s : State) (name k : String)
    (allowed : lookup s.prefixMap name = none) (free : lookup s.names (name ++ "s") = none) :
    lookup (method_register_name s name k).2.names (name ++ "s") = some k := by
  have ne : name ++ "s" ≠ name := by
    intro eq
    have := congrArg String.length eq
    simp at this
  have fmt : macro_format_2 "{}s" name = name ++ "s" := rfl
  simp [method_register_name, field_name_map, set_name_map, method_to_string, fmt, field_prefix_map,
    method_contains_key, ensure, allowed, free, ne]

private theorem alias_inserted (s : State) (aliases : List String) (q k : String)
    (mem : q ∈ aliases ∨ lookup s.names q = some k) :
    lookup (aliases.foldl (fun t a => (method_register_name t a k).2) s).names q = some k := by
  induction aliases generalizing s with
  | nil => simpa using mem
  | cons a names ih =>
    apply ih
    by_cases h : q = a
    · exact .inr (h.symm ▸ explicit_name s a k)
    · simp [h] at mem
      rcases mem with later | already
      · exact .inl later
      · exact .inr ((register_name_preserves s q a k (.inl (by simp [already])) h).1.trans already)

theorem explicit_spelling (s : State) (e : UnitRecord) (q : String)
    (declared : q = e.name ∨ e.symbol = some q ∨ q ∈ e.aliases) :
    lookup (register s e).2.names q = some e.name := by
  rcases e with ⟨name,_ | sym,names,d⟩
  · apply alias_inserted (method_register_name s name name).2 names q name
    simp at declared
    rcases declared with rfl | mem
    · exact .inr (explicit_name s _ _)
    · exact .inl mem
  · let t := (method_register_name s name name).2
    apply alias_inserted {t with names := insert t.names sym name} names q name
    simp at declared
    rcases declared with rfl | rfl | mem
    · simp [t,explicit_name]
    · simp
    · exact .inl mem

end
end Pintrs.Registration
