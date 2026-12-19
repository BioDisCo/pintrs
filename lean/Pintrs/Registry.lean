import Pintrs.Dimensions

/-! Conversion from resolved registry entries through scalar evaluation.
An offset or logarithm requires a single unit raised to the first power. -/
namespace Pintrs
open RustFragment.Fold
open scoped Classical
noncomputable section

namespace Rust
abbrev method_get_unit_log (r : Registry) (k : String) := (r k).log
abbrev method_get_unit_offset (r : Registry) (k : String) := (r k).offset
abbrev method_is_some {α : Type} (x : Option α) := x ≠ none
abbrev method_any {α : Type} (xs : List α) (test : α → Prop) := ∃ x ∈ xs, test x
abbrev deref := @id ℝ
abbrev call_Scale_Linear := Scale.linear
abbrev call_Scale_Affine := Scale.affine
abbrev call_Scale_Logarithmic := Scale.logarithmic
abbrev call_Conversion_Multiplicative := Plan.times
abbrev record_Conversion_ViaRoot_src_dst := Plan.viaRoot
abbrev record_PintError_OffsetUnitCalculusError_src_units_dst_units (_ _ : Unit) :=
  Error.ambiguous
abbrev method_apply := Plan.apply

def method_is_offset_unit : Registry → String → Prop :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::is_offset_unit" using Rust
def method_is_log_unit : Registry → String → Prop :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::is_log_unit" using Rust
def method_has_offset_units : Registry → Units → Prop :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::has_offset_units" using Rust
def method_has_log_units : Registry → Units → Prop :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::has_log_units" using Rust
def method_is_non_multiplicative : Registry → Units → Prop :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::is_non_multiplicative" using Rust
def method_conversion_scale : Registry → Units → Prop → Result Scale :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::conversion_scale" using Rust
def method_prepare_conversion : Registry → Units → Units → Result Plan :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::prepare_conversion" using Rust
def convert : Registry → ℝ → Units → Units → Result ℝ :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::convert" using Rust
end Rust
open Rust

def Special (r : Registry) (u : Units) : Prop :=
  ∃ k p, (k,p) ∈ u.entries ∧ ((r k).offset ≠ 0 ∨ (r k).log ≠ none)

theorem special_iff (r : Registry) (u : Units) :
    method_is_non_multiplicative r u ↔ Special r u := by
  simp only [method_is_non_multiplicative, method_has_offset_units, method_has_log_units,
    method_any, method_iter, method_is_offset_unit, method_is_log_unit,
    method_get_unit_offset, method_get_unit_log, method_is_some, unequal_structural,
    Prod.exists, Special, ite_prop_iff_or]
  grind

/-- The scale of a legal unit expression, specified by its registry metadata. -/
inductive Denotes (r : Registry) (u : Units) : Scale → Prop where
  | linear (h : ¬ Special r u) : Denotes r u (.linear (factor r u))
  | affine (k : String) (single : u.entries = [(k,1)]) (off : (r k).offset ≠ 0)
      (noLog : (r k).log = none) : Denotes r u (.affine (r k).factor (r k).offset)
  | log (k : String) (single : u.entries = [(k,1)]) (b m : ℝ)
      (params : (r k).log = some (b,m)) : Denotes r u (.logarithmic (r k).factor b m)

def Ambiguous (r : Registry) (u : Units) : Prop :=
  Special r u ∧ ∀ k, u.entries ≠ [(k,1)]

theorem scale_of {r : Registry} {u : Units} {s : Scale} (h : Denotes r u s) :
    method_conversion_scale r u (Special r u) = .ok s ∧
    (¬ Special r u → s = .linear (factor r u)) := by
  cases h with
  | linear h => simp [method_conversion_scale, h, root_factor, Except.bind, call_Scale_Linear]
  | affine k single off noLog =>
    have sp : Special r u := ⟨k,1,by simp [single],Or.inl off⟩
    simp [method_conversion_scale, sp, method_iter, method_next, method_len, single, deref,
      cached_factor, Except.bind, method_get_unit_log, noLog, call_Scale_Affine,
      method_get_unit_offset]
  | log k single b m params =>
    have sp : Special r u := ⟨k,1,by simp [single],Or.inr (by simp [params])⟩
    simp [method_conversion_scale, sp, method_iter, method_next, method_len, single, deref,
      cached_factor, Except.bind, method_get_unit_log, params, call_Scale_Logarithmic]

private theorem invalid_scale {r : Registry} {u : Units} (h : Ambiguous r u) :
    method_conversion_scale r u (Special r u) = .error .ambiguous := by
  obtain ⟨sp,bad⟩ := h
  simp only [method_conversion_scale, sp, not_true, ite_false, method_iter, method_next,
    method_len, deref, id_eq, equal_structural, call_Box_new,
    record_PintError_OffsetUnitCalculusError_src_units_dst_units]
  cases he : u.entries with
  | nil => rfl
  | cons p tail =>
    obtain ⟨k,v⟩ := p
    cases tail with
    | nil =>
      have hn : v ≠ 1 := fun hv => bad k (by rw [he, hv])
      simp [hn]
    | cons => simp

theorem incompatible {r : Registry} {u v : Units} (h : dimension r u ≠ dimension r v) :
    method_prepare_conversion r u v = .error .dimension := by
  obtain ⟨du,eu,hu,gu⟩ := dimensions r u
  obtain ⟨dv,ev,hv,gv⟩ := dimensions r v
  have ne : unequal du dv := fun e => h
    (gu.symm.trans ((funext ((Units.equal_iff hu hv).mp e)).trans gv))
  simp [method_prepare_conversion, conversion_factor, h, eu, ev, ne, Except.bind,
    call_Box_new, record_PintError_DimensionalityError_src_units_dst_units_src_dim_dst_dim]

/-- Every expression either has a physical scale or has a misplaced special unit. -/
theorem classify (r : Registry) (u : Units) : (∃ s, Denotes r u s) ∨ Ambiguous r u := by
  by_cases sp : Special r u
  · by_cases single : ∃ k, u.entries = [(k,1)]
    · obtain ⟨k, hk⟩ := single
      left
      cases hl : (r k).log with
      | none =>
        have ho : (r k).offset ≠ 0 := by simpa [Special, hk, hl] using sp
        exact ⟨_, .affine k hk ho hl⟩
      | some bm => exact ⟨_, .log k hk bm.1 bm.2 hl⟩
    · exact .inr ⟨sp, not_exists.mp single⟩
  · exact .inl ⟨_, .linear sp⟩

private theorem prepare_special {r : Registry} {u v : Units}
    (h : dimension r u = dimension r v) (sp : Special r u ∨ Special r v) :
    method_prepare_conversion r u v =
      (method_conversion_scale r u (Special r u)).bind fun a =>
        (method_conversion_scale r v (Special r v)).bind fun b => .ok (.viaRoot a b) := by
  obtain ⟨du,eu,hu,gu⟩ := dimensions r u
  obtain ⟨dv,ev,hv,gv⟩ := dimensions r v
  have he : ¬ unequal du dv :=
    not_not.mpr ((Units.equal_iff hu hv).mpr (congrFun (gu.trans (h.trans gv.symm))))
  have guard : ¬ (if ¬ Special r u then ¬ Special r v else False) := by split <;> tauto
  simp only [method_prepare_conversion, special_iff, ite_eq_right guard, eu, ev, Except.bind,
    ite_eq_right he, record_Conversion_ViaRoot_src_dst]

theorem ambiguous {r : Registry} {u v : Units} (h : dimension r u = dimension r v)
    (bad : Ambiguous r u ∨ Ambiguous r v) :
    method_prepare_conversion r u v = .error .ambiguous := by
  rw [prepare_special h (bad.imp And.left And.left)]
  rcases bad with bad | bad
  · rw [invalid_scale bad]
    rfl
  · rcases classify r u with ⟨s,hs⟩ | hu
    · rw [(scale_of hs).1, invalid_scale bad]
      rfl
    · rw [invalid_scale hu]
      rfl

/-- The factor shortcut is available only for two linear scales. -/
inductive Implements : Plan → Scale → Scale → Prop where
  | linear (a b : ℝ) : Implements (.times (a/b)) (.linear a) (.linear b)
  | viaRoot (s d : Scale) : Implements (.viaRoot s d) s d

theorem prepare_correct {r : Registry} {u v : Units} {s d : Scale}
    (hu : Denotes r u s) (hv : Denotes r v d) (h : dimension r u = dimension r v) :
    ∃ p, method_prepare_conversion r u v = .ok p ∧ Implements p s d := by
  obtain ⟨eu,lu⟩ := scale_of hu
  obtain ⟨ev,lv⟩ := scale_of hv
  by_cases sp : Special r u ∨ Special r v
  · rw [prepare_special h sp, eu, ev]
    exact ⟨_, rfl, .viaRoot s d⟩
  · obtain ⟨su,sv⟩ := not_or.mp sp
    rw [lu su, lv sv]
    refine ⟨_, ?_, .linear _ _⟩
    simp [method_prepare_conversion, special_iff, su, sv, conversion_factor, h,
      Except.bind, call_Conversion_Multiplicative]

/-- A single plan works for every admissible reading in the given units. -/
theorem prepare_physical {r : Registry} {u v : Units} {s d : Scale}
    (hu : Denotes r u s) (hv : Denotes r v d) (hs : s.Valid) (hd : d.Valid)
    (h : dimension r u = dimension r v) :
    ∃ p, method_prepare_conversion r u v = .ok p ∧
      ∀ x, d.accepts (s.physical x) → d.physical (p.apply x) = s.physical x := by
  obtain ⟨p,hp,e⟩ := prepare_correct hu hv h
  refine ⟨p, hp, ?_⟩
  cases e with
  | linear a b => exact fun x _ => times_physical a b x hd
  | viaRoot a b => exact fun x => viaRoot_physical _ _ x hs hd

/-- Changing units preserves the physical value and has a unique result. -/
theorem convert_physical {r : Registry} {u v : Units} {s d : Scale}
    (hu : Denotes r u s) (hv : Denotes r v d) (hs : s.Valid) (hd : d.Valid)
    (h : dimension r u = dimension r v) (x : ℝ) (hx : d.accepts (s.physical x)) :
    ∃ y, convert r x u v = .ok y ∧ d.physical y = s.physical x := by
  obtain ⟨p,hp,e⟩ := prepare_physical hu hv hs hd h
  exact ⟨p.apply x, by rw [convert, hp]; rfl, e x hx⟩

theorem reject_incompatible {r : Registry} {u v : Units}
    (h : dimension r u ≠ dimension r v) (x : ℝ) :
    convert r x u v = .error .dimension := by rw [convert, incompatible h]; rfl

theorem reject_ambiguous {r : Registry} {u v : Units} (h : dimension r u = dimension r v)
    (bad : Ambiguous r u ∨ Ambiguous r v) (x : ℝ) :
    convert r x u v = .error .ambiguous := by rw [convert, ambiguous h bad]; rfl

/-- Converting back recovers the original reading. This includes log-to-offset
and offset-to-log conversions whenever the logarithm has positive input. -/
theorem round_trip {r : Registry} {u v : Units} {s d : Scale}
    (hu : Denotes r u s) (hv : Denotes r v d) (hs : s.Valid) (hd : d.Valid)
    (h : dimension r u = dimension r v) (x : ℝ) (hx : d.accepts (s.physical x)) :
    ∃ y, convert r x u v = .ok y ∧ convert r y v u = .ok x := by
  obtain ⟨y,ey,hy⟩ := convert_physical hu hv hs hd h x hx
  have ok : s.accepts (d.physical y) := by
    rw [hy]
    cases s with
    | logarithmic f b m =>
      obtain ⟨hf,hb,_⟩ := hs
      exact mul_pos hf (Real.rpow_pos_of_pos hb _)
    | _ => trivial
  obtain ⟨z,ez,hz⟩ := convert_physical hv hu hd hs h.symm y ok
  exact ⟨y, ey, (Scale.injective hs (hz.trans hy)) ▸ ez⟩

/-- The same plan sends every element of any finite array to the scalar
result, preserving order and length, including for empty inputs. -/
theorem batch_physical {r : Registry} {u v : Units} {s d : Scale}
    (hu : Denotes r u s) (hv : Denotes r v d) (hs : s.Valid) (hd : d.Valid)
    (h : dimension r u = dimension r v) (xs : List ℝ)
    (domain : ∀ x ∈ xs, d.accepts (s.physical x)) :
    ∃ p ys, method_prepare_conversion r u v = .ok p ∧ convertArray xs p = .ok ys ∧
      ys.map Except.ok = xs.map (fun x => convert r x u v) ∧
      ys.map d.physical = xs.map s.physical := by
  obtain ⟨p,hp,e⟩ := prepare_physical hu hv hs hd h
  refine ⟨p, _, hp, array_eq_map xs p, ?_, ?_⟩
  · simp [List.map_map, convert, hp, Except.bind, method_apply, Function.comp_def]
  · rw [List.map_map]
    exact List.map_congr_left (fun x hx => e x (domain x hx))

end
end Pintrs
