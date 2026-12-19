import Pintrs.Public
import PyO3.Extract

/-! GenericQuantity operates in its original coefficient type. The exact
real interpretation assumes lossless coercions on the executed path. -/
namespace Pintrs.GenericConversion
open Bindings
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 2000000

abbrev Scalar := ℝ
structure Generic where
  mag : ℝ
  label : String
  registry : Snapshot

abbrev field__magnitude := Generic.mag
abbrev field__units_str := Generic.label
abbrev field__registry := Generic.registry
abbrev call_type (_ : ℝ) := @id ℝ
abbrev call_float := @id ℝ
abbrev call_str := @id ℝ
abbrev call_GenericQuantity := Generic.mk
abbrev orElse (p : Prop) (q : Unit → Prop) := p ∨ q ()
abbrev method__is_log_unit (r : Snapshot) (s : String) := Public.logarithmic r s = .ok True
abbrev method__is_non_multiplicative (r : Snapshot) (s : String) := Public.special r s = .ok True
def observe : Result ℝ → ℝ
  | .ok x => x
  | .error _ => 0
abbrev method__get_conversion_factor (r : Snapshot) (a b : String) := observe (Public.ratio r a b)
abbrev method_convert (r : Snapshot) (x : ℝ) (a b : String) := observe (Public.convert r x a b)

def method_to : Generic → String → Generic :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "GenericQuantity.to" using GenericConversion

private theorem affine_law {r : Registry} {u : Units} {s : Scale}
    (hu : Denotes r u s) (hs : s.Valid)
    (h : ¬∃ k p, (k,p) ∈ u.entries ∧ (r k).log ≠ none) :
    (∀ x, s.physical x = x * factor r u + s.physical 0) ∧
    (∀ x, s.accepts x) ∧ factor r u ≠ 0 := by
  cases hu with
  | linear _ => simp [Scale.accepts,Scale.physical,show factor r u ≠ 0 from hs]
  | affine k single _ _ =>
    simp [Scale.accepts,Scale.physical,factor,single,show (r k).factor ≠ 0 from hs]
  | log k single b m params => exact False.elim (h ⟨k,1,by simp [single],by simp [params]⟩)

theorem conservation (r : Snapshot) (x : ℝ) (a b : String) (u v : Units)
    (ha : r.parse a = .ok u) (hb : r.parse b = .ok v)
    {s d : Scale} (hu : Denotes r.registry u s) (hv : Denotes r.registry v d)
    (hs : s.Valid) (hd : d.Valid) (dim : dimension r.registry u = dimension r.registry v)
    (domain : d.accepts (s.physical x)) :
    ∃ y, method_to ⟨x,a,r⟩ b = ⟨y,b,r⟩ ∧ d.physical y = s.physical x := by
  by_cases same : a = b
  · subst b
    have eq : u = v := Except.ok.inj (ha.symm.trans hb)
    subst v
    have sd : s = d := Except.ok.inj ((scale_of hu).1.symm.trans (scale_of hv).1)
    subst d
    exact ⟨x,by simp [method_to, field__units_str,field__magnitude,field__registry,call_GenericQuantity],rfl⟩
  simp only [method_to,field__units_str,field__magnitude,field__registry,call_GenericQuantity,
    RustFragment.Fold.equal_structural, same, ite_false, call_type,call_str,call_float,id_eq,orElse,method__is_log_unit,
    method__is_non_multiplicative,method_convert,method__get_conversion_factor,
    (Public.classes _ _ _ ha).1,(Public.classes _ _ _ hb).1,
    (Public.classes _ _ _ ha).2,(Public.classes _ _ _ hb).2,Except.ok.injEq,eq_iff_iff,iff_true]
  split
  · obtain ⟨y,hy,hp⟩ := Public.conservation r x a b u v ha hb hu hv hs hd dim domain
    exact ⟨y,by rw [hy]; rfl,hp⟩
  · rename_i h
    obtain ⟨ls,_,_⟩ := affine_law hu hs (not_or.mp h).1
    obtain ⟨ld,acc,nz⟩ := affine_law hv hd (not_or.mp h).2
    rw [(Public.compatibility _ _ _ _ _ ha hb).2.1, ite_eq_left dim]
    have mul : x * (factor r.registry u / factor r.registry v) * factor r.registry v =
        x * factor r.registry u := by field_simp
    split
    · obtain ⟨z,hz,hp⟩ := Public.conservation r 0 a b u v ha hb hu hv hs hd dim (acc _)
      rw [zero_div,hz]
      simp only [observe]
      refine ⟨_,rfl,?_⟩
      rw [ld,ls,add_mul,mul,add_assoc,← ld,hp]
    · rename_i hlin
      have z₁ : s.physical 0 = 0 := by rw [(scale_of hu).2 (not_or.mp hlin).1]; simp [Scale.physical]
      have z₂ : d.physical 0 = 0 := by rw [(scale_of hv).2 (not_or.mp hlin).2]; simp [Scale.physical]
      refine ⟨_,rfl,?_⟩
      simp only [observe]
      rw [ld,ls,z₁,z₂,mul]

theorem agrees_with_scalar (r : Snapshot) (x : ℝ) (a b : String) (u v : Units)
    (ha : r.parse a = .ok u) (hb : r.parse b = .ok v)
    {s d : Scale} (hu : Denotes r.registry u s) (hv : Denotes r.registry v d)
    (hs : s.Valid) (hd : d.Valid) (dim : dimension r.registry u = dimension r.registry v)
    (domain : d.accepts (s.physical x)) :
    ∃ y, method_to ⟨x,a,r⟩ b = ⟨y,b,r⟩ ∧ Public.convert r x a b = .ok y := by
  obtain ⟨y,ey,py⟩ := conservation r x a b u v ha hb hu hv hs hd dim domain
  obtain ⟨z,ez,pz⟩ := Public.conservation r x a b u v ha hb hu hv hs hd dim domain
  exact ⟨y,ey,by rw [Scale.injective hd (py.trans pz.symm),ez]⟩

class Names where
  render : Units → String
variable [Names]

def method__get_root_units (r : Snapshot) (a : String) : ℝ × String :=
  match Public.base r a with
  | .ok (k,w) => (k,Names.render w)
  | .error _ => (0,"")

def toBase : Generic → Generic :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "GenericQuantity.to_base_units" using GenericConversion

theorem base_destination (q : Generic) (u : Units) (ha : q.registry.parse q.label = .ok u) :
    ∃ w, w.Valid ∧ w.get = rootPower q.registry.registry u ∧
      toBase q = method_to q (Names.render w) := by
  obtain ⟨w,he,_,hw,hg⟩ := Public.roots _ _ _ ha
  exact ⟨w,hw,hg,by simp [toBase,field__registry,field__units_str,method__get_root_units,he]⟩

/-- The rendered root expression must round trip through the unit parser.
For a root with unit scale the reading is the physical value itself. -/
theorem base_conservation (r : Snapshot) (x : ℝ) (a : String) (u : Units)
    (ha : r.parse a = .ok u) {s : Scale} (hu : Denotes r.registry u s) (hs : s.Valid)
    (roots : ∀ w : Units, w.Valid → w.get = rootPower r.registry u →
      r.parse (Names.render w) = .ok w ∧ Denotes r.registry w (.linear 1) ∧
      dimension r.registry u = dimension r.registry w) :
    ∃ w, w.Valid ∧ w.get = rootPower r.registry u ∧
      toBase ⟨x,a,r⟩ = ⟨s.physical x,Names.render w,r⟩ := by
  obtain ⟨w,hw,gw,e⟩ := base_destination ⟨x,a,r⟩ u ha
  obtain ⟨hb,hv,dim⟩ := roots w hw gw
  obtain ⟨y,ey,py⟩ := conservation r x a _ u w ha hb hu hv hs one_ne_zero dim trivial
  change y * 1 = s.physical x at py
  rw [mul_one] at py
  exact ⟨w,hw,gw,by rw [e,ey,py]⟩

end
end Pintrs.GenericConversion
