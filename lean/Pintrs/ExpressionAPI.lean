import Pintrs.ProductEvaluation
import Pintrs.DefinitionAPI
import Pintrs.GroupingAPI
import Pintrs.Factory

namespace Pintrs.ExpressionAPI
open scoped Classical
open Evaluation UnitLexing RustFragment.Fold
open Definitions (method_trim)
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

/-- On a successful finite run the choice of error for exhausted proof depth
is irrelevant. The theorems below hold for every such choice. -/
def project {α : Type} (fallback : Error) (x : Eval α) : Result α :=
  x.mapError fun e => e.getD fallback

abbrev table (s : Registration.State) := Registration.table s s.order

def cache (t : Resolution.Table) (depth : Nat) (fallback : Error) (xs : Entries Units)
    (info : Entries Entry) : ExpressionCache.State :=
  let c := layer t depth
  ⟨fun ts => project fallback (unitTarget {c with units := unitEval c} ts),xs,info⟩

abbrev field_inner := @id Registration.State
abbrev method_lock := @id Registration.State
abbrev method_unwrap := @id Registration.State
abbrev method_is_known_unit (s : Registration.State) := Resolution.known (table s)
def known : Registration.State → String → Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyUnitRegistry::__contains__" using ExpressionAPI

variable [dec : Lexing.Decimal]
@[instance_reducible] def relations (depth : Nat) (fallback : Error) : Loading.Relations :=
  { toDecimal := dec
    tokens := fun s ts => project fallback (relationEval (layer (table s) depth) ts) }

structure Valid (t : Resolution.Table) (raw : String) (depth : Nat) (m : Meaning) : Prop where
  nonempty : method_trim raw ≠ ""
  ordinary : method_trim raw ≠ "dimensionless"
  nonbase : method_trim raw ≠ "[]"
  balanced : Grouping.Balanced 0 (method_trim raw).toList
  parsed : ∃ ts, Reachable (method_trim raw).toList ts (method_trim raw).toList.length ∧
    Evaluation.Denotes t depth ts m

variable (s : Registration.State) (depth : Nat) (fallback : Error) (raw : String) (m : Meaning)

theorem parse_both (h : Valid (table s) raw depth m) (xs : Entries Units) (info : Entries Entry)
    (sound : ExpressionCache.Sound (cache (table s) depth fallback xs info)) :
    ∃ u v, (ExpressionCache.parse (cache (table s) depth fallback xs info) raw).1 =
        (if m.coefficient = 1 then .ok u else .error .definition) ∧
      @Loading.Relations.eval (relations depth fallback) s raw = .ok v ∧ Represents m u v := by
  obtain ⟨ts,reach,expr⟩ := h.parsed
  obtain ⟨u,v,hu,hv,rep⟩ := evaluate _ _ _ _ expr
  have lex := (success_iff _ _).mpr reach
  refine ⟨u,v,?_,?_,rep⟩
  · rw [(ExpressionCache.transparent _ sound raw).1]
    simp only [ExpressionCache.method_trim,h.nonempty,h.ordinary,or_self,ite_false,
      ExpressionCache.State.evaluate,Grouping.correct,h.balanced,ite_true,Except.bind,lex,cache,Evaluation.target _ _ hu]
    split <;> rfl
  · unfold Loading.Relations.eval
    rw [ExpressionCache.relation_checked _ raw h.nonempty h.nonbase]
    change (if Grouping.Balanced 0 (method_trim raw).toList then
      (check (method_trim raw).toList).bind _ else _) = _
    simp only [h.balanced,ite_true,lex]
    change project fallback (relationEval (layer (table s) depth) ts) = _
    rw [hv]
    rfl

theorem uncached (h : Valid (table s) raw depth m) :
    ∃ u v, (ExpressionCache.parse (cache (table s) depth fallback [] []) raw).1 =
        (if m.coefficient = 1 then .ok u else .error .definition) ∧
      @Loading.Relations.eval (relations depth fallback) s raw = .ok v ∧ Represents m u v :=
  parse_both s depth fallback raw m h [] [] (by simp [ExpressionCache.Sound,cache,lookup])

/-- The wrapper's duplicate-name check, attribute parser, relation evaluator
and registration all see the same case-sensitive registry snapshot. -/
theorem define (grammarDepth : Nat) (aliases : String → Result Unit) (text : String)
    (h : DefinitionAPI.Candidate text) (fresh : ¬Resolution.known (table s) (DefinitionAPI.key text))
    {l main rest n r names a} (line : DefinitionAPI.UnitLine text l main rest n r names)
    (attrs : @UnitText.Attributes (Lexing.grammar grammarDepth) (DefinitionAPI.attributes rest) (some a))
    (notBase : ¬UnitText.base (method_trim r)) (expr : Valid (table s) (method_trim r) depth m)
    (q : String) (declared : q = method_trim n ∨ q ∈ UnitText.usable names ++ a.2.2.2) :
    let d := UnitText.declaration n r names a
    let t := (@DefinitionAPI.Registry.unit (relations depth fallback) s d).2
    let view := @DefinitionAPI.registry (Lexing.grammar grammarDepth) (relations depth fallback)
      s (known s) aliases
    ∃ u v, Represents m u v ∧
      (ExpressionCache.parse (cache (table s) depth fallback [] []) (method_trim r)).1 =
        (if m.coefficient = 1 then .ok u else .error .definition) ∧
      DefinitionAPI.define view text = .ok () ∧
      lookup t.names q = some (method_trim n) ∧
      lookup t.units (method_trim n) = some (Loading.entry d m.factor v.2.1 v.2.2) := by
  obtain ⟨u,⟨f,root,dim⟩,parsed,resolved,rep⟩ := uncached s depth fallback _ m expr
  refine ⟨u,(f,root,dim),rep,parsed,?_⟩
  rw [← rep.factor]
  exact @DefinitionAPI.derived (Lexing.grammar grammarDepth) (relations depth fallback)
    s (known s) aliases text h fresh l main rest n r names a line attrs notBase expr.nonbase
    f root dim resolved q declared

omit dec in
theorem equivalent {u v : Units} (hu : u.Valid) (hv : v.Valid)
    (h : ∀ k, u.get k = v.get k) : u.entries.Perm v.entries :=
  (same_iff_perm hu.1 hv.1).mp ((Units.equal_iff hu hv).mpr h)

omit dec in
theorem transport (r : Registry) {u v : Units} (perm : u.entries.Perm v.entries)
    {dst : Scale} (h : Pintrs.Denotes r u dst) :
    Pintrs.Denotes r v dst ∧ dimension r u = dimension r v := by
  refine ⟨?_,funext fun k => (perm.map fun (x : String × ℝ) => (r x.1).dim.get k * x.2).sum_eq⟩
  cases h with
  | linear no =>
    have f : factor r u = factor r v := (perm.map fun (x : String × ℝ) => (r x.1).factor ^ x.2).prod_eq
    rw [f]
    exact .linear (by
      rintro ⟨k,p,mem,special⟩
      exact no ⟨k,p,perm.mem_iff.mpr mem,special⟩)
  | affine k single off noLog =>
    exact .affine k (List.perm_singleton.mp (perm.symm.trans (by rw [single]))) off noLog
  | log k single b x params =>
    exact .log k (List.perm_singleton.mp (perm.symm.trans (by rw [single]))) b x params

open Bindings

/-- Target text is specified by its exponents. The reference container may
list them in any order. No successful parse or conversion is assumed. -/
theorem physical (h : Valid (table s) raw depth m) (xs : Entries Units) (info : Entries Entry)
    (sound : ExpressionCache.Sound (cache (table s) depth fallback xs info))
    (unity : m.coefficient = 1) (ctx : Bridge.State) (r : Registry) (x : ℝ) (src target : Units)
    (valid : target.Valid) (names : ∀ k, target.get k = m.names k)
    {a b : Scale} (hu : Pintrs.Denotes r src a) (hv : Pintrs.Denotes r target b)
    (ha : a.Valid) (hb : b.Valid) (hd : dimension r src = dimension r target)
    (hx : b.accepts (a.physical x)) :
    let c := cache (table s) depth fallback xs info
    let q : ScalarQuantity := ⟨x,src,⟨r,fun key => (ExpressionCache.parse c key).1⟩⟩
    ∃ y u, target.entries.Perm u.entries ∧
      Bridge.publicCall ctx q (.text raw) = .ok (.ok ⟨y,u,q.registry⟩) ∧
      magnitudeAs q (.ok raw) = .ok y ∧
      inPlace q (.ok raw) = (.ok (),⟨y,u,q.registry⟩) ∧ b.physical y = a.physical x := by
  let c := cache (table s) depth fallback xs info
  let q : ScalarQuantity := ⟨x,src,⟨r,fun key => (ExpressionCache.parse c key).1⟩⟩
  obtain ⟨u,v,parsed,_,rep⟩ := parse_both s depth fallback raw m h xs info sound
  rw [ite_eq_left unity] at parsed
  have perm := equivalent valid rep.valid (fun k => (names k).trans (rep.names k).symm)
  obtain ⟨scale,dim⟩ := transport r perm hv
  obtain ⟨y,t,ma,ip,hy⟩ := scalar_physical q raw u parsed hu scale ha hb (hd.trans dim) hx
  refine ⟨y,u,perm,?_,ma,ip,hy⟩
  exact congrArg Except.ok (Bridge.success ctx t)

/-- A non-unit numeric coefficient is rejected before caching or mutation.
The same input still has a well-defined scale in a declaration. -/
theorem reject_scale (h : Valid (table s) raw depth m) (xs : Entries Units) (info : Entries Entry)
    (sound : ExpressionCache.Sound (cache (table s) depth fallback xs info))
    (scaled : m.coefficient ≠ 1) (ctx : Bridge.State) (r : Registry) (x : ℝ) (src : Units) :
    let c := cache (table s) depth fallback xs info
    let q : ScalarQuantity := ⟨x,src,⟨r,fun key => (ExpressionCache.parse c key).1⟩⟩
    ExpressionCache.parse c raw = (.error .definition,c) ∧
    Bridge.publicCall ctx q (.text raw) = .ok (.error (some .definition)) ∧
    magnitudeAs q (.ok raw) = .error .definition ∧
    inPlace q (.ok raw) = (.error .definition,q) ∧
    ∃ roots dims, @Loading.Relations.eval (relations depth fallback) s raw =
      .ok (m.factor,roots,dims) := by
  obtain ⟨u,⟨f,roots,dims⟩,parsed,rel,rep⟩ := parse_both s depth fallback raw m h xs info sound
  rw [ite_eq_right scaled] at parsed
  have unchanged := (ExpressionCache.transparent _ sound raw).2.2.2.2.1 _ parsed
  obtain ⟨_,ma,ip,via⟩ := Grouping.reject_parse _ r x src ctx raw parsed
  refine ⟨Prod.ext parsed unchanged,congrArg Except.ok via,ma,ip,roots,dims,?_⟩
  rw [← rep.factor]
  exact rel

theorem Valid.unique {t text n k x y} (h : Valid t text n x) (g : Valid t text k y) :
    x = y := by
  obtain ⟨ts,scan,a⟩ := h.parsed
  obtain ⟨us,scan',b⟩ := g.parsed
  have tokens := ((success_iff _ _).mpr scan).symm.trans ((success_iff _ _).mpr scan')
  cases Except.ok.inj tokens
  exact Evaluation.unique a b

theorem Valid.deeper {t text n k x} (h : Valid t text n x) (le : n ≤ k) :
    Valid t text k x := by
  obtain ⟨ts,scan,deriv⟩ := h.parsed
  exact ⟨h.nonempty,h.ordinary,h.nonbase,h.balanced,ts,scan,sufficient deriv le⟩

def snapshot (r : Registry) (c : ExpressionCache.State) : Snapshot :=
  ⟨r,fun key => (ExpressionCache.parse c key).1⟩

section
variable [Factory.ArrayConversion]
local instance : Factory.Parser := ⟨dec.parse⟩

theorem reject_construction (h : Valid (table s) raw depth m) (xs : Entries Units)
    (info : Entries Entry) (sound : ExpressionCache.Sound (cache (table s) depth fallback xs info))
    (scaled : m.coefficient ≠ 1) (r : Registry) (x : Factory.Input)
    (numeric : x.tag = .float ∨ x.tag = .int) :
    let reg := snapshot r (cache (table s) depth fallback xs info)
    Public.method_unit reg raw = .error .definition ∧
    Public.parse reg raw = .error .definition ∧
    Factory.make ⟨reg,False,none⟩ x (some raw) =
      .reading (.error (.domain .definition)) := by
  let reg := snapshot r (cache (table s) depth fallback xs info)
  obtain ⟨u,_,parsed,_,_⟩ := parse_both s depth fallback raw m h xs info sound
  rw [ite_eq_right scaled] at parsed
  have err : reg.parse raw = .error .definition := parsed
  change Public.method_unit reg raw = _ ∧ Public.parse reg raw = _ ∧ _
  refine ⟨?_,?_,?_⟩
  · change Public.parse reg raw = _
    rw [(Public.parsed reg raw).1,err]
    rfl
  · rw [(Public.parsed reg raw).1,err]
    rfl
  · rw [Factory.direct _ _ _ (by simp) numeric,Factory.fast_spec]
    change Factory.Built.reading ((reg.parse raw).mapError _ |>.map _) = _
    rw [err]
    rfl

/-- Both source and destination come from text. The reference scales are
specified using unordered unit maps, independently of the parser's output. -/
theorem create_and_convert (xs : Entries Units) (info : Entries Entry)
    (sound : ExpressionCache.Sound (cache (table s) depth fallback xs info))
    (dst : String) (out : Meaning) (a : Valid (table s) raw depth m)
    (b : Valid (table s) dst depth out) (srcOne : m.coefficient = 1)
    (dstOne : out.coefficient = 1) (ctx : Bridge.State) (r : Registry) (x : Factory.Input)
    (numeric : x.tag = .float ∨ x.tag = .int) (u v : Units) (hu : u.Valid) (hv : v.Valid)
    (source : ∀ k, u.get k = m.names k) (target : ∀ k, v.get k = out.names k)
    {fromScale toScale : Scale} (src : Pintrs.Denotes r u fromScale)
    (dest : Pintrs.Denotes r v toScale) (hs : fromScale.Valid) (hd : toScale.Valid)
    (dims : dimension r u = dimension r v) (domain : toScale.accepts (fromScale.physical x.value)) :
    let c := cache (table s) depth fallback xs info
    let reg := snapshot r c
    ∃ (z w : Units) (y : ℝ),
      u.entries.Perm z.entries ∧ v.entries.Perm w.entries ∧
      (ExpressionCache.parse (ExpressionCache.parse c raw).2 dst).1 = .ok w ∧
      Factory.make ⟨reg,False,none⟩ x (some raw) = .reading (.ok ⟨x.value,z,reg⟩) ∧
      Bridge.publicCall ctx ⟨x.value,z,reg⟩ (.text dst) = .ok (.ok ⟨y,w,reg⟩) ∧
      toScale.physical y = fromScale.physical x.value := by
  obtain ⟨u',_,pa,_,ra⟩ := parse_both s depth fallback raw m a xs info sound
  obtain ⟨v',_,pb,_,rb⟩ := parse_both s depth fallback dst out b xs info sound
  rw [ite_eq_left srcOne] at pa
  rw [ite_eq_left dstOne] at pb
  have left := equivalent hu ra.valid (fun k => (source k).trans (ra.names k).symm)
  have right := equivalent hv rb.valid (fun k => (target k).trans (rb.names k).symm)
  obtain ⟨su,du⟩ := transport r left src
  obtain ⟨sv,dv⟩ := transport r right dest
  let reg := snapshot r (cache (table s) depth fallback xs info)
  let q : ScalarQuantity := ⟨x.value,u',reg⟩
  obtain ⟨y,converted,conserved⟩ := Bridge.public_physical ctx q (.text dst) dst rfl v' pb
    su sv hs hd (du.symm.trans (dims.trans dv)) domain
  have next := (ExpressionCache.sequential _ sound raw dst).trans pb
  refine ⟨u',v',y,left,right,next,?_,converted,conserved⟩
  rw [Factory.direct _ _ _ (by simp) numeric, Factory.fast_spec]
  simp [snapshot,pa,Except.mapError,Except.map]
end

end
end Pintrs.ExpressionAPI
