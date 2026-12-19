import Pintrs.Evaluation

namespace Pintrs.Evaluation
open UnitLexing RustFragment.Fold
open scoped Classical
noncomputable section
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

/-- The mathematical meaning of a product. Names are the exponents
visible to the user. Roots and dimensions are the expanded exponents. -/
structure Meaning where
  coefficient : ℝ
  factor : ℝ
  names : String → ℝ
  roots : String → ℝ
  dimensions : String → ℝ

def constant (n : ℝ) : Meaning := ⟨n,n,fun _ => 0,fun _ => 0,fun _ => 0⟩
def named (k : String) (v : Value) : Meaning :=
  ⟨1,v.1,fun q => if q = k then 1 else 0,v.2.1.get,v.2.2.get⟩
def raised (x : Meaning) (p : ℝ) : Meaning :=
  ⟨x.coefficient ^ p,x.factor ^ p,fun k => x.names k * p,fun k => x.roots k * p,fun k => x.dimensions k * p⟩
def combine (d : Bool) (x y : ℝ) : ℝ := if d then x-y else x+y
def product (d : Bool) (x y : Meaning) : Meaning :=
  ⟨scale d x.coefficient y.coefficient,scale d x.factor y.factor,
    fun k => combine d (x.names k) (y.names k),
    fun k => combine d (x.roots k) (y.roots k),fun k => combine d (x.dimensions k) (y.dimensions k)⟩

structure Represents (m : Meaning) (u : Units) (x : Value) : Prop where
  valid : u.Valid
  rootValid : x.2.1.Valid
  dimValid : x.2.2.Valid
  factor : x.1 = m.factor
  names : ∀ k, u.get k = m.names k
  roots : ∀ k, x.2.1.get k = m.roots k
  dimensions : ∀ k, x.2.2.get k = m.dimensions k

theorem neutral : Represents (constant 1) ⟨[]⟩ (1,⟨[]⟩,⟨[]⟩) :=
  ⟨Units.empty_valid,Units.empty_valid,Units.empty_valid,rfl,fun _ => rfl,fun _ => rfl,
    fun _ => rfl⟩

private theorem valid_add (u : Units) (k : String) (p : ℝ) (valid : u.Valid) :
    (u.add k p).Valid := by
  simp only [Units.add,Units.method_clone,Units.method_get,Units.method_copied,
    Units.method_unwrap_or,Units.field_inner,Units.method_to_string,Units.set_inner,
    id_eq,equal_structural]
  split
  · exact ⟨unique_erase _ _ valid.1, fun q => by
      by_cases h : q = k <;> simp [h,valid.2]⟩
  · rename_i nz
    refine ⟨unique_insert _ _ _ valid.1,?_⟩
    intro q
    by_cases h : q = k <;> simp [h,valid.2,nz]

private theorem valid_product {u : Units} (hu : u.Valid) (d : Bool) (v : Units) (p : ℝ) :
    (applyUnits d u (v.pow p)).Valid := by
  cases d
  · exact Units.valid_mul _ _ hu
  · exact Units.valid_div _ _ hu

private theorem exponent {u v : Units} (hv : v.Valid) (d : Bool) (p : ℝ) (q : String) :
    (applyUnits d u (v.pow p)).get q = combine d (u.get q) (v.get q * p) := by
  cases d <;> simp [applyUnits,combine,Units.get_div _ _ (Units.valid_pow v p),
    Units.get_mul _ _ (Units.valid_pow v p),Units.get_pow v hv]

theorem Represents.group {a y : Meaning} {u w : Units} {x v : Value}
    (m : Represents a u x) (h : Represents y w v) (p : ℝ) (d : Bool) :
    Represents (product d a (raised y p)) (applyUnits d u (w.pow p)) (accumulate d x v p) := by
  refine ⟨valid_product m.valid _ _ _,valid_product m.rootValid _ _ _,valid_product m.dimValid _ _ _,
    ?_,?_,?_,?_⟩
  · simp [accumulate,product,raised,m.factor,h.factor]
  · intro q; simp [product,raised,exponent h.valid,m.names,h.names]
  · intro q; simp [accumulate,product,raised,exponent h.rootValid,m.roots,h.roots]
  · intro q; simp [accumulate,product,raised,exponent h.dimValid,m.dimensions,h.dimensions]

theorem Represents.name {a : Meaning} {u : Units} {x : Value}
    (m : Represents a u x) (k : String) (v : Value) (p : ℝ) (d : Bool)
    (hu : v.2.1.Valid) (hv : v.2.2.Valid) :
    Represents (product d a (raised (named k v) p)) (u.add k (if d then -p else p))
      (accumulate d x v p) := by
  refine ⟨valid_add _ _ _ m.valid,valid_product m.rootValid _ _ _,valid_product m.dimValid _ _ _,
    ?_,?_,?_,?_⟩
  · simp [accumulate,product,raised,named,m.factor]
  · intro q
    by_cases h : q = k <;> cases d <;>
      simp [product,raised,named,combine,Units.get_add,h,m.names,sub_eq_add_neg]
  · intro q; simp [accumulate,product,raised,named,exponent hu,m.roots]
  · intro q; simp [accumulate,product,raised,named,exponent hv,m.dimensions]

theorem Represents.number {a : Meaning} {u : Units} {x : Value}
    (m : Represents a u x) (n : ℝ) (d : Bool) :
    Represents (product d a (constant n)) u (scale d x.1 n,x.2) := by
  refine ⟨m.valid,m.rootValid,m.dimValid,?_,?_,?_,?_⟩
  · simp [product,constant,m.factor]
  all_goals intro q; cases d <;> simp [product,constant,combine,m.names,m.roots,m.dimensions]


/-- A prefix can be used only when its nonempty remainder points to a
registered definition. The registry's prefix order breaks ties. -/
def Eligible (t : Resolution.Table) (s p : String) : Prop :=
  ∃ tail k d, Resolution.method_strip_prefix s p = some tail ∧ tail ≠ "" ∧
    t.names tail = some k ∧ t.units k = some d

theorem ineligible (t : Resolution.Table) (s p : String) (f : ℝ)
    (miss : ¬Eligible t s p) : Resolution.method_prefix_candidate t s p f = none := by
  cases hs : Resolution.method_strip_prefix s p with
  | none => simp [Resolution.method_prefix_candidate,hs]
  | some tail =>
    by_cases empty : tail = ""
    · simp [Resolution.method_prefix_candidate,hs,Resolution.method_is_empty,empty]
    cases hk : t.names tail with
    | none =>
      simp [Resolution.method_prefix_candidate,hs,Resolution.method_is_empty,empty,
        Resolution.method_get,Resolution.field_name_map,hk]
    | some k =>
      cases hd : t.units k with
      | none =>
        simp [Resolution.method_prefix_candidate,hs,Resolution.method_is_empty,empty,
          Resolution.method_get,Resolution.field_name_map,hk,Resolution.method_contains_key,
          Resolution.field_units,hd]
      | some d => exact (miss ⟨tail,k,d,hs,empty,hk,hd⟩).elim

inductive Spelling (t : Resolution.Table) (s : String) : String → Value → Prop where
  | direct {k d} : t.names s = some k → t.units k = some d →
      Spelling t s k (d.factor,d.root,d.dim)
  | prefixed {before after p f tail k d} : t.names s = none →
      t.prefixes = before ++ (p,f) :: after →
      (∀ a ∈ before, ¬Eligible t s a.1) →
      Resolution.method_strip_prefix s p = some tail → tail ≠ "" →
      t.names tail = some k → t.units k = some d →
      Spelling t s s (f*d.factor,d.root,d.dim)

theorem Spelling.resolve {t s k v} (h : Spelling t s k v) :
    Resolution.canonical t s = .ok k ∧ Resolution.resolve t s = .ok v := by
  cases h with
  | direct n u =>
    have r := Resolution.direct _ _ _ _ n u
    exact ⟨r.2.1,r.2.2.1⟩
  | @prefixed before after p f tail k d noDirect order first strip ne n u =>
    have candidate := Resolution.candidate t s p tail k f strip ne n (by rw [u]; simp)
    have hit := Resolution.first_hit t s before after (p,f) order k
      (fun a ha => ineligible _ _ _ _ (first a ha)) candidate
    exact (Resolution.prefixed _ _ _ _ _ noDirect hit u).2

abbrev Language := Tokens → Meaning → Prop

inductive Term (table : Resolution.Table) (sub : Language) (ts : Tokens) (i : Nat) :
    Nat → Meaning → Prop where
  | num {n p last} : ts[i]? = some (.num n) → Suffix ts i p last →
      (0 < n ∨ p = 1) → Term table sub ts i (last+1) (constant (n ^ p))
  | name {s k v p last} : ts[i]? = some (.name s) → ¬Dimension s →
      Spelling table s k v →
      v.2.1.Valid → v.2.2.Valid → 0 < v.1 → Suffix ts i p last →
      Term table sub ts i (last+1) (raised (named k v) p)
  | group {len m p last} : ts[i]? = some .left → Close 1 (ts.drop (i+1)) len →
      sub (slice_between ts (i+1) (i+1+len)) m → Suffix ts (i+1+len) p last →
      (0 < m.factor ∨ p = 1) →
      Term table sub ts i (last+1) (raised m p)

inductive Series (table : Resolution.Table) (sub : Language) (ts : Tokens) :
    Nat → Meaning → Prop where
  | first {j y} : Term table sub ts 0 j y → Series table sub ts j y
  | more {i j x y d} : Series table sub ts i x → ts[i]? = some (.op (op d)) →
      Term table sub ts (i+1) j y → (d = true → y.factor ≠ 0) →
      Series table sub ts j (product d x y)

/-- At most n nested groups on each path. The syntax is independent of
the loop states. Each expression denotes a numeric coefficient, a physical scale and three exponent maps. -/
def Denotes (table : Resolution.Table) : Nat → Language
  | 0 => fun ts m => Series table (fun _ _ => False) ts ts.length m
  | n+1 => fun ts m => Series table (Denotes table n) ts ts.length m

def Interprets (c : Context) (sub : Language) :=
  ∀ ts m, sub ts m → ∃ u v, c.units ts = .ok (m.coefficient,u) ∧ c.relation ts = .ok v ∧ Represents m u v

section
variable {c : Context} {ts : Tokens} {a : Next U} {b : Next R} {sub : Language}

private theorem atom (rules : Rules c ts a b) (ih : Interprets c sub)
    {i j : Nat} {d : Bool} {x y : Meaning} {u : Units} {v : Value}
    (term : Term c.table sub ts i j y)
    (path : Runs a b (x.coefficient,u) v (op d) (op d) i) (m : Represents x u v) :
    ∃ w z o o', Runs a b ((product d x y).coefficient,w) z o o' j ∧ Represents (product d x y) w z := by
  obtain ⟨left,right⟩ := path
  cases term with
  | @name s k z p last h ordinary spelling hu hv _ suffix =>
    obtain ⟨key,resolved⟩ := spelling.resolve
    have coeff : (product d x (raised (named k z) p)).coefficient = x.coefficient := by
      cases d <;> simp [product,raised,named,scale]
    rw [coeff]
    exact ⟨_,_,_,_,⟨left.trans (.next (rules.nameU _ _ _ _ _ _ _ h key suffix)),
      right.trans (.next (rules.nameR _ _ _ _ _ _ _ h ordinary resolved suffix))⟩,
      m.name k z p d hu hv⟩
  | @group len body p last h close inner suffix _ =>
    obtain ⟨w,z,units,rel,obs⟩ := ih _ _ inner
    exact ⟨_,_,_,_,⟨left.trans (.next (rules.groupU _ _ _ _ _ _ _ h close units suffix)),
      right.trans (.next (rules.groupR _ _ _ _ _ _ _ h close rel suffix))⟩,m.group obs p d⟩
  | @num n p last h suffix _ =>
    exact ⟨_,_,_,_,⟨left.trans (.next (rules.numU _ _ _ _ _ _ h suffix)),
      right.trans (.next (rules.numR _ _ _ _ _ _ h suffix))⟩,m.number (n ^ p) d⟩

private theorem sequence (rules : Rules c ts a b) (ih : Interprets c sub)
    {i m} (expr : Series c.table sub ts i m) :
    ∃ u x o o', Runs a b (m.coefficient,u) x o o' i ∧ Represents m u x := by
  induction expr with
  | @first j y t =>
    have identity : product false (constant 1) y = y := by
      cases y; simp [product,constant,scale,combine]
    have h := atom rules ih (d:=false) t ⟨Goes.refl,Goes.refl⟩ neutral
    rw [identity] at h
    exact h
  | @more i j x y d _ operator t _ prev =>
    obtain ⟨u,v,o,o',⟨left,right⟩,obs⟩ := prev
    exact atom rules ih (d:=d) t
      ⟨left.trans (.next (rules.opU _ _ _ _ operator)),
       right.trans (.next (rules.opR _ _ _ _ operator))⟩ obs
end

/-- Only nested calls consume depth. Both evaluators are unfolded from their
Rust bodies at every layer. The bottom marker is outside Rust's error type. -/
def layer (table : Resolution.Table) : Nat → Context
  | 0 => ⟨table,fun _ => .error none,fun _ => .error none⟩
  | d+1 => ⟨table,unitEval (layer table d),relationEval (layer table d)⟩

theorem layer_table (t : Resolution.Table) (n : Nat) : (layer t n).table = t := by
  cases n <;> rfl

theorem evaluate (table : Resolution.Table) (n : Nat) (ts : Tokens) (m : Meaning)
    (expr : Denotes table n ts m) :
    ∃ u v, unitEval (layer table n) ts = .ok (m.coefficient,u) ∧ relationEval (layer table n) ts = .ok v ∧
      Represents m u v := by
  induction n generalizing ts m with
  | zero =>
    apply realize
    intro a b rules
    exact sequence rules (sub:=fun _ _ => False) (by intro _ _ impossible; contradiction) expr
  | succ n ih =>
    apply realize
    intro a b rules
    have bodies : Interprets (layer table (n+1)) (Denotes table n) := ih
    apply sequence rules bodies
    rw [layer_table]
    exact expr

section
variable {t : Resolution.Table} {ts : Tokens} {m : Meaning} {a b : Language} {i j : Nat}

theorem Term.extend (sub : ∀ xs v, a xs v → b xs v) (term : Term t a ts i j m) :
    Term t b ts i j m := by
  cases term with
  | num tok pow pos => exact .num tok pow pos
  | name tok unit name roots dims pos pow => exact .name tok unit name roots dims pos pow
  | group tok close inner pow pos => exact .group tok close (sub _ _ inner) pow pos

theorem Series.extend (sub : ∀ xs v, a xs v → b xs v) (xs : Series t a ts j m) :
    Series t b ts j m := by
  induction xs with
  | first term => exact .first (term.extend sub)
  | more _ op term nz ih => exact .more ih op (term.extend sub) nz

theorem deeper {n} (h : Denotes t n ts m) : Denotes t (n+1) ts m := by
  induction n generalizing ts m with
  | zero => exact Series.extend (a:=fun _ _ => False) (fun _ _ z => z.elim) h
  | succ n ih =>
    exact Series.extend (a:=Denotes t n) (b:=Denotes t (n+1)) (fun _ _ => ih) h

theorem sufficient {n k} (h : Denotes t n ts m) (le : n ≤ k) : Denotes t k ts m := by
  induction le with
  | refl => exact h
  | step _ ih => exact deeper ih

/-- Neither the choice of derivation nor extra recursion depth can change
the coefficient, physical scale or any of the three exponent maps. -/
theorem unique {n k other} (h : Denotes t n ts m) (g : Denotes t k ts other) : m = other := by
  obtain ⟨u,v,hu,hv,rep⟩ := evaluate _ _ _ _ (sufficient h (Nat.le_max_left n k))
  obtain ⟨w,z,hw,hz,rep'⟩ := evaluate _ _ _ _ (sufficient g (Nat.le_max_right n k))
  rw [hu] at hw
  rw [hv] at hz
  obtain ⟨coeff,rfl⟩ := Prod.mk.inj (Except.ok.inj hw)
  cases Except.ok.inj hz
  have factors := rep.factor.symm.trans rep'.factor
  have names := funext fun q => (rep.names q).symm.trans (rep'.names q)
  have roots := funext fun q => (rep.roots q).symm.trans (rep'.roots q)
  have dims := funext fun q => (rep.dimensions q).symm.trans (rep'.dimensions q)
  cases m
  cases other
  simp_all only
end

end
end Pintrs.Evaluation
