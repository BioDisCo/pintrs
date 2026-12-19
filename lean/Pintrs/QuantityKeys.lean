import Pintrs.Scalar

namespace Pintrs.QuantityKeys
open Bindings ScalarOps RustFragment.Fold
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

export Pintrs.Bindings (field_magnitude field_registry field_units method_lock method_unwrap
  method_get_dimensionality)
export Pintrs.ScalarOps (Scalar method_to_py method_extract_PyQuantity method_extract_f64
  method_is_empty method_map call_DimensionalityError_new_err call_PyTypeError_new_err
  call_PyValueError_new_err macro_format_2)
abbrev call_Arc_ptr_eq (r t : Snapshot) := r = t
abbrev method_is_err {α : Type} (r : Py α) := ∃ e, r = .error e
abbrev method_py (_ : Operand) := @id ℝ
abbrev call_PyFloat_new {α : Type} (py : ℝ → α) (x : ℝ) := py x
abbrev method_as_any := @id ℝ
abbrev method_eq (x : ℝ) (arg : Operand) : Py Prop :=
  .ok (method_extract_f64 arg = .ok x)
abbrev method_hash (h : Int) : Py Int := .ok h

namespace Order
abbrev field_inner {α : Type} := @id (Entries α)
abbrev method_clone {α : Type} := @id α
abbrev record_UnitsContainer_inner {α : Type} := @id (Entries α)
abbrev leKey {α : Type} (x y : String × α) := decide (x.1 ≤ y.1)
abbrev method_sort_keys {α : Type} (xs : Entries α) := xs.mergeSort leKey

def ordered {α : Type} : Entries α → Entries α :=
  rustFoldFromFile% "../../src/units_container.rs" "UnitsContainer::ordered" using Order

theorem perm (xs : Entries α) : (ordered xs).Perm xs := List.mergeSort_perm xs leKey

private theorem keys (xs : Entries α) :
    (ordered xs).Pairwise (fun a b => leKey a b = true) := by
  apply List.pairwise_mergeSort
  · simp only [leKey, decide_eq_true_eq]
    exact fun _ _ _ => String.le_trans
  · simp only [leKey, decide_eq_true_eq, Bool.or_eq_true]
    exact fun _ _ => String.le_total _ _

/-- All deterministic evaluations see the same factor order, including
evaluations where the next multiplication rounds a binary64 product. -/
theorem deterministic (xs ys : Entries α) (hx : UniqueKeys xs) (hy : UniqueKeys ys)
    (h : same xs ys) (run : Entries α → β) : run (ordered xs) = run (ordered ys) := by
  have p := (same_iff_perm hx hy).mp h
  apply congrArg run
  refine List.Perm.eq_of_pairwise ?_ (keys xs) (keys ys)
    ((perm xs).trans (p.trans (perm ys).symm))
  intro a b ha hb hab hba
  exact (List.nodup_map_iff_inj_on (List.Nodup.of_map Prod.fst hy)).mp hy a
    (p.subset ((perm xs).subset ha)) b ((perm ys).subset hb)
    (String.le_antisymm (of_decide_eq_true hab) (of_decide_eq_true hba))
end Order

abbrev method_ordered (u : Units) : Units := ⟨Order.ordered u.entries⟩
abbrev method_len := Rust.method_len
def reference : Registry → ℝ → Units → Result ℝ :=
  rustFoldFromFile% "../../src/registry.rs" "UnitRegistry::reference_value" using Rust
abbrev method_reference_value (r : Snapshot) := reference r.registry

theorem reference_physical {r : Registry} {u : Units} {s : Scale}
    (hu : Denotes r u s) (x : ℝ) : reference r x u = .ok (s.physical x) := by
  simp only [reference, special_iff, (scale_of hu).1, Except.bind]
  cases s <;> simp [Rust.method_apply, Plan.apply, Numeric.method_apply,
    Rust.record_Conversion_ViaRoot_src_dst, Rust.call_Scale_Linear, Scale.physical, Numeric.deref,
    Numeric.method_powf]

def method_comparison_base : ScalarQuantity → Py ℝ :=
  rustFoldFromFile% "../../src/lib.rs" "PyQuantity::comparison_base" using QuantityKeys

theorem ordered_base (q : ScalarQuantity) {s : Scale}
    (hu : Denotes q.registry.registry q.units s) :
    method_comparison_base q = .ok (s.physical q.magnitude) := by
  unfold method_comparison_base
  split
  · simp [method_to_py, method_reference_value, field_magnitude, field_units, field_registry,
      method_lock, method_unwrap, reference_physical hu, Except.mapError]
  let v := method_ordered q.units
  have perm : q.units.entries.Perm v.entries := (Order.perm _).symm
  have hd : Denotes q.registry.registry v s := by
    cases hu with
    | linear hn =>
      have he : factor q.registry.registry q.units = factor q.registry.registry v := (perm.map _).prod_eq
      rw [he]
      exact .linear (by simpa only [Special, perm.mem_iff] using hn)
    | affine k he ho hl =>
      exact .affine k (List.perm_singleton.mp (he ▸ perm.symm)) ho hl
    | log k he b m hl =>
      exact .log k (List.perm_singleton.mp (he ▸ perm.symm)) b m hl
  simp [method_to_py, method_reference_value, field_magnitude, field_units, field_registry,
    method_lock, method_unwrap, reference_physical hd, Except.mapError, v]

def method_comparison_key : ScalarQuantity → Py (ℝ × Units) :=
  rustFoldFromFile% "../../src/lib.rs" "PyQuantity::comparison_key" using QuantityKeys
def method___eq__ : ScalarQuantity → Operand → Py Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__eq__" using QuantityKeys
def method___ne__ : ScalarQuantity → Operand → Py Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__ne__" using QuantityKeys
def hash : ScalarQuantity → (ℝ → Int) → Py Int :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__hash__" using QuantityKeys
abbrev NumCmp := ℝ → Operand → Py Prop
abbrev numericOp (f : ℝ → ℝ → Prop) (x : ℝ) (arg : Operand) : Py Prop :=
  (method_extract_f64 arg).map (f x)
abbrev method_lt := numericOp (· < ·)
abbrev method_le := numericOp (· ≤ ·)
abbrev method_gt := numericOp (· > ·)
abbrev method_ge := numericOp (· ≥ ·)

def method_compare_ordered : ScalarQuantity → Operand → (ℝ → ℝ → Prop) → NumCmp → Py Prop :=
  rustFoldFromFile% "../../src/lib.rs" "PyQuantity::compare_ordered" using QuantityKeys
def method___lt__ : ScalarQuantity → Operand → Py Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__lt__" using QuantityKeys
def method___le__ : ScalarQuantity → Operand → Py Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__le__" using QuantityKeys
def method___gt__ : ScalarQuantity → Operand → Py Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__gt__" using QuantityKeys
def method___ge__ : ScalarQuantity → Operand → Py Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::__ge__" using QuantityKeys
def compareBy : ScalarQuantity → Operand → String → Py Prop :=
  rustPyO3FromFile% "../../src/lib.rs" "PyQuantity::compare" using QuantityKeys

theorem key_of {q : ScalarQuantity} {v : ℝ}
    (h : method_comparison_base q = .ok v) :
    ∃ d, method_comparison_key q = .ok (v,d) ∧ d.Valid ∧
      d.get = dimension q.registry.registry q.units := by
  obtain ⟨d,hd,hv,he⟩ := dimensions q.registry.registry q.units
  refine ⟨d, ?_, hv, he⟩
  simp [method_comparison_key, h, method_lock, method_unwrap,
    field_registry, field_units, method_get_dimensionality, hd, method_to_py,
    Except.mapError, Except.bind]

theorem hash_of {q : ScalarQuantity} {v : ℝ}
    (h : method_comparison_base q = .ok v) (f : ℝ → Int) :
    hash q f = .ok (f v) := by
  simp [hash, h, Except.bind, method_hash,
    call_PyFloat_new]

theorem numeric {q : ScalarQuantity} {s : Scale}
    (hu : Denotes q.registry.registry q.units s)
    (hd : ∀ k, dimension q.registry.registry q.units k = 0)
    (x : ℝ) (f : ℝ → Int) :
    method___eq__ q (.number x) = .ok (s.physical q.magnitude = x) ∧
    (s.physical q.magnitude = x → hash q f = .ok (f x)) := by
  have hb := ordered_base q hu
  obtain ⟨d,hk,hv,he⟩ := key_of hb
  have empty := (Units.empty_iff d hv).mpr (by rw [he]; exact hd)
  constructor
  · simp [method___eq__, method_extract_f64, method_is_err, hk, Except.bind,
      method_is_empty, empty, method_eq, method_as_any, call_PyFloat_new, method_py, eq_comm]
  · intro hx
    rw [← hx]
    exact hash_of hb f

theorem same_scale {r : Registry} {u v : Units} {s d : Scale}
    (hu : u.Valid) (hv : v.Valid) (h : equal u v)
    (hs : Denotes r u s) (hd : Denotes r v d) : s = d := by
  have p := (same_iff_perm hu.1 hv.1).mp h
  have transferred : Denotes r v s := by
    cases hs with
    | linear hn =>
      have he : factor r u = factor r v := (p.map _).prod_eq
      rw [he]
      exact .linear (by simpa only [Special, p.mem_iff] using hn)
    | affine k he ho hl =>
      exact .affine k (List.perm_singleton.mp (he ▸ p.symm)) ho hl
    | log k he b m hl =>
      exact .log k (List.perm_singleton.mp (he ▸ p.symm)) b m hl
  exact Except.ok.inj ((scale_of transferred).1.symm.trans (scale_of hd).1)

theorem equal_hash {q p : ScalarQuantity} {s d : Scale}
    (vq : q.units.Valid) (vp : p.units.Valid)
    (hq : Denotes q.registry.registry q.units s) (hp : Denotes p.registry.registry p.units d)
    (h : method___eq__ q (.quantity p) = .ok True) (f : ℝ → Int) :
    hash q f = hash p f := by
  have qbase := ordered_base q hq
  have pbase := ordered_base p hp
  obtain ⟨_,qkey,_⟩ := key_of qbase
  obtain ⟨_,pkey,_⟩ := key_of pbase
  rw [hash_of qbase, hash_of pbase]
  simp only [method___eq__, field_registry, field_units, field_magnitude, call_Arc_ptr_eq,
    qkey, pkey, Except.bind, ite_prop_iff_or, and_false, or_false] at h
  split at h
  · rename_i fast
    have same := same_scale vq vp fast.2 hq (by rw [fast.1]; exact hp : Denotes _ _ d)
    simp only [Except.ok.injEq, eq_iff_iff, iff_true] at h
    rw [h, same]
  · simp only [Except.ok.injEq, eq_iff_iff, iff_true, equal_structural] at h
    rw [h.2]

def agrees (q : ScalarQuantity) (v : Operand) (a b : ℝ) : Prop :=
  method___eq__ q v = .ok (a = b) ∧ method___lt__ q v = .ok (a < b) ∧
  method___le__ q v = .ok (a ≤ b) ∧ method___gt__ q v = .ok (a > b) ∧
  method___ge__ q v = .ok (a ≥ b)

theorem numeric_order {q : ScalarQuantity} {s : Scale}
    (hu : Denotes q.registry.registry q.units s)
    (hd : ∀ k, dimension q.registry.registry q.units k = 0) (x : ℝ) :
    agrees q (.number x) (s.physical q.magnitude) x := by
  obtain ⟨d,hk,hv,he⟩ := key_of (ordered_base q hu)
  have empty := (Units.empty_iff d hv).mpr (by rw [he]; exact hd)
  refine ⟨(numeric hu hd x (fun _ => 0)).1, ?_⟩
  simp [method___lt__, method___le__, method___gt__, method___ge__, method_compare_ordered,
    method_extract_f64, hk, Except.bind, method_is_empty, empty,
    method_lt, method_le, method_gt, method_ge, numericOp, method_as_any, call_PyFloat_new,
    method_py, Except.map]

theorem compatible_order {q p : ScalarQuantity} {s d : Scale}
    (hq : Denotes q.registry.registry q.units s) (hp : Denotes p.registry.registry p.units d)
    (hd : dimension q.registry.registry q.units = dimension p.registry.registry p.units) :
    if q.registry = p.registry ∧ equal q.units p.units then
      agrees q (.quantity p) q.magnitude p.magnitude
    else agrees q (.quantity p) (s.physical q.magnitude) (d.physical p.magnitude) := by
  obtain ⟨a,qa,va,ea⟩ := key_of (ordered_base q hq)
  obtain ⟨b,pb,vb,eb⟩ := key_of (ordered_base p hp)
  have he : equal a b := (Units.equal_iff va vb).mpr (by rw [ea,eb,hd]; simp)
  split <;> rename_i h <;>
    simp [agrees, method___eq__, method___lt__, method___le__, method___gt__, method___ge__,
      method_compare_ordered, field_registry, field_magnitude, field_units, call_Arc_ptr_eq,
      h, qa, pb, he, Except.bind]

theorem consistent {q : ScalarQuantity} {v : Operand} {a b : ℝ} (h : agrees q v a b) :
    method___eq__ q v = .ok True ↔
      method___le__ q v = .ok True ∧ method___ge__ q v = .ok True := by
  obtain ⟨e,_,l,_,g⟩ := h
  simp only [e, l, g, Except.ok.injEq, eq_iff_iff, iff_true]
  exact le_antisymm_iff

end
end Pintrs.QuantityKeys
