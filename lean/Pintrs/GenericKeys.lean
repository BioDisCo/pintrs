import Pintrs.GenericConversion
import Pintrs.UnitAPI

namespace Pintrs.GenericKeys
open GenericConversion RustFragment.Fold UnitAPI.Keys
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1500000

class UnitLookup where
  read : Generic → Object

abbrev Key := Object × ℝ
abbrev SameUnit (x y : Object) := UnitAPI.Keys.eq x (.ok y)
local instance : PartialEq Object := ⟨SameUnit⟩
local instance : PartialEq Key := ⟨fun a b => SameUnit a.1 b.1 ∧ a.2 = b.2⟩
abbrev global_GenericQuantity := ()
abbrev call_isinstance (_ : Generic) (_ : Unit) := True
abbrev call_DimensionalityError (_ _ : String) := Error.dimension
abbrev Op := ℝ → ℝ → Result Prop
abbrev global_operator := ()
abbrev field_lt (_ : Unit) : Op := fun x y => .ok (x < y)
abbrev field_le (_ : Unit) : Op := fun x y => .ok (x ≤ y)
abbrev field_gt (_ : Unit) : Op := fun x y => .ok (x > y)
abbrev field_ge (_ : Unit) : Op := fun x y => .ok (x ≥ y)
local instance : Coe Generic ℝ := ⟨Generic.mag⟩
export GenericConversion (field__magnitude field__units_str)
variable [GenericConversion.Names] [UnitLookup]
abbrev field__unit_obj := UnitLookup.read
abbrev method_to_base_units := toBase

def method__comparison_key : Generic → Key :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "GenericQuantity._comparison_key" using GenericKeys
def equalKeys : Generic → Generic → Prop :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "GenericQuantity.__eq__" using GenericKeys
def hashed : (Key → Int) → Generic → Int :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "GenericQuantity.__hash__@hash" using GenericKeys
def method__compare : Generic → Generic → Op → Result Prop :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "GenericQuantity._compare" using GenericKeys
def lt : Generic → Generic → Result Prop :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "GenericQuantity.__lt__" using GenericKeys
def le : Generic → Generic → Result Prop :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "GenericQuantity.__le__" using GenericKeys
def gt : Generic → Generic → Result Prop :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "GenericQuantity.__gt__" using GenericKeys
def ge : Generic → Generic → Result Prop :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "GenericQuantity.__ge__" using GenericKeys

theorem equality (a b : Generic) :
    equalKeys a b ↔ SameUnit (UnitLookup.read (toBase a)) (UnitLookup.read (toBase b)) ∧
      (toBase a).mag = (toBase b).mag := by
  simp only [equalKeys,call_isinstance,ite_true]
  rfl

/-- Tuple hashing combines the actual Rust unit hash and the numeric hash.
No injectivity or absence of collisions is required. -/
theorem equal_hash (a b : Generic) (finish : Identity.Trace → Int)
    (combine : Int → ℝ → Int)
    (ha : UniqueKeys (UnitLookup.read (toBase a)).data)
    (hb : UniqueKeys (UnitLookup.read (toBase b)).data)
    (h : equalKeys a b) :
    let f : Key → Int := fun (u,x) => combine (finish (writes u)) x
    hashed f a = hashed f b := by
  obtain ⟨he,hv⟩ := (equality a b).mp h
  exact congrArg₂ combine (consistent _ _ ha hb he finish) hv

abbrev Compatible (a b : Generic) :=
  SameUnit (UnitLookup.read (toBase a)) (UnitLookup.read (toBase b))

theorem ordering (a b : Generic) (h : Compatible a b) :
    lt a b = .ok ((toBase a).mag < (toBase b).mag) ∧
    le a b = .ok ((toBase a).mag ≤ (toBase b).mag) ∧
    gt a b = .ok ((toBase a).mag > (toBase b).mag) ∧
    ge a b = .ok ((toBase a).mag ≥ (toBase b).mag) := by
  have he : equal (method__comparison_key a).1 (method__comparison_key b).1 := h
  simp only [lt,le,gt,ge,method__compare,call_isinstance,ite_true,unequal,he,not_true,ite_false]
  exact ⟨rfl,rfl,rfl,rfl⟩

theorem incompatible (a b : Generic) (h : ¬Compatible a b) :
    ¬equalKeys a b ∧ ∀ op, method__compare a b op = .error .dimension := by
  refine ⟨fun p => h ((equality a b).mp p).1,fun op => ?_⟩
  have he : ¬equal (method__comparison_key a).1 (method__comparison_key b).1 := h
  simp only [method__compare,call_isinstance,ite_true,unequal,he,not_false_eq_true]

theorem eq_iff_order (a b : Generic) :
    equalKeys a b ↔ le a b = .ok True ∧ ge a b = .ok True := by
  by_cases h : Compatible a b
  · obtain ⟨_,hl,_,hg⟩ := ordering a b h
    rw [equality,hl,hg]
    exact ⟨fun p => by simp [p.2], fun p => ⟨h,le_antisymm
      (by simpa using p.1) (by simpa using p.2)⟩⟩
  · have failure : le a b = .error .dimension := (incompatible a b h).2 _
    simp [failure,(incompatible a b h).1]


def Resolved (q : Generic) (s : Scale) : Prop :=
  ∃ u, q.registry.parse q.label = .ok u ∧ Denotes q.registry.registry u s ∧ s.Valid ∧
    ∀ w : Units, w.Valid → w.get = rootPower q.registry.registry u →
      q.registry.parse (GenericConversion.Names.render w) = .ok w ∧
      Denotes q.registry.registry w (.linear 1) ∧
      dimension q.registry.registry u = dimension q.registry.registry w

omit [UnitLookup] in
theorem physical_reading {q : Generic} {s : Scale} (h : Resolved q s) :
    (toBase q).mag = s.physical q.mag := by
  obtain ⟨u,ha,hu,hs,roots⟩ := h
  obtain ⟨_,_,_,e⟩ := base_conservation q.registry q.mag q.label u ha hu hs roots
  exact congrArg Generic.mag e

theorem physical_order {a b : Generic} {s d : Scale} (ha : Resolved a s)
    (hb : Resolved b d) (h : Compatible a b) :
    (equalKeys a b ↔ s.physical a.mag = d.physical b.mag) ∧
    lt a b = .ok (s.physical a.mag < d.physical b.mag) ∧
    le a b = .ok (s.physical a.mag ≤ d.physical b.mag) ∧
    gt a b = .ok (s.physical a.mag > d.physical b.mag) ∧
    ge a b = .ok (s.physical a.mag ≥ d.physical b.mag) := by
  rw [← physical_reading ha,← physical_reading hb,equality]
  exact ⟨and_iff_right h,ordering a b h⟩

end
end Pintrs.GenericKeys
