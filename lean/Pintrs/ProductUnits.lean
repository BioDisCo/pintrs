import Pintrs.Public
import PyO3.Extract

namespace Pintrs.ProductUnits
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

inductive Axis where
  | all
  | one (i : Int)
  | many (axes : List Int)

abbrev Shape := List Nat
abbrev Powers := String → ℝ
abbrev global_tuple := ()
abbrev global_math := ()
abbrev method_prod (_ : Unit) := List.prod (α := Nat)
abbrev field_shape := @id Shape
abbrev field_size := List.prod (α := Nat)
abbrev method_Unit := @id (String → Powers)
abbrev power (u : Powers) (n : Nat) : Powers := fun k => n * u k
abbrev call_str := @id Powers
abbrev isNone (a : Axis) := a = .all
abbrev call_isinstance (a : Axis) (_ : Unit) := ∃ xs, a = .many xs
abbrev listMap (a : Axis) (f : Int → Nat) :=
  match a with
  | .many xs => xs.map f
  | _ => []

/-- NumPy validates the axis bounds and disallows repetitions before
the wrapper computes units. Sizes use unbounded natural numbers. -/
def sizeAt (s : Shape) (i : Int) :=
  s[(if i < 0 then s.length + i else i).toNat]?.getD 0

class Selected (α : Type) where
  read : Shape → α → Nat
instance : Selected Int := ⟨sizeAt⟩
instance : Selected Axis := ⟨fun s a => match a with
  | .one i => sizeAt s i
  | _ => 0⟩
abbrev index {α : Type} [Selected α] := @Selected.read α _

def units : (String → Powers) → String → Shape → Axis → Powers :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "_product_unit" using ProductUnits

def sizes (s : Shape) : Axis → Shape
  | .all => s
  | .one i => [sizeAt s i]
  | .many xs => xs.map (sizeAt s)

theorem powers (r : String → Powers) (u : String) (s : Shape) (a : Axis) (k : String) :
    units r u s a k = ((sizes s a).prod : ℝ) * r u k := by
  cases a <;> simp [units,sizes,isNone,call_isinstance,call_str,power,method_Unit,index,
    field_shape,field_size,Selected.read,method_prod,listMap]

/-- Every factor contributes one copy of the input exponent, including
an empty product (zero copies) and an empty axis tuple (one copy). -/
theorem repeated (r : String → Powers) (u : String) (s : Shape) (a : Axis) (k : String) :
    units r u s a k = (List.replicate (sizes s a).prod (r u k)).sum := by
  rw [powers,List.sum_replicate,nsmul_eq_mul]


namespace Masked
/-- Each row contains the broadcast selection flags that contribute to
a single output cell for a given shape and axes. -/
abbrev Mask := Shape → Axis → List (List Bool)
abbrev Scalar := Nat
abbrev global_np := ()
abbrev method_broadcast_to (_ : Unit) (m : Mask) (s : Shape) := m s
def selected (xs : List Bool) := xs.count true
abbrev method_count_nonzero (_ : Unit) (m : Axis → List (List Bool)) (a : Axis) :=
  (m a).map selected
abbrev keywords_axis := @id (Unit → (Axis → List (List Bool)) → Axis → List Nat)
abbrev method_asarray (_ : Unit) := @id (List Nat)
abbrev field_size := @List.length Nat
abbrev field_flat := @id (List Nat)
abbrev index (xs : List Nat) (i : Nat) := xs[i]?.getD 0
abbrev call_int := @id Nat
abbrev method_equal (_ : Unit) (xs : List Nat) (n : Nat) := xs.map (· == n)
abbrev method_all (_ : Unit) (xs : List Bool) := ∀ x ∈ xs, x = true
abbrev call_ValueError (_ : String) := ()
abbrev call_str (u : Powers) : Except Unit Powers := .ok u
abbrev call__product_unit (r : String → Powers) (s : String) (shape : Shape) (a : Axis) :
    Except Unit Powers := .ok (units r s shape a)
export ProductUnits (method_Unit power field_shape)

def masked : (String → Powers) → String → Shape → Axis → Mask → Except Unit Powers :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "_masked_product_unit" using Masked

theorem empty (r : String → Powers) (s : String) (shape : Shape) (a : Axis)
    (m : Mask) (h : m shape a = []) :
    masked r s shape a m = .ok (units r s shape a) := by
  simp [masked,field_shape,field_size,method_asarray,method_broadcast_to,method_count_nonzero,
    keywords_axis,call__product_unit,h]

theorem common (r : String → Powers) (s : String) (shape : Shape) (a : Axis)
    (m : Mask) (xs : List Bool) (xss : List (List Bool)) (h : m shape a = xs :: xss) :
    masked r s shape a m =
      if ∀ row ∈ xss, selected row = selected xs then .ok (power (r s) (selected xs))
      else .error () := by
  simp [masked,field_shape,field_size,method_asarray,method_broadcast_to,method_count_nonzero,
    keywords_axis,h,call_int,index,field_flat,method_all,method_equal,call_str,
    method_Unit,call_ValueError]
  split <;> split <;> grind

theorem uniform (r : String → Powers) (s : String) (shape : Shape) (a : Axis)
    (m : Mask) (u : Powers) (ok : masked r s shape a m = .ok u)
    (row : List Bool) (mem : row ∈ m shape a) (k : String) :
    u k = (List.replicate (selected row) (r s k)).sum := by
  cases h : m shape a with
  | nil => simp [h] at mem
  | cons xs xss =>
    rw [common _ _ _ _ _ _ _ h] at ok
    split at ok
    · rename_i same
      have count : selected row = selected xs := by
        rw [h,List.mem_cons] at mem
        exact mem.elim (fun eq => congrArg selected eq) (same row)
      cases ok
      rw [count,List.sum_replicate,nsmul_eq_mul]
    · contradiction

end Masked
end
end Pintrs.ProductUnits
