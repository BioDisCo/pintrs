import Pintrs.ExpressionCache
import Pintrs.Bridge

namespace Pintrs.Grouping
open Bindings
noncomputable section

/-- The selected parser handles every cache hit or miss. No assumptions
about successful resolution, conversion or context lookup are required. -/
theorem reject_parse [Lexing.Decimal] (s : ExpressionCache.State)
    (r : Registry) (x : ℝ) (u : Units) (ctx : Bridge.State) (raw : String)
    (err : (ExpressionCache.parse s raw).1 = .error .definition) :
    let q : ScalarQuantity := ⟨x,u,⟨r,fun key => (ExpressionCache.parse s key).1⟩⟩
    Bindings.toUnits q (.ok raw) = .error .definition ∧
    magnitudeAs q (.ok raw) = .error .definition ∧
    inPlace q (.ok raw) = (.error .definition,q) ∧
    Bridge.via ctx q (.ok raw) = .error (some .definition) := by
  let q : ScalarQuantity := ⟨x,u,⟨r,fun key => (ExpressionCache.parse s key).1⟩⟩
  have failure : Bindings.toUnits q (.ok raw) = .error .definition := by
    simp [q, Bindings.toUnits, method__to, call_extract_units_string, field_registry,
      method_lock, method_unwrap, method_parse_unit_expr, method_to_py,
      err, Except.bind]
  refine ⟨failure, ?_, ?_, Bridge.propagate ctx failure (by decide)⟩
  · change magnitudeAs q _ = _
    change (Bindings.toUnits q (.ok raw)).map Quantity.magnitude = _
    rw [failure]
    rfl
  · change inPlace q _ = _
    rw [atomic, failure]

theorem reject_target [Lexing.Decimal] (s : ExpressionCache.State) (hs : ExpressionCache.Sound s)
    (r : Registry) (x : ℝ) (u : Units) (ctx : Bridge.State) (raw : String)
    (invalid : UnitLexing.Malformed (ExpressionCache.method_trim raw)) :
    let q : ScalarQuantity := ⟨x,u,⟨r,fun key => (ExpressionCache.parse s key).1⟩⟩
    Bindings.toUnits q (.ok raw) = .error .definition ∧
    magnitudeAs q (.ok raw) = .error .definition ∧
    inPlace q (.ok raw) = (.error .definition,q) ∧
    Bridge.via ctx q (.ok raw) = .error (some .definition) :=
  reject_parse s r x u ctx raw (congrArg Prod.fst (ExpressionCache.malformed s hs raw invalid))

end
end Pintrs.Grouping
