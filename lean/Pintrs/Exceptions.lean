import Pintrs.Conversion

/-! Rust error payloads are observed through their Python exception class.
Creation and formatting of the message are assumed to succeed. -/
namespace Pintrs.Exceptions

abbrev deref := @id Error
abbrev method_to_string (_ : Error) := ()
@[match_pattern] abbrev tag_PintError_DimensionalityError := Error.dimension
@[match_pattern] abbrev tag_PintError_OffsetUnitCalculusError := Error.ambiguous
@[match_pattern] abbrev tag_PintError_UndefinedUnitError := Error.undefined
@[match_pattern] abbrev tag_PintError_DefinitionSyntaxError := Error.definition
@[match_pattern] abbrev tag_PintError_RedefinitionError := Error.redefinition

abbrev call_DimensionalityError_new_err (_ : Unit) := Error.dimension
abbrev call_OffsetUnitCalculusError_new_err (_ : Unit) := Error.ambiguous
abbrev call_UndefinedUnitError_new_err (_ : Unit) := Error.undefined
abbrev call_DefinitionSyntaxError_new_err (_ : Unit) := Error.definition
abbrev call_RedefinitionError_new_err (_ : Unit) := Error.redefinition

def item_to_py_err : Error → Error :=
  rustFoldFromFile% "../../src/lib.rs" "to_py_err" using Exceptions

abbrev method_map_err {α : Type} (r : Result α) (f : Error → Error) := r.mapError f

def toPython {α : Type} : Result α → Result α :=
  rustFoldFromFile% "../../src/lib.rs" "PintResult::PintResultExt<T>::to_py" using Exceptions

@[simp] theorem class_preserved (e : Error) : item_to_py_err e = e := by cases e <;> rfl

@[simp] theorem outcome_preserved (v : Result α) : toPython v = v := by
  cases v with
  | ok => rfl
  | error e => exact congrArg Except.error (class_preserved e)

end Pintrs.Exceptions
