import Pintrs.Exceptions

namespace Pintrs.ModuleAPI
open RustFragment.Fold
set_option linter.style.nameCheck false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

inductive Request where
  | register (className : String)
  | exception (name rustType : String)
  deriving DecidableEq

abbrev Registry := Request → Except String Unit
abbrev method_add_class_PyUnitRegistry (r : Registry) := r (.register "PyUnitRegistry")
abbrev method_add_class_PyQuantity (r : Registry) := r (.register "PyQuantity")
abbrev method_add_class_PyUnit (r : Registry) := r (.register "PyUnit")
abbrev method_add_class_array_quantity_PyArrayQuantity (r : Registry) :=
  r (.register "array_quantity::PyArrayQuantity")
abbrev method_py (_ : Registry) := ()
abbrev method_get_type_PintError_Py (_ : Unit) := "PintError_Py"
abbrev method_get_type_DimensionalityError (_ : Unit) := "DimensionalityError"
abbrev method_get_type_UndefinedUnitError (_ : Unit) := "UndefinedUnitError"
abbrev method_get_type_OffsetUnitCalculusError (_ : Unit) := "OffsetUnitCalculusError"
abbrev method_get_type_DefinitionSyntaxError (_ : Unit) := "DefinitionSyntaxError"
abbrev method_get_type_RedefinitionError (_ : Unit) := "RedefinitionError"
abbrev method_add (r : Registry) (name t : String) := r (.exception name t)

def load : Registry → Except String Unit :=
  rustPyO3FromFile% "../../src/lib.rs" "_core" using ModuleAPI

def required : List Request :=
  [.register "PyUnitRegistry",.register "PyQuantity",.register "PyUnit",
   .register "array_quantity::PyArrayQuantity",.exception "PintError" "PintError_Py",
   .exception "DimensionalityError" "DimensionalityError",
   .exception "UndefinedUnitError" "UndefinedUnitError",
   .exception "OffsetUnitCalculusError" "OffsetUnitCalculusError",
   .exception "DefinitionSyntaxError" "DefinitionSyntaxError",
   .exception "RedefinitionError" "RedefinitionError"]

private def run (r : Registry) : List Request → Except String Unit
  | [] => .ok ()
  | x :: xs => (r x).bind fun _ => run r xs

private theorem sequence (r : Registry) : load r = run r required := by
  simp only [required,run]
  rfl

theorem success (r : Registry) : load r = .ok () ↔ ∀ x ∈ required, r x = .ok () := by
  rw [sequence]
  generalize required = xs
  induction xs with
  | nil => simp [run]
  | cons x xs ih => cases h : r x <;> simp [run,Except.bind,h,ih]

theorem failure (r : Registry) (pre post : List Request) (x : Request) (e : String)
    (order : required = pre ++ x :: post) (ok : ∀ a ∈ pre, r a = .ok ())
    (stop : r x = .error e) : load r = .error e := by
  rw [sequence,order]
  clear order
  induction pre with
  | nil => simp [run,stop,Except.bind]
  | cons a xs ih =>
    simp [run,ok a (by simp),Except.bind,ih (fun k hk => ok _ (by simp [hk]))]

namespace Message
inductive Payload where
  | dimension (src dst : String) (s d : Option String)
  | undefined (name : String)
  | ambiguous (src dst : String)
  | syntaxError (msg : String)
  | redefined (name : String)

@[match_pattern] abbrev variant_PintError_DimensionalityError_src_units_dst_units_src_dim_dst_dim :=
  Payload.dimension
@[match_pattern] abbrev variant_PintError_OffsetUnitCalculusError_src_units_dst_units := Payload.ambiguous
@[match_pattern] abbrev variant_PintError_UndefinedUnitError_unit_name := Payload.undefined
@[match_pattern] abbrev variant_PintError_DefinitionSyntaxError_message := Payload.syntaxError
@[match_pattern] abbrev variant_PintError_RedefinitionError_name := Payload.redefined

abbrev method_as_ref := @id (Option String)
abbrev method_map (s : Option String) (f : String → String) := s.map f
abbrev method_to_string := @id String
abbrev method_unwrap_or_default (x : Option String) := x.getD ""

abbrev Formatter := String → Except Unit Unit
private def parts : List Char → List Char → List String
  | acc, [] => [String.ofList acc.reverse]
  | acc, '{' :: '}' :: xs => String.ofList acc.reverse :: parts [] xs
  | acc, x :: xs => parts (x::acc) xs

private def fill (fmt : String) (args : List String) : String :=
  let chunks := parts [] fmt.toList
  (chunks.head?.getD "") ++ String.join (args.zipWith (· ++ ·) chunks.tail)
def macro_write_3 (f : Formatter) (s a : String) := f (fill s [a])
def macro_write_4 (f : Formatter) (s a b : String) := f (fill s [a,b])
def macro_write_6 (f : Formatter) (s a b c d : String) := f (fill s [a,b,c,d])
def render : Payload → Formatter → Except Unit Unit :=
  rustFoldFromFile% "../../src/errors.rs" "PintError::fmt::Display::fmt" using Message

theorem dimension (f : Formatter) (a b : String) (u v : Option String) :
    render (.dimension a b u v) f =
      f ("Cannot convert from '" ++ String.join [a ++ "' (",u.getD "" ++ ") to '",
        b ++ "' (",v.getD "" ++ ")"]) := by cases u <;> cases v <;> rfl
theorem undefined (f : Formatter) (s : String) :
    render (.undefined s) f = f ("'" ++ s ++ "' is not defined in the unit registry") := by
  change f ("'" ++ String.join [s ++ "' is not defined in the unit registry"]) = _
  simp [String.join, String.append_assoc]
theorem ambiguous (f : Formatter) (a b : String) :
    render (.ambiguous a b) f =
      f ("Ambiguous operation with offset unit (" ++ String.join [a ++ ", ",b ++ ")"]) := rfl
theorem invalid (f : Formatter) (s : String) :
    render (.syntaxError s) f = f ("Definition syntax error: " ++ s) := by
  change f ("Definition syntax error: " ++ String.join [s ++ ""]) = _
  simp [String.join]
theorem redefinition (f : Formatter) (s : String) :
    render (.redefined s) f = f ("Cannot redefine '" ++ s ++ "'") := by
  change f ("Cannot redefine '" ++ String.join [s ++ "'"]) = _
  simp [String.join, String.append_assoc]
end Message
end Pintrs.ModuleAPI
