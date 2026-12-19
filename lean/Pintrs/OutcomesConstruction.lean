import Pintrs.Outcomes

namespace Pintrs.Outcomes.Construction
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def args := ref% "args"
private def units := ref% "units"
private def attr (k : String) := call% "getattr" [ref% "self",strVal k,strVal ""]
private def defined (n : String) (p : Test) : Clause :=
  ⟨fun a => a.kind == .define && a.name == n,p,true⟩
private def wrapped := defined "wrapper" (call% "functools.wraps" [ref% "func"])
private def zipped := call% "zip" [ref% "values",args,kw "strict" (lit "False")]
private def power := either (lit "1.0") (call% "float" [ref% "exp"])
def claimsConstruction : List Contract := [
  effect "_dim_error_init" [store "self._raw_msg" (either (ref% "units1") null),
    store "self.units1" (ref% "units1"),
    store "self.units2" (ref% "units2"),
    store "self.dim1" (ref% "dim1"),
    store "self.dim2" (ref% "dim2"),
    store "self.extra_msg" (ref% "extra_msg")],
  result "_dim_error_str" (either (ref% "raw") (together [operator "JoinedStr",
    argument 1 (formatted (attr "units1")),argument 3 (formatted (ref% "d1")),
    argument 5 (formatted (attr "units2")),argument 7 (formatted (ref% "d2")),
    argument 8 (formatted (attr "extra_msg"))]))
    [store "raw" (call% "getattr" [ref% "self",strVal "_raw_msg",null]),
     may (store "dim1" (attr "dim1")),may (store "dim2" (attr "dim2"))],
  result "_QuantityMeta.__instancecheck__" (either boolean
    (call% "isinstance" [ref% "instance",ref% "RustArrayQuantity"])) [guards (either
      (call% "isinstance" [ref% "instance",ref% "_RustQuantity"])
      (call% "type.__instancecheck__" [ref% "ArrayQuantity",ref% "instance"]))],
  result "_QuantityMeta.__subclasscheck__" (either boolean
    (call% "issubclass" [ref% "subclass",ref% "RustArrayQuantity"])) [guards
      (call% "issubclass" [ref% "subclass",either (ref% "_RustQuantity") (ref% "ArrayQuantity")])],
  result "_QuantityMeta.__getattr__" (call% "getattr" [ref% "_RustQuantity",ref% "name"]),
  result "Quantity.__new__" (applyTo (either (field "Quantity" (call% "get_application_registry" []))
    (ref% "_RustQuantity")) [star args,kw "**" (ref% "kwargs")]),
  effect "Quantity.__init_subclass__" [],
  result "Quantity.__class_getitem__" (ref% "cls"),
  result "_make_array_quantity" (either (call% "_RustArrayQuantity" [ref% "arr",units,ref% "registry"])
    (call% "_PyArrayQuantity" [ref% "magnitude",units,ref% "registry"]))
    [may (store "arr" (call% "np.asarray" [ref% "magnitude"]))],
  effect "set_application_registry" [store "_application_registry" (ref% "ureg")],
  result "get_application_registry" (ref% "_application_registry")
    [guards (bin "Is" (ref% "_application_registry") null),
     may (store "_application_registry" (call% "UnitRegistry" []))],
  result "wraps" (ref% "decorator") [defined "decorator" empty],
  result "wraps.decorator" (ref% "wrapper") [wrapped],
  result "wraps.decorator.wrapper" (either (ref% "result")
    (call% "ureg.Quantity" [ref% "result",call% "str" [ref% "ret"]])) [
      store "result" (call% "func" [star (ref% "new_args")]),
      store "new_args" (either (op "List" []) (call% "list" [ref% "values"])),
      may (each zipped),may (store "unit_str" (call% "str" [ref% "unit_spec"])),
      may (execute% "new_args.append" [alternatives [ref% "val",ref% "val.magnitude",call% "val.m_as" [ref% "unit_str"]]]),
      may (execute% "new_args.extend" [atKey (ref% "values") (op "slice" [call% "len" [args],null,null])])],
  result "check" (ref% "decorator") [defined "decorator" empty],
  result "check.decorator" (ref% "wrapper") [wrapped],
  result "check.decorator.wrapper" (call% "func" [star (ref% "values")]) [
    each zipped,raises "DimensionalityError",may (guards (alternatives [
      bin "Is" (ref% "expected_dim") null,op "Not" [call% "isinstance" [ref% "val",ref% "Quantity"]],
      op "Not" [call% "val.check" [ref% "expected_dim"]]]))],
  effect "_register_delta_units" [each (ref% "_DELTA_UNIT_DEFS"),may (execute% "ureg.define" [ref% "defn"])],
  result "_is_array_like" (alternatives [lit "False",
    call% "isinstance" [ref% "value",pair (ref% "np.ndarray") (ref% "list")],
    op "Not" [call% "isinstance" [ref% "value",ref% "str"]]]),
  result "make_quantity" (either (call% "_make_array_quantity" [ref% "value",ref% "units_str",ref% "ureg"])
    (call% "ureg.Quantity" [ref% "value",units])) [may (store "units_str" (either units (strVal "dimensionless")))],
  effect "_Dimensionality.__init__" [store "self._string" (ref% "dim_string"),
    may (store "normalized" (meth (call% "dim_string.replace" [strVal " ",strVal ""]) "replace"
      [strVal "**",strVal "^"])),
    may (each (either (call% "num.split" [strVal "*"]) (call% "_denominator_parts" [ref% "den"]))),
    may (index% "self" (either (ref% "part") (ref% "name")) (either power (op "USub" [power])))],
  result "_Dimensionality.__str__" (ref% "self._string"),
  result "_Dimensionality.__repr__" (ref% "self._string"),
  result "_Dimensionality.__hash__" (call% "hash" [call% "frozenset" [call% "self.items" []]]),
  result "_Dimensionality.__eq__" (either (bin "Eq" (ref% "self._string") (ref% "other"))
    (meth (call% "super" []) "__eq__" [ref% "other"])),
  result "_Dimensionality.__contains__" (either (bin "In" (ref% "item") (ref% "self._string"))
    (meth (call% "super" []) "__contains__" [ref% "item"])),
  result "_Dimensionality.__bool__" (bin "Gt" (call% "len" [ref% "self"]) (lit "0")),
  result "_parse_dimensionality" (call% "_Dimensionality" [ref% "dim_string"]),
  result "_make_dimensionality_property" (call% "property" [ref% "_getter"]) [defined "_getter" empty],
  result "_make_dimensionality_property._getter"
    (call% "_parse_dimensionality" [call% "original.__get__" [ref% "self"]])
]

theorem checkedConstruction : Verified claimsConstruction pyInit :=
  verify_sound (by decide)

end Pintrs.Outcomes.Construction
