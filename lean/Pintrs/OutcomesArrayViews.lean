import Pintrs.Outcomes

namespace Pintrs.Outcomes.ArrayViews
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def mag := ref% "self._magnitude"
private def label := ref% "self._units_str"
private def reg := ref% "self._registry"
private def other := ref% "other"
private def operand := ref% "mag"
private def units := ref% "units"
private def dim := strVal "dimensionless"
private def array (a u : Test) := call% "ArrayQuantity" [a,u,reg]
private def same (a : Test) := array a label
private def wrapped (a : Test) := call% "self._wrap" [a]
private def unpack := store "?" (call% "self._get_other_mag_and_units" [other])
private def scalar := store "scalar" (call% "self._registry.Quantity" [lit "1.0",label])
private def number (x : Test) := call% "self._registry.Quantity" [call% "float" [x],label]
private def reduced := either (number (ref% "result")) (same (call% "np.asarray" [ref% "result"]))
private def axis := kw "axis" (ref% "axis")
private def bound (x : Test) := either null (call% "_align_operand" [call% "_mag_of" [x],call% "_unit_str_of" [x],label,reg])
private def c0 := ref% "c0"
private def sampleOne := call% "sample" [lit "1.0"]
def claimsViews : List Contract := [
  result "implements" (ref% "decorator") [⟨fun a => a.kind == .define && a.name == "decorator",empty,true⟩],
  result "implements.decorator" (ref% "func")
    [index% "HANDLED_FUNCTIONS" (ref% "numpy_function") (ref% "func")],
  result "_mag_of" (alternatives [ref% "x.magnitude",call% "np.asarray" [ref% "x.m"],ref% "x._magnitude",ref% "x"]),
  result "_unit_str_of" (alternatives [call% "str" [ref% "x.units"],ref% "x._units_str",null]),
  result "_registry_of" (either (ref% "x._registry") null),
  result "_first_registry" (either (ref% "r") null)
    [each (either (ref% "candidates") (ref% "c")),
      may (store "r" (call% "_registry_of" [either (ref% "c") (ref% "item")]))],
  result "_first_unit_of" (call% "next" [stream (stream (ref% "items")),null]),
  result "_unit_obj_of" (alternatives [ref% "x.units",ref% "x._unit_obj",null]),
  result "_align_operand" (alternatives [ref% "out",call% "out.item" [],operand,
    call% "_convert_mag" [operand,ref% "operand_unit",ref% "dst",ref% "registry"],
    call% "_convert_mag" [operand,dim,ref% "ref_unit",ref% "registry"]]) [
      may (store "dst" (either (ref% "ref_unit") (strVal ""))),
      may (store "arr" (call% "np.asarray" [operand,kw "dtype" (ref% "float")])),
      may (store "out" (call% "_convert_real_magnitude" [ref% "arr",ref% "operand_unit",ref% "dst",ref% "registry"])),
      raises "DimensionalityError"],
  result "_make_result" (alternatives [call% "ArrayQuantity" [operand,ref% "unit_str",ref% "registry"],
    call% "registry.Quantity" [either (ref% "val") (call% "float" [ref% "val"]),ref% "unit_str"],operand])
    [may (store "val" (either (call% "mag.item" []) operand))],
  result "_dispatch_array_function" (either unsupported (call% "handler" [star (ref% "args"),kw "**" (ref% "kwargs")]))
    [store "handler" (call% "HANDLED_FUNCTIONS.get" [ref% "func"])],
  effect "ArrayQuantity.__init__" [store "self._magnitude" (call% "np.asarray" [ref% "magnitude"]),
    store "self._units_str" units,store "self._registry" (either (ref% "registry") (call% "_UnitRegistry" [])),
    store "self._unit_obj" (call% "self._registry.Unit" [units])],
  result "ArrayQuantity.dimensionality" (ref% "self._unit_obj.dimensionality"),
  result "ArrayQuantity.dimensionless" (call% "bool" [ref% "self._unit_obj.dimensionless"]),
  result "ArrayQuantity.unitless" (call% "bool" [ref% "self._unit_obj.dimensionless"]),
  result "ArrayQuantity._repr_inline_" (alternatives [ref% "full",ref% "candidate",
    rendered [formatted (ref% "unit_str"),strVal " ..."]]) [
      store "unit_str" (rendered [strVal "[",formatted label,strVal "]"]),
      store "values" (stream (ref% "self._magnitude.flat")),
      store "full" (rendered [formatted (ref% "unit_str"),strVal " ",
        formatted (meth (strVal " ") "join" [ref% "values"])]),
      may (store "candidate" (both (operator "JoinedStr") (argument 0 (formatted (ref% "unit_str")))))],
  result "ArrayQuantity.dtype" (ref% "result") [store "result" (ref% "self._magnitude.dtype")],
  result "ArrayQuantity.T" (same (ref% "self._magnitude.T")),
  result "ArrayQuantity.flat" (ref% "result") [store "result" (ref% "self._magnitude.flat")],
  result "ArrayQuantity.real" (same (call% "np.real" [mag])),
  result "ArrayQuantity.imag" (same (call% "np.imag" [mag])),
  result "ArrayQuantity._coerce_units" (either units (call% "str" [call% "getattr" [units,strVal "units",units]])),
  result "ArrayQuantity._sampled_complex_conversion" (alternatives [ref% "affine",ref% "exponential",ref% "level",
    call% "self._sampled_complex_conversion" [ref% "linear",ref% "root",ref% "target"]]) [
      store "reg" reg,store "src_log" (call% "reg._is_log_unit" [ref% "src"]),
      store "target_log" (call% "reg._is_log_unit" [ref% "target"]),
      may (store "c0" (call% "sample" [lit "0.0"])),
      may (store "affine" (bin "Add" (bin "Mult" (bin "Sub" sampleOne c0) operand) c0)),
      may (store "?" (call% "reg._get_root_units" [ref% "src"])),
      may (store "linear" (call% "self._sampled_complex_conversion" [operand,ref% "src",ref% "root"])),
      may (store "exponential" (bin "Mult" c0 (bin "Pow" (bin "Div" sampleOne c0) operand))),
      may (store "f1" sampleOne),may (store "log_mag" (call% "np.log" [operand])),
      may (store "level" (bin "Add" (ref% "f1") (bin "Mult"
        (bin "Sub" (call% "sample" [call% "float" [ref% "np.e"]]) (ref% "f1")) (ref% "log_mag"))))],
  result "ArrayQuantity._sampled_complex_conversion.sample" (call% "float" [
    field "magnitude" (meth (call% "reg.Quantity" [ref% "x",ref% "src"]) "to" [ref% "target"])]),
  effect "ArrayQuantity._ensure_multiplicative" [store "reg" reg,
    each (op "Tuple" [label,star (ref% "operands")]),
    may (guards (either (bin "IsNot" (ref% "unit") null) (call% "reg._is_non_multiplicative" [ref% "unit"]))),
    raises "OffsetUnitCalculusError"],
  result "ArrayQuantity.to_base_units" (array (call% "self._convert_magnitude" [ref% "unit_str"]) (ref% "unit_str"))
    [store "?" (call% "self._registry._get_root_units" [label])],
  result "ArrayQuantity.to_root_units" (call% "self.to_base_units" []),
  result "ArrayQuantity.to_compact" (call% "self.to" [ref% "target"]) [
    store "scalar_q" (call% "self._registry.Quantity" [call% "float" [call% "np.mean" [call% "np.abs" [mag]]],label]),
    store "compact" (call% "scalar_q.to_compact" []),store "target" (call% "str" [ref% "compact.units"])],
  result "ArrayQuantity.is_compatible_with" (call% "bool" [
    call% "scalar.is_compatible_with" [either other (ref% "other._units_str")]]) [scalar],
  result "ArrayQuantity.check" (call% "bool" [applyTo (either (ref% "scalar.check")
    (ref% "scalar.is_compatible_with")) [ref% "dimension"]]) [scalar],
  result "ArrayQuantity.clip" (same (call% "self._magnitude.clip" [ref% "min_c",ref% "max_c"]))
    [store "min_c" (bound (ref% "min")),store "max_c" (bound (ref% "max"))],
  result "ArrayQuantity.sum" reduced [store "result" (call% "self._magnitude.sum" [axis])],
  result "ArrayQuantity.mean" reduced [store "result" (call% "self._magnitude.mean" [axis])],
  result "ArrayQuantity.reshape" (same (call% "self._magnitude.reshape" [ref% "shape"]))
    [may (store "shape" (call% "tuple" [atKey (ref% "shape") (lit "0")]))],
  result "ArrayQuantity.flatten" (same (call% "self._magnitude.flatten" [kw "order" (ref% "order")])),
  result "ArrayQuantity.ravel" (same (call% "self._magnitude.ravel" [kw "order" (ref% "order")])),
  result "ArrayQuantity.squeeze" (same (call% "self._magnitude.squeeze" [axis])),
  result "ArrayQuantity.transpose" (same (call% "self._magnitude.transpose" [star (ref% "axes")])),
  result "ArrayQuantity.prod" (either (call% "self._magnitude.prod" [axis]) (call% "_prod_impl" [ref% "self",ref% "axis"]))
    [guards (bin "Eq" label dim)],
  result "ArrayQuantity.tolist" (call% "list" [call% "self._magnitude.tolist" []]),
  effect "ArrayQuantity.fill" [execute% "self._magnitude.fill" [call% "self._operand_in_self_units" [ref% "value"]]],
  effect "ArrayQuantity.put" [execute% "self._magnitude.put" [ref% "indices",
    call% "self._operand_in_self_units" [ref% "values"]]],
  result "ArrayQuantity.searchsorted" (call% "self._magnitude.searchsorted" [operand,kw "side" (ref% "side")])
    [store "mag" (call% "self._operand_in_self_units" [ref% "v"])],
  result "ArrayQuantity.dot" (call% "_make_result" [call% "self._magnitude.dot" [operand],ref% "new_units",reg])
    [unpack,store "new_units" (call% "self._combine_units" [units,ref% "operator.mul"])],
  result "ArrayQuantity.copy" (wrapped (call% "self._magnitude.copy" [])),
  result "ArrayQuantity.__len__" (call% "len" [mag]),
  result "ArrayQuantity.__getitem__" (either (wrapped (ref% "result")) (number (ref% "result")))
    [store "result" (atKey mag (ref% "key"))],
  effect "ArrayQuantity.__iter__" [each mag,
    ⟨fun a => a.kind == .suspend,either (wrapped (ref% "val")) (number (ref% "val")),false⟩],
  result "ArrayQuantity.__repr__" (together [operator "JoinedStr",
    argument 1 (formatted mag),argument 3 (formatted label)]),
  result "ArrayQuantity.__str__" (rendered [formatted mag,strVal " ",formatted label]),
  result "ArrayQuantity.__neg__" (wrapped (op "USub" [mag])),
  result "ArrayQuantity.__abs__" (wrapped (call% "np.abs" [mag])),
  result "ArrayQuantity.conjugate" (wrapped (call% "np.conjugate" [mag])),
  result "ArrayQuantity._wrap" (array operand (either label units)),
  result "ArrayQuantity._combine_units" (alternatives [label,ref% "bare",call% "str" [call% "op" [ref% "left",ref% "right"]]]) [
    may (store "other" (call% "self._registry.Unit" [units])),
    may (store "?" (either (pair other (ref% "self._unit_obj")) (pair (ref% "self._unit_obj") other)))],
  result "ArrayQuantity._get_other_mag_and_units" (alternatives [
    pair (ref% "other._magnitude") (ref% "other._units_str"),pair (ref% "other.magnitude") (call% "str" [ref% "other.units"]),
    pair (call% "np.asarray" [ref% "other.m"]) (ref% "other._units_str"),pair (lit "1.0") (call% "str" [other]),
    pair other null])
]

theorem checkedViews : Verified claimsViews pyNumpySupport :=
  verify_sound (by decide)

end Pintrs.Outcomes.ArrayViews
