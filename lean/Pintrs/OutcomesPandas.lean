import Pintrs.Outcomes

namespace Pintrs.Outcomes.Pandas
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def na := call% "float" [strVal "nan"]
private def asFloat := kw "dtype" (ref% "float")
private def sameType := kw "dtype" (ref% "self._dtype")
private def data := ref% "self._data"
private def units := ref% "self._dtype.units"
def claimsPandasSupport : List Contract := [
  effect "PintDtype.__init__" [store "self._units" (ref% "units"),
    store "self._registry" (either (ref% "registry") (call% "_UnitRegistry" []))],
  result "PintDtype.name" (rendered [strVal "pint[",formatted (ref% "self._units"),strVal "]"]),
  result "PintDtype.construct_array_type" (ref% "PintArray"),
  result "PintDtype.construct_from_string" (call% "PintDtype" [ref% "units"]) [
    store "units" (atKey (ref% "string") (op "slice" [lit "5",op "USub" [lit "1"],null])),
    raises "TypeError"],
  result "PintDtype.__repr__" (both (operator "JoinedStr") (argument 1 (formatted (ref% "self._units")))),
  result "PintDtype.__str__" (ref% "self.name"),
  result "PintDtype.__hash__" (call% "hash" [ref% "self.name"]),
  result "PintDtype.__eq__" (alternatives [bin "Eq" (ref% "self._units") (ref% "other._units"),
    bin "Eq" (ref% "self.name") (ref% "other"),unsupported]),
  effect "PintArray.__init__" [may (store "dtype" (call% "PintDtype" [])),store "self._dtype" (ref% "dtype"),
    store "arr" (call% "np.asarray" [ref% "values",asFloat]),
    store "self._data" (either (call% "arr.copy" []) (ref% "arr"))],
  result "PintArray._from_sequence" (call% "PintArray" [call% "np.array" [ref% "values",asFloat],
    kw "dtype" (ref% "dtype"),kw "copy" (ref% "copy")]) [
      each (ref% "scalars"),store "values" (op "List" []),
      may (store "dtype" (call% "PintDtype" [call% "str" [ref% "s.units"],ref% "s._REGISTRY"])),
      may (execute% "values.append" [alternatives [field "magnitude" (call% "s.to" [ref% "dtype.units"]),
        na,call% "float" [ref% "s"]]])],
  result "PintArray._from_factorized" (call% "PintArray" [ref% "values",kw "dtype" (ref% "original._dtype")]),
  result "PintArray.__len__" (call% "len" [data]),
  result "PintArray.__getitem__" (alternatives [call% "PintArray" [ref% "result",sameType],
    ref% "self.dtype.na_value",call% "self._dtype.registry.Quantity" [call% "float" [ref% "result"],units]])
    [store "result" (atKey data (ref% "item"))],
  effect "PintArray.__setitem__" [index% "self._data" (ref% "key") (alternatives [
    field "magnitude" (call% "value.to" [ref% "self.units"]),
    field "_data" (call% "self._from_sequence" [ref% "value",sameType]),na,ref% "value"])],
  result "PintArray.__repr__" (together [operator "JoinedStr",argument 1 (op "format 114" [data]),
    argument 3 (formatted units)]),
  result "PintArray.isna" (ref% "result") [store "result" (call% "np.isnan" [data])],
  result "PintArray.copy" (call% "PintArray" [call% "self._data.copy" [],sameType]),
  result "PintArray._concat_same_type" (call% "PintArray" [ref% "data",
    kw "dtype" (field "_dtype" (atKey (ref% "to_concat") (lit "0")))])
    [store "data" (call% "np.concatenate" [stream (ref% "to_concat")])],
  result "PintArray._values_for_factorize" (pair data na),
  result "PintArray._reduce" (call% "reg.Quantity" [call% "float" [ref% "result"],ref% "out_units"]) [
    store "func" (call% "funcs.get" [ref% "name"]), raises "TypeError",
    execute% "kwargs.pop" [strVal "min_count",null],store "result" (call% "func" [data,kw "**" (ref% "kwargs")]),
    store "reg" (ref% "self._dtype.registry"),store "out_units" (either units
      (call% "str" [bin "Pow" (call% "reg.Unit" [units]) (lit "2")]))],
  result "PintArray.__array__" (either data (call% "np.asarray" [data,kw "dtype" (ref% "dtype")])),
  effect "register_pintrs_pandas" [execute% "register_extension_dtype" [ref% "PintDtype"]],
  fails "_PintDtypeUnavailable.__init__" [raises "ModuleNotFoundError"],
  fails "_PintArrayUnavailable.__init__" [raises "ModuleNotFoundError"]
]

theorem checkedPandasSupport : Verified claimsPandasSupport pyPandasSupport :=
  verify_sound (by decide)

end Pintrs.Outcomes.Pandas
