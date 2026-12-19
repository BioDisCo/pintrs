import Pintrs.Outcomes

namespace Pintrs.Outcomes.ArrayOperators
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
private def unpack := store "?" (call% "self._get_other_mag_and_units" [other])
private def plain := call% "self._dimensionless_factor" []
private def base := call% "self._bare_base_magnitude" []
private def ratio := call% "self._registry._get_conversion_factor" [units,label]
private def factor := ref% "factor"
private def scaled := bin "Mult" operand factor
private def zeroAt := call% "reg.Quantity" [lit "0.0",label]
private def exponent := ref% "exp_mag"
private def checkUnits := execute% "self._ensure_multiplicative" [units]
private def mulUnits := store "new_units" (call% "self._combine_units" [units,ref% "operator.mul"])
private def combined (x : Test) := call% "self._wrap" [x,ref% "new_units"]
private def special (subtract : String) := may (store "special"
  (call% "self._offset_additive" [operand,units,kw "subtract" (lit subtract)]))
private def additive (k : String) := alternatives [
  same (bin k mag (either operand (call% "self._align_to_self" [operand,units]))),
  array (bin k base operand) dim,ref% "special"]
def claimsOperators : List Contract := [
  result "ArrayQuantity._dimensionless_factor" (call% "self._registry._get_conversion_factor" [label,dim])
    [guards (op "Not" [ref% "self.dimensionless"]),raises "DimensionalityError"],
  result "ArrayQuantity._bare_base_magnitude" (ref% "scaled") [store "scaled" (bin "Mult" mag plain)],
  result "ArrayQuantity._bare_compare_magnitude" (either mag base)
    [guards (call% "bool" [call% "np.all" [bin "Eq" (call% "np.asarray" [operand]) (lit "0")]])],
  result "ArrayQuantity.__add__" (additive "Add") [unpack,special "False"],
  result "ArrayQuantity.__radd__" (call% "self.__add__" [other]),
  result "ArrayQuantity.__sub__" (additive "Sub") [unpack,special "True"],
  result "ArrayQuantity.__rsub__" (call% "ArrayQuantity" [op "USub" [ref% "result._magnitude"],
    ref% "result._units_str",ref% "result._registry"]) [store "result" (call% "self.__sub__" [other])],
  result "ArrayQuantity.__mul__" (combined (bin "Mult" mag operand)) [unpack,checkUnits,mulUnits],
  result "ArrayQuantity.__rmul__" (call% "self.__mul__" [other]),
  result "ArrayQuantity.__truediv__" (combined (bin "Div" mag operand))
    [unpack,checkUnits,store "new_units" (call% "self._combine_units" [units,ref% "operator.truediv"])],
  result "ArrayQuantity.__rtruediv__" (combined (bin "Div" operand mag)) [unpack,checkUnits,
    store "new_units" (call% "self._combine_units" [units,ref% "operator.truediv",kw "reverse" (lit "True"),
      kw "bare" (call% "str" [bin "Div" (call% "self._registry.Unit" [dim]) (ref% "self._unit_obj")])])],
  result "ArrayQuantity.__floordiv__" (array (either
    (call% "np.floor_divide" [base,operand]) (call% "np.floor_divide" [mag,scaled])) dim)
    [unpack,may (store "factor" ratio)],
  result "ArrayQuantity.__rfloordiv__" (array (call% "np.floor_divide" [operand,base]) dim) [unpack],
  result "ArrayQuantity.__mod__" (same (either
    (bin "Div" (ref% "base_remainder") factor) (call% "np.mod" [mag,scaled])))
    [unpack,store "factor" (either plain ratio),
      may (store "base_remainder" (call% "np.mod" [bin "Mult" mag factor,operand]))],
  result "ArrayQuantity.__rmod__" (array (call% "np.mod" [operand,base]) dim) [unpack],
  result "ArrayQuantity.__divmod__" (pair (call% "self.__floordiv__" [other]) (call% "self.__mod__" [other])),
  result "ArrayQuantity.__rdivmod__" (pair (call% "self.__rfloordiv__" [other]) (call% "self.__rmod__" [other])),
  result "ArrayQuantity.__pow__" (either (array (bin "Pow" (ref% "base") exponent) dim)
    (array (bin "Pow" mag exponent) (ref% "new_units"))) [
      store "?" (call% "self._get_other_mag_and_units" [ref% "exp"]),
      may (store "exp_mag" (bin "Mult" exponent
        (call% "self._registry._get_conversion_factor" [ref% "exp_units",dim]))),
      may (execute% "self._ensure_multiplicative" []),raises "DimensionalityError",
      may (store "base" (bin "Mult" mag plain)),
      may (store "new_units" (call% "str" [bin "Pow" (ref% "self._unit_obj") (call% "float" [exponent])]))],
  result "ArrayQuantity.__rpow__" (array (bin "Pow" (call% "np.asarray" [ref% "base_mag"]) (ref% "exp")) dim)
    [store "?" (call% "self._get_other_mag_and_units" [ref% "base"]),store "exp" base],
  result "ArrayQuantity.__matmul__" (combined (bin "MatMult" mag operand)) [unpack,mulUnits],
  result "ArrayQuantity.__rmatmul__" (combined (bin "MatMult" operand mag)) [unpack,
    store "new_units" (call% "self._combine_units" [units,ref% "operator.mul",kw "reverse" (lit "True")])],
  result "ArrayQuantity.__eq__" (alternatives [unsupported,
    bin "Eq" (either (ref% "lhs") (bin "Mult" (ref% "lhs") plain)) (ref% "other_mag"),
    call% "np.zeros" [call% "np.broadcast_shapes" [ref% "lhs.shape",either (ref% "other_mag.shape")
      (call% "np.shape" [ref% "other_mag"])],kw "dtype" (ref% "bool")]]) [
      may (store "lhs" (call% "np.asarray" [mag])),
      may (store "other_mag" (either (call% "np.asarray" [alternatives [
        ref% "other._magnitude",ref% "other.magnitude",ref% "other.m",other]])
        (call% "_convert_mag" [ref% "other_mag",ref% "other_unit",label,reg])))],
  result "ArrayQuantity.__ne__" (either unsupported (call% "np.logical_not" [ref% "result"]))
    [store "result" (call% "self.__eq__" [other])],
  result "ArrayQuantity._align_to_self" operand [guards (bin "NotEq" units label),
    may (store "mag" (bin "Mult" operand ratio))],
  result "ArrayQuantity._offset_additive" (either null (call% "ArrayQuantity"
    [bin "Sub" mag (ref% "conv"),ref% "delta_unit",ref% "reg"])) [
      store "reg" reg,raises "OffsetUnitCalculusError",
      may (store "other" (call% "np.asarray" [operand,kw "dtype" (ref% "float")])),
      may (store "conv" (meth (call% "np.array" [stream (call% "other.ravel" [])]) "reshape" [ref% "other.shape"])),
      may (store "delta_unit" (call% "str" [field "units" (bin "Sub" zeroAt zeroAt)]))],
  result "ArrayQuantity._order" (either (call% "op" [call% "self._bare_compare_magnitude" [operand],operand])
    (call% "op" [mag,ref% "aligned"])) [unpack,raises "TypeError",
      may (store "aligned" (call% "_convert_mag" [operand,units,label,reg]))],
  result "ArrayQuantity.__lt__" (call% "self._order" [other,ref% "operator.lt"]),
  result "ArrayQuantity.__le__" (call% "self._order" [other,ref% "operator.le"]),
  result "ArrayQuantity.__gt__" (call% "self._order" [other,ref% "operator.gt"]),
  result "ArrayQuantity.__ge__" (call% "self._order" [other,ref% "operator.ge"]),
  result "ArrayQuantity.__bool__" (call% "bool" [call% "np.any" [bin "NotEq" mag (lit "0")]]),
  result "ArrayQuantity.__array__" (either (call% "np.asarray" [mag,kw "dtype" (ref% "dtype")])
    (call% "np.asarray" [mag])),
  result "ArrayQuantity.astype" (same (ref% "new_mag"))
    [store "new_mag" (call% "self._magnitude.astype" [ref% "dtype",kw "copy" (ref% "copy")])]
]

theorem checkedOperators : Verified claimsOperators pyNumpySupport :=
  verify_sound (by decide)

end Pintrs.Outcomes.ArrayOperators
