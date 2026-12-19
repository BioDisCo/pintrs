import Pintrs.Outcomes

namespace Pintrs.Outcomes.Generic
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def mag := ref% "self._magnitude"
private def label := ref% "self._units_str"
private def unit := ref% "self._unit_obj"
private def other := ref% "other"
private def otherMag := ref% "other._magnitude"
private def scalar := call% "self._registry._scalar_quantity" [lit "1.0",label]
private def quantity (m u : Test) := call% "GenericQuantity" [m,u,ref% "self._registry"]
private def same (m : Test) := quantity m label
private def operation (k : String) := bin k mag (either otherMag other)
private def product (k : String) := either (quantity (bin k mag otherMag) (ref% "new_units"))
  (same (bin k mag other))
private def combine (k : String) := may (store "new_units" (call% "str" [bin k unit (ref% "other._unit_obj")]))
private def align := may (store "other" (call% "other.to" [label]))
def claimsGeneric : List Contract := [
  effect "GenericQuantity.__init__" [store "self._magnitude" (ref% "magnitude"),
    store "self._units_str" (ref% "units"),store "self._registry" (either (ref% "registry") (call% "UnitRegistry" [])),
    store "self._unit_obj" (call% "self._registry.Unit" [ref% "units"])],
  result "GenericQuantity.magnitude" mag,
  result "GenericQuantity.m" mag,
  result "GenericQuantity.units" unit,
  result "GenericQuantity.u" unit,
  result "GenericQuantity.dimensionality" (call% "str" [ref% "self._unit_obj.dimensionality"]),
  result "GenericQuantity.dimensionless" (call% "bool" [ref% "self._unit_obj.dimensionless"]),
  result "GenericQuantity.to_root_units" (call% "self.to_base_units" []),
  result "GenericQuantity.is_compatible_with" (call% "bool" [call% "scalar.is_compatible_with"
    [either other (ref% "other._units_str")]]) [store "scalar" scalar],
  result "GenericQuantity.__add__" (same (operation "Add")) [align],
  result "GenericQuantity.__radd__" (call% "self.__add__" [other]),
  result "GenericQuantity.__sub__" (same (operation "Sub")) [align],
  result "GenericQuantity.__rsub__" (call% "GenericQuantity" [op "USub" [ref% "result._magnitude"],
    ref% "result._units_str",ref% "result._registry"]) [store "result" (call% "self.__sub__" [other])],
  result "GenericQuantity.__mul__" (product "Mult") [combine "Mult"],
  result "GenericQuantity.__rmul__" (call% "self.__mul__" [other]),
  result "GenericQuantity.__truediv__" (product "Div") [combine "Div"],
  result "GenericQuantity.__rtruediv__" (quantity (bin "Div" other mag) (ref% "inv_units"))
    [store "inv_units" (call% "str" [bin "Div" (call% "self._registry.Unit" [strVal "dimensionless"]) unit])],
  result "GenericQuantity.__pow__" (quantity (bin "Pow" mag (ref% "exp")) (ref% "new_units"))
    [store "new_units" (call% "str" [bin "Pow" unit (call% "float" [ref% "exp"])])],
  result "GenericQuantity.__neg__" (same (op "USub" [mag])),
  result "GenericQuantity.__abs__" (same (call% "abs" [mag])),
  result "GenericQuantity.__float__" (call% "float" [mag]),
  result "GenericQuantity.__int__" (call% "int" [mag]),
  result "GenericQuantity.__bool__" (call% "bool" [mag]),
  result "GenericQuantity.__repr__" (together [operator "JoinedStr",
    argument 1 (formatted mag),argument 3 (formatted label)]),
  result "GenericQuantity.__str__" (rendered [formatted mag,strVal " ",formatted label]),
  result "GenericQuantity.__format__" (either (call% "str" [ref% "self"]) (call% "format" [ref% "q",ref% "spec"]))
    [may (store "q" (call% "self._registry._scalar_quantity" [call% "float" [mag],label]))],
  result "GenericQuantity.__reduce__" (pair (ref% "GenericQuantity") (pair mag label)),
  result "GenericQuantity.check" (call% "bool" [meth scalar "check" [ref% "dimension"]])
]

theorem checkedGeneric : Verified claimsGeneric pyInit :=
  verify_sound (by decide)

end Pintrs.Outcomes.Generic
