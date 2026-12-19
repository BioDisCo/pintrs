import Pintrs.Outcomes

namespace Pintrs.Outcomes.Measurement
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def mag := ref% "self._value.magnitude"
private def value := ref% "self._value"
private def err := ref% "self._error"
private def units := ref% "self._value.units"
private def other := ref% "other"
private def measured (x y : Test) := call% "Measurement" [x,y]
private def derived := measured (ref% "new_val") (call% "self._convert_error" [call% "str" [ref% "new_val.units"]])
def claimsMeasurement : List Contract := [
  result "Measurement.value" value,
  result "Measurement.error" (call% "self._value._registry.Quantity" [err,call% "str" [units]]),
  result "Measurement.magnitude" mag,
  result "Measurement.units" units,
  result "Measurement.rel" (either (call% "float" [strVal "inf"]) (call% "abs" [bin "Div" err mag]))
    [guards (bin "Eq" mag (lit "0"))],
  result "Measurement.__repr__" (together [operator "JoinedStr",argument 1 (formatted (ref% "mag")),
    argument 3 (formatted err),argument 5 (formatted (ref% "units"))])
    [store "mag" mag,store "units" units],
  result "Measurement.__str__" (rendered [formatted mag,strVal " +/- ",formatted err,strVal " ",formatted units]),
  result "Measurement.__radd__" (call% "self.__add__" [other]),
  result "Measurement.__rsub__" (alternatives [unsupported,measured (bin "Sub" other value) err,
    measured (ref% "new_val") (call% "self._convert_error" [ref% "new_val.units"])])
    [may (store "new_val" (bin "Sub" other value))],
  result "Measurement.to_base_units" derived [store "new_val" (call% "self._value.to_base_units" [])],
  result "Measurement.to_root_units" derived [store "new_val" (call% "self._value.to_root_units" [])],
  result "Measurement.__rmul__" (call% "self.__mul__" [other]),
  result "Measurement.__rtruediv__" (either unsupported (measured (ref% "new_val") (ref% "new_err")))
    [may (store "new_val" (bin "Div" other value)),
      may (store "new_err" (bin "Mult" (call% "abs" [ref% "new_val.magnitude"]) (ref% "self.rel")))]
]

theorem checkedMeasurement : Verified claimsMeasurement pyInit :=
  verify_sound (by decide)

end Pintrs.Outcomes.Measurement
