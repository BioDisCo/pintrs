import Pintrs.Outcomes

namespace Pintrs.Outcomes.Levels
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def mag := ref% "self._magnitude"
private def units := ref% "self._units"
private def reg := ref% "self._registry"
private def canonical := store "units" (call% "self._canonical_units" [ref% "units"])
private def level (value target : Test) := call% "LogarithmicQuantity" [value,target,reg]
private def combine (k : String) := level (bin k mag
  (either (ref% "other._magnitude") (call% "float" [ref% "other"]))) units
private def alignment := may (store "other" (call% "other.to" [units]))
private def ordered := store "?" (call% "self._ordered_pair" [ref% "other"])
def claimsLogarithmic : List Contract := [
  effect "LogarithmicQuantity.__init__" [canonical,raises "ValueError",
    store "self._magnitude" (call% "float" [ref% "magnitude"]),store "self._units" (ref% "units"),
    store "self._registry" (ref% "registry")],
  result "LogarithmicQuantity.to" (either
    (level (either mag (bin "Add" mag (ref% "offset"))) (ref% "units"))
    (call% "LogarithmicQuantity.from_linear" [ref% "linear",ref% "units",reg])) [
    canonical,raises "ValueError",
    may (store "src_ref" (call% "self._REFERENCE_POWER.get" [units])),
    may (store "dst_ref" (call% "self._REFERENCE_POWER.get" [ref% "units"])),
    may (store "src_ref_val" (atKey (ref% "src_ref") (lit "0"))),
    may (store "dst_ref_val" (atKey (ref% "dst_ref") (lit "0"))),
    may (store "dst_log_factor" (atKey (ref% "self._LOG_FACTOR") (ref% "units"))),
    may (store "offset" (bin "Mult" (ref% "dst_log_factor")
      (call% "math.log10" [bin "Div" (ref% "src_ref_val") (ref% "dst_ref_val")]))),
    may (store "linear" (call% "self.to_linear" []))],
  result "LogarithmicQuantity.to_quantity"
    (applyTo (either (ref% "self._registry.Quantity") (ref% "Quantity")) [ref% "linear",ref% "ref_unit"])
    [store "ref" (call% "self._REFERENCE_POWER.get" [units]),raises "ValueError",
     store "?" (ref% "ref"),store "linear" (bin "Mult" (call% "self.to_linear" []) (ref% "ref_value"))],
  result "LogarithmicQuantity.__repr__" (together [operator "JoinedStr",
    argument 1 (formatted mag),argument 3 (formatted units)]),
  result "LogarithmicQuantity.__str__" (rendered [formatted mag,strVal " ",formatted units]),
  result "LogarithmicQuantity.__add__" (combine "Add") [alignment],
  result "LogarithmicQuantity.__radd__" (call% "self.__add__" [ref% "other"]),
  result "LogarithmicQuantity.__sub__" (combine "Sub") [alignment],
  result "LogarithmicQuantity._ordered_pair" (pair (ref% "left") (ref% "right"))
    [store "?" (either (call% "self._comparison_key" []) (call% "other._comparison_key" [])),
     guards (bin "NotEq" (ref% "absolute") (ref% "other_absolute")),raises "TypeError"],
  result "LogarithmicQuantity.__lt__" (bin "Lt" (ref% "left") (ref% "right")) [ordered],
  result "LogarithmicQuantity.__le__" (bin "LtE" (ref% "left") (ref% "right")) [ordered],
  result "LogarithmicQuantity.__gt__" (bin "Gt" (ref% "left") (ref% "right")) [ordered],
  result "LogarithmicQuantity.__ge__" (bin "GtE" (ref% "left") (ref% "right")) [ordered]
]

theorem checkedLogarithmic : Verified claimsLogarithmic pyLogarithmic :=
  verify_sound (by decide)

end Pintrs.Outcomes.Levels
