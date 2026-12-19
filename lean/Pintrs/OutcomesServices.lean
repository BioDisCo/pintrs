import Pintrs.Outcomes

namespace Pintrs.Outcomes.Services
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def differentUnits := bin "NotEq" (call% "str" [ref% "first.units"]) (call% "str" [ref% "second.units"])
def claimsTesting : List Contract := [
  effect "assert_equal" [
    may (store "second" (call% "second.to" [call% "str" [ref% "first.units"]])),
    guards (either differentUnits (bin "NotEq" (ref% "first.magnitude") (ref% "second.magnitude"))),
    raises "AssertionError"],
  effect "assert_allclose" [
    may (store "second" (call% "second.to" [call% "str" [ref% "first.units"]])),
    store "a" (ref% "first.magnitude"), store "b" (ref% "second.magnitude"),
    guards (either differentUnits (bin "Gt" (call% "abs" [bin "Sub" (ref% "a") (ref% "b")])
      (bin "Add" (ref% "atol") (bin "Mult" (ref% "rtol") (call% "abs" [ref% "b"]))))),
    raises "AssertionError"]
]

theorem checkedTesting : Verified claimsTesting pyTesting :=
  verify_sound (by decide)

def claimsMatplotlibSupport : List Contract := [
  result "PintConverter.convert" (alternatives [ref% "value",ref% "value.magnitude",
    field "magnitude" (call% "value.to" [call% "str" [ref% "unit"]])]),
  result "PintConverter.axisinfo" (either null (call% "munits.AxisInfo" [kw "label" (call% "str" [ref% "unit"])])),
  result "PintConverter.default_units" (alternatives [ref% "x.units",ref% "item.units",null])
    [may (each (ref% "x"))],
  effect "setup_matplotlib" [may (index% "munits.registry" (ref% "_Quantity") (call% "PintConverter" [])),
    ⟨fun a => a.dest == "" && a.targets.contains "munits.registry[]",
      both (component 0 (ref% "munits.registry")) (component 1 (ref% "_Quantity")),false⟩]
]

theorem checkedMatplotlibSupport : Verified claimsMatplotlibSupport pyMatplotlibSupport :=
  verify_sound (by decide)

end Pintrs.Outcomes.Services
