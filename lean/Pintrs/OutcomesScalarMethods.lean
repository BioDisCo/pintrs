import Pintrs.Outcomes

namespace Pintrs.Outcomes.ScalarMethods
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def mag := ref% "self.magnitude"
private def label := call% "str" [ref% "self.units"]
private def self := ref% "self"
private def m := ref% "m"
private def readMag := store "m" mag
private def wrap (x : Test) := call% "self.__class__" [x,label]
def claimsScalarMethods : List Contract := [
  result "_q_ndim" (either (ref% "m.ndim") (lit "0")) [readMag],
  result "_q_shape" (either (ref% "m.shape") (op "Tuple" [])) [readMag],
  result "_q_dtype" (alternatives [ref% "m.dtype",call% "np.dtype" [call% "type" [m]],call% "type" [m]]) [readMag],
  result "_q_real" (wrap (ref% "real_m")) [readMag,store "real_m" (either (ref% "m.real") m)],
  result "_q_imag" (wrap (ref% "imag_m")) [readMag,store "imag_m" (either (ref% "m.imag") (lit "0"))],
  result "_q_transpose" (either self (wrap (ref% "m.T"))) [readMag],
  result "_q_clip" (call% "self.__class__" [alternatives [ref% "clipped",
    bin "Div" (ref% "clipped") (ref% "factor"),call% "m.clip" [ref% "min",ref% "max"]],ref% "units_str"]) [
      store "units_str" label,store "factor" (either (lit "1.0")
        (call% "self._registry._get_conversion_factor" [ref% "units_str",strVal "dimensionless"])),
      may (store "base" (bin "Mult" mag (ref% "factor"))),
      may (store "clipped" (alternatives [call% "base.clip" [ref% "min",ref% "max"],ref% "base",m,ref% "min",ref% "max"]))],
  result "_q_dot" (either (wrap (call% "self.magnitude.dot" [ref% "other"]))
    (call% "self.__class__" [call% "self.magnitude.dot" [ref% "other.magnitude"],
      call% "str" [bin "Mult" (ref% "self.units") (ref% "other.units")]])) [raises "AttributeError"],
  result "_q_prod" (either self (wrap (call% "m.prod" [kw "axis" (ref% "axis")]))) [readMag],
  effect "_q_fill" [readMag,execute% "m.fill" [ref% "value"],raises "AttributeError"],
  effect "_q_flat" [readMag,may (each (ref% "m.flat")),
    ⟨fun a => a.kind == .suspend,either self (wrap (ref% "val")),false⟩],
  effect "_q_put" [readMag,may (store "values" (ref% "values.magnitude")),
    execute% "m.put" [ref% "indices",ref% "values"],raises "AttributeError"],
  result "_q_searchsorted" (call% "m.searchsorted" [ref% "v",kw "side" (ref% "side")])
    [readMag,may (store "v" (field "magnitude" (call% "v.to" [label]))),raises "AttributeError"],
  result "_q_tolist" (either m (call% "m.tolist" [])) [readMag],
  result "_q_from_list" (call% "_make_array_quantity" [call% "np.array" [either (op "List" []) (ref% "magnitudes")],
    either (ref% "units") (strVal "dimensionless")]) [raises "ImportError",
      may (store "units" (call% "str" [field "units" (atKey (ref% "lst") (lit "0"))])),
      may (store "magnitudes" (stream (ref% "lst")))],
  result "_q_from_sequence" (call% "_q_from_list" [ref% "cls",call% "list" [ref% "seq"],ref% "units"]),
  result "_q_compute" (either self (wrap (call% "m.compute" []))) [readMag],
  result "_q_persist" (either self (wrap (call% "m.persist" []))) [readMag],
  result "_q_visualize" (call% "m.visualize" [kw "**" (ref% "kwargs")]) [readMag,raises "AttributeError"],
  result "_quantity_format_babel" (either (call% "str" [self])
    (rendered [formatted (ref% "mag_str"),strVal " ",formatted (ref% "self.units")]))
    [may (store "mag_str" (call% "format_decimal" [mag,kw "locale" (ref% "locale")]))],
  result "_unit_format_babel" (call% "str" [self])
]

theorem checkedScalarMethods : Verified claimsScalarMethods pyInit :=
  verify_sound (by decide)

end Pintrs.Outcomes.ScalarMethods
