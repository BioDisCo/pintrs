import Pintrs.Outcomes

namespace Pintrs.Outcomes.Ufunc
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def reg := ref% "self._registry"
private def uf := ref% "ufunc"
private def inputs := ref% "input_units"
private def processed := ref% "processed"
private def out := ref% "out_units"
private def res := ref% "result"
private def idx := ref% "idx"
private def u0 := ref% "u0"
private def u1 := ref% "u1"
private def zero := lit "0"
private def one := lit "1"
private def factor := ref% "factor"
private def dim := strVal "dimensionless"
private def radian := strVal "radian"
private def base := call% "str" [ref% "base_unit"]
private def scaled (i : Test) := bin "Mult" (atKey processed i) factor
private def ratio (a b : Test) := call% "self._registry._get_conversion_factor" [a,b]
private def requireAt (i : Test) := call% "self._require_dimensionless_operand" [uf,processed,inputs,i]
def claimsUfunc : List Contract := [
  result "ArrayQuantity._angle_convert" (call% "_make_result" [bin "Mult" (ref% "mag") factor,ref% "target",reg])
    [store "src" (either radian (call% "str" [ref% "unit"])),
     store "factor" (ratio (ref% "src") (ref% "target")),
     may (store "mag" (bin "Mult" (ref% "mag") (ratio (call% "str" [ref% "unit"]) dim)))],
  result "ArrayQuantity._ufunc_output_units" (alternatives [dim,ref% "default_units",call% "str" [
    alternatives [u0,u1,bin "Mult" u0 u1,bin "Div" u0 u1,bin "Pow" u1 (op "USub" [lit "1"]),
      bin "Pow" u0 (either (call% "float" [ref% "exp"]) (atKey (ref% "power_map") uf))]]]) [
        may (store "u0" (either (atKey inputs zero) null)),may (store "u1" (either (atKey inputs one) null)),
        may (store "power_map" (op "dict" [ref% "np.sqrt",lit "0.5",ref% "np.square",lit "2.0",
          ref% "np.cbrt",bin "Div" (lit "1.0") (lit "3.0"),ref% "np.reciprocal",op "USub" [lit "1.0"]]))],
  result "ArrayQuantity._check_additive_compat" (either processed res) [
    may (store "base_dim" (call% "str" [ref% "base_unit.dimensionality"])),
    may (store "result" (call% "list" [processed])),raises "DimensionalityError",
    may (store "factor" (ratio dim base)),
    ⟨fun a => a.dest == "result[]",either
      (both (component 2 idx) (component 0 (call% "_convert_mag" [
        atKey processed idx,call% "str" [ref% "unit"],base,reg])))
      (both (component 2 (ref% "i")) (component 0 (scaled (ref% "i")))),false⟩],
  result "ArrayQuantity._require_dimensionless_operand" (either processed res) [
    store "u" (atKey inputs idx),raises "DimensionalityError",
    may (store "u_str" (call% "str" [ref% "u"])),may (store "factor" (ratio (ref% "u_str") dim)),
    may (store "result" (call% "list" [processed])),may (index% "result" idx (scaled idx))],
  result "ArrayQuantity._check_trig_units" (alternatives [processed,res,requireAt zero]) [
    may (store "processed" (either (call% "list" [processed]) (requireAt (alternatives [zero,one,idx])))),
    may (index% "result" zero (call% "np.deg2rad" [atKey processed zero])),
    may (store "factor" (ratio (call% "str" [ref% "base_u"]) dim)),
    may (index% "processed" zero (scaled zero)),
    ⟨fun a => a.kind == .raiseError,component 0 (applyTo
      (either (ref% "OffsetUnitCalculusError") (ref% "DimensionalityError")) [ref% "msg"]),false⟩],
  result "ArrayQuantity.__array_ufunc__" (alternatives [
    call% "self._angle_convert" [ref% "angle_target",atKey processed zero,atKey inputs zero],
    res,call% "tuple" [ref% "wrapped"],call% "ArrayQuantity" [res,out,reg],
    call% "self._registry.Quantity" [either (call% "float" [ref% "magnitude"]) (ref% "magnitude"),out]]) [
      store "input_units" (op "List" []),
      store "processed" (alternatives [op "List" [],
        call% "self._check_additive_compat" [uf,processed,inputs],
        call% "self._check_trig_units" [uf,ref% "inputs",processed,inputs]]),
      may (execute% "processed.append" [alternatives [ref% "inp._magnitude",ref% "inp.magnitude",
        call% "np.asarray" [either (ref% "inp.m") (ref% "inp")],ref% "inp"]]),
      may (execute% "input_units.append" [alternatives [ref% "inp._unit_obj",ref% "inp.units",
        call% "self._registry.Unit" [ref% "inp._units_str"],null]]),
      store "angle_target" (call% "self._ANGLE_CONVERT_UFUNCS.get" [uf]),
      may (store "result" (applyTo (call% "getattr" [uf,ref% "method"])
        [star processed,kw "**" (ref% "kwargs")])),
      may (store "out_units" (alternatives [dim,radian,
        call% "self._ufunc_output_units" [uf,inputs,processed,ref% "self._units_str"]])),
      may (store "part_units" (either dim out)),
      may (execute% "wrapped.append" [alternatives [ref% "part",
        call% "ArrayQuantity" [ref% "part",ref% "part_units",reg],
        call% "self._registry.Quantity" [call% "float" [ref% "mag"],ref% "part_units"]]])],
  result "ArrayQuantity.__array_function__" (call% "_dispatch_array_function"
    [ref% "func",ref% "types",ref% "args",ref% "kwargs"])
]

theorem checkedUfunc : Verified claimsUfunc pyNumpySupport :=
  verify_sound (by decide)

end Pintrs.Outcomes.Ufunc
