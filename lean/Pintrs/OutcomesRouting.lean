import Pintrs.Outcomes

namespace Pintrs.Outcomes.Routing
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def mag := ref% "self.magnitude"
private def label := call% "str" [ref% "self.units"]
private def self := ref% "self"
private def other := ref% "other"
private def arr := ref% "arr"
private def reg := ref% "self._registry"
private def kwargs := kw "**" (ref% "kwargs")
private def array (a u : Test) := call% "_make_array_quantity" [a,u,reg]
private def reciprocal := bin "Pow" self (op "USub" [lit "1"])
private def unitArray (a orig : Test) := either (array a (call% "str" [self])) (applyTo orig [self,other])
private def arrayArg := store "arr" (either (call% "_to_arr" [other]) null)
private def hostMethod := call% "getattr" [call% "_q_host_array" [self],ref% "method"]
private def named := store "_binop.__name__" (ref% "method_name")
private def closureDef (n : String) : Clause :=
  ⟨fun a => a.kind == .define && a.name == n,empty,true⟩
def claimsRouting : List Contract := [
  result "_raq_array_ufunc" (either unsupported (call% "handler.__array_ufunc__"
    [ref% "ufunc",ref% "method",star (ref% "converted"),kwargs])) [
      may (each (ref% "inputs")),may (store "converted" (op "List" [])),
      may (execute% "converted.append" [either (ref% "inp") (call% "_PyArrayQuantity" [
        call% "_np.asarray" [ref% "inp.m"],ref% "inp._units_str",ref% "inp._REGISTRY"])]),
      may (store "handler" (call% "next" [stream (ref% "converted"),null]))],
  result "_raq_to_py" (either (ref% "obj") (call% "_PyArrayQuantity"
    [call% "_np.asarray" [ref% "obj.m"],ref% "obj._units_str",ref% "obj._REGISTRY"])),
  result "_make_raq_binop" (ref% "_binop") [named],
  result "_make_raq_additive" (ref% "_binop") [named],
  result "_make_raq_binop_fast" (ref% "_binop") [named],
  result "_make_raq_method" (ref% "_method") [store "_method.__name__" (ref% "method_name")],
  result "_make_raq_method._method" (applyTo (call% "getattr" [call% "_raq_to_py" [self],ref% "method_name"])
    [star (ref% "coerced"),kwargs]) [store "coerced" (call% "tuple" [stream (ref% "args")])],
  result "_raq_array_function" (call% "_numpy_dispatch" [ref% "func",ref% "types",ref% "args",ref% "kwargs"]),
  result "_rq_array_ufunc" (either unsupported
    (call% "host.__array_ufunc__" [ref% "ufunc",ref% "method",star (ref% "inputs"),kwargs]))
    [may (store "host" (call% "_PyArrayQuantity" [call% "_np.asarray" [ref% "self.magnitude"],
      call% "str" [ref% "self.units"],reg]))],
  result "_q_REGISTRY" reg,
  result "_u_REGISTRY" reg,
  result "_unit_array_mul" (unitArray (ref% "arr") (ref% "_original_unit_mul"))
    [arrayArg,may (execute% "_ensure_multiplicative" [reg,call% "str" [self]])],
  result "_unit_array_rmul" (unitArray (ref% "arr") (ref% "_original_unit_rmul"))
    [arrayArg,may (execute% "_guard_reflected_operand" [reg,call% "str" [self],other])],
  result "_unit_array_truediv" (unitArray (bin "Div" (lit "1.0") (ref% "arr"))
    (ref% "_original_unit_truediv")) [arrayArg],
  result "_unit_array_rtruediv" (alternatives [call% "_RustQuantity" [other,call% "str" [ref% "inv_units"]],
    call% "_make_array_quantity" [ref% "arr",call% "str" [ref% "inv_u"],reg],
    call% "_original_unit_rtruediv" [self,other]])
    [may arrayArg,may (store "inv_u" reciprocal),may (store "inv_units" reciprocal)],
  result "_to_arr" (alternatives [other,call% "_np_cached.asarray" [other],null]),
  result "_is_array_quantity" (alternatives [
    call% "isinstance" [ref% "obj",op "Tuple" [ref% "_PyArrayQuantity"]],
    bin "IsNot" (ref% "_RustArrayQuantity") null,call% "isinstance" [ref% "obj",ref% "_RustArrayQuantity"]]),
  effect "_ensure_multiplicative" [guards (call% "registry._is_non_multiplicative" [ref% "units_str"]),
    raises "OffsetUnitCalculusError"],
  effect "_guard_reflected_operand" [
    guards (call% "isinstance" [other,pair (ref% "list") (ref% "tuple")]),
    may (execute% "_ensure_multiplicative" [ref% "registry",ref% "units_str"])],
  result "_is_nan" (either (bin "NotEq" (ref% "v") (ref% "v")) (lit "False")),
  result "_q_host_array" (call% "_PyArrayQuantity" [call% "_np_cached.asarray" [mag],label,reg]),
  result "_make_q_array_router" (ref% "_op") [closureDef "_op"],
  result "_q_nan_aware_scalar" (ref% "_scalar") [closureDef "_scalar"],
  result "_q_nan_aware_scalar._scalar" (either
    (call% "_RustQuantity" [call% "float" [strVal "nan"],label]) (call% "original" [self,other])),
  result "_q_arr_mul_body" (array (bin "Mult" arr mag) label),
  result "_q_arr_rmul_body" (array (bin "Mult" arr mag) label),
  result "_q_arr_truediv_body" (array (bin "Div" mag arr) label),
  result "_q_arr_rtruediv_body" (array (bin "Div" arr mag) (ref% "inv_units"))
    [store "inv_units" (call% "str" [bin "Div" (call% "self._registry.Unit" [strVal "dimensionless"])
      (ref% "self.units")])],
  result "_q_arr_host" (ref% "_body") [closureDef "_body"],
  result "_q_arr_host._body" (applyTo hostMethod [arr]),
  result "_make_q_array_op" (ref% "_op") [closureDef "_op",store "_op.__name__" (ref% "method")],
  result "_make_q_array_op._op" (either (applyTo hostMethod [either other arr]) (call% "orig" [self,other]))
    [may (store "arr" (call% "_to_arr" [other]))]
]

theorem checkedRouting : Verified claimsRouting pyInit :=
  verify_sound (by decide)

end Pintrs.Outcomes.Routing
