import Pintrs.Outcomes

namespace Pintrs.Outcomes.ArrayFunctions
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def mag := ref% "mag"
private def label := ref% "unit"
private def reg := ref% "reg"
private def out := ref% "out_unit"
private def res := ref% "result"
private def a := ref% "a"
private def x := ref% "x"
private def axis := kw "axis" (ref% "axis")
private def kwargs := kw "**" (ref% "kwargs")
private def args := star (ref% "args")
private def dim := strVal "dimensionless"
private def valueOf (v : Test) := call% "_mag_of" [v]
private def unitsOf (v : Test) := call% "_unit_str_of" [v]
private def registryOf (v : Test) := call% "_registry_of" [v]
private def first (vals : List Test) := store "reg" (call% "_first_registry" vals)
private def make (v u : Test) := call% "_make_result" [v,u,reg]
private def tagged (u : Test) := either res (make res u)
private def align (v u target : Test) := call% "_align_operand" [v,u,target,reg]
private def aligned (v target : Test) := align (valueOf v) (unitsOf v) target
private def standard (v op : Test) := [store "mag" (valueOf v),store "unit" (unitsOf v),
  store "reg" (registryOf v),store "result" op]
private def implementation : Clause := ⟨fun a => a.kind == .define && a.name == "_impl",empty,true⟩
private def b := ref% "b"
private def v := ref% "v"
private def y := ref% "y"
private def obj (p : Test) := call% "_unit_obj_of" [p]
private def productUnit := ref% "out_u"
private def productOf (l h : Test) :=
  may (store "out_u" (call% "str" [alternatives [l,h,bin "Mult" l h]]))
private def endValue := either (ref% "cv") (ref% "ev")
private def delta (p : Test) := call% "_convert_mag" [valueOf p,unitsOf p,either label (strVal ""),reg]
private def sections (p : Test) := standard (ref% "ary") (applyTo p [mag,ref% "indices_or_sections",axis])
private def memory (p : Test) := applyTo p [valueOf a,valueOf b,kw "max_work" (ref% "max_work")]
private def equalNan := kw "equal_nan" (ref% "equal_nan")
private def comparison (p : Test) := applyTo p [ref% "m_a",ref% "m_b",kw "rtol" (ref% "rtol"),
  kw "atol" (ref% "atol"),equalNan]
private def tolerance := [first [a,b],store "u_a" (unitsOf a),store "u_b" (unitsOf b),
  store "ref" (either (ref% "u_a") (ref% "u_b")),
  store "m_a" (either (valueOf a) (align (ref% "m_a") (ref% "u_a") (ref% "ref"))),
  store "m_b" (either (valueOf b) (align (ref% "m_b") (ref% "u_b") (ref% "ref"))),
  store "rtol" (valueOf (ref% "rtol")),store "atol" (call% "_convert_mag"
    [valueOf (ref% "atol"),unitsOf (ref% "atol"),either (ref% "ref") (strVal ""),reg])]
def claimsFunctions : List Contract := [
  result "_cumprod_impl" (either (make res dim) (call% "np.cumprod" [mag,args,kwargs])) [
    store "unit" (unitsOf a),store "mag" (valueOf a),may (store "reg" (registryOf a)),
    raises "DimensionalityError",may (store "factor" (call% "reg._get_conversion_factor" [label,dim])),
    may (store "result" (call% "np.cumprod" [bin "Mult" mag (ref% "factor"),args,kwargs]))],
  result "_binary_product_handler" (ref% "_impl") [implementation],
  result "_binary_product_handler._impl" (tagged productUnit) [
    store "a_mag" (valueOf a),store "b_mag" (valueOf b),store "a_u" (obj a),store "b_u" (obj b),
    first [a,b],store "result" (call% "np_func" [ref% "a_mag",ref% "b_mag",args,kwargs]),
    productOf (ref% "a_u") (ref% "b_u")],
  result "_norm_impl" (tagged label) (standard x (call% "np.linalg.norm"
    [mag,kw "ord" (ref% "ord"),axis,kw "keepdims" (ref% "keepdims")])),
  result "_trapezoid_impl" (tagged productUnit) [
    first [y,x],store "y_mag" (valueOf y),store "y_u" (obj y),may (store "x_mag" (valueOf x)),
    store "x_u" (obj (either x (ref% "dx"))),store "result" (call% "_trap_fn"
      [ref% "y_mag",either (ref% "x_mag") (kw "dx" (valueOf (ref% "dx"))),axis]),
    productOf (ref% "y_u") (ref% "x_u")],
  result "_einsum_impl" (tagged (call% "str" [productUnit])) [
    first [star (ref% "operands")],each (ref% "operands"),may (store "u" (obj (ref% "o"))),
    store "out_u" (alternatives [null,ref% "u",bin "Mult" productUnit (ref% "u")]),
    may (execute% "processed.append" [either (valueOf (ref% "o")) (ref% "o")]),
    store "result" (call% "np.einsum" [star (ref% "processed"),kwargs])],
  result "_unwrap_impl" (tagged label) [store "unit" (unitsOf (ref% "p")),
    store "reg" (registryOf (ref% "p")),store "result" (call% "np.unwrap" [valueOf (ref% "p"),args,kwargs])],
  result "_searchsorted_free_impl" (call% "np.searchsorted" [
    valueOf a,ref% "v_mag",kw "side" (ref% "side"),kw "sorter" (ref% "sorter")])
    [first [a,v],store "a_unit" (unitsOf a),store "v_mag" (aligned v (ref% "a_unit"))],
  result "_diff_impl" (tagged label) (standard a (call% "np.diff" [mag,kwargs]) ++ [
    store "kwargs" (op "dict" [strVal "n",ref% "n",strVal "axis",ref% "axis"]),
    may (index% "kwargs" (either (strVal "prepend") (strVal "append"))
      (delta (either (ref% "prepend") (ref% "append"))))]),
  result "_ediff1d_impl" (tagged label) (standard (ref% "ary")
    (call% "np.ediff1d" [mag,kw "to_end" (ref% "to_end"),kw "to_begin" (ref% "to_begin")]) ++ [
    may (store "to_end" (delta (ref% "to_end"))),may (store "to_begin" (delta (ref% "to_begin")))]),
  result "_gradient_impl" (either (stream (call% "enumerate" [res]))
    (make res (call% "_out_unit" [either (atKey (ref% "var_units") (lit "0")) null]))) [
    store "f_mag" (valueOf (ref% "f")),store "f_unit" (obj (ref% "f")),first [ref% "f",star (ref% "varargs")],
    each (ref% "varargs"),may (execute% "var_mags.append" [valueOf v]),
    may (execute% "var_units.append" [obj v]),
    store "result" (call% "np.gradient" [ref% "f_mag",star (ref% "var_mags"),kwargs])],
  result "_gradient_impl._out_unit" (either dim (call% "str" [alternatives [
    ref% "f_unit",bin "Div" (ref% "f_unit") (ref% "v_u"),bin "Pow" (ref% "v_u") (op "USub" [lit "1"])]])),
  result "_interp_impl" (tagged (ref% "fp_unit")) [
    first [x,ref% "xp",ref% "fp"],store "xp_unit" (unitsOf (ref% "xp")),store "fp_unit" (unitsOf (ref% "fp")),
    store "x_mag" (aligned x (ref% "xp_unit")),store "xp_mag" (valueOf (ref% "xp")),
    store "fp_mag" (valueOf (ref% "fp")),store "period_mag" (either null (aligned (ref% "period") (ref% "xp_unit"))),
    store "result" (call% "np.interp" [ref% "x_mag",ref% "xp_mag",ref% "fp_mag",kw "left" (ref% "left_mag"),
      kw "right" (ref% "right_mag"),kw "period" (ref% "period_mag")])],
  result "_convolve_impl" (tagged productUnit) [
    first [a,v],store "a_mag" (valueOf a),store "v_mag" (valueOf v),
    store "a_u" (obj a),store "v_u" (obj v),productOf (ref% "a_u") (ref% "v_u"),
    store "result" (call% "np.convolve" [ref% "a_mag",ref% "v_mag",kw "mode" (ref% "mode")])],
  result "_pad_impl" (tagged label) (standard (ref% "array") (call% "np.pad"
    [mag,ref% "pad_width",kw "mode" (ref% "mode"),kwargs]) ++ [
    may (index% "kwargs" (either (strVal "constant_values") (strVal "end_values"))
      (either (call% "tuple" [stream endValue]) (call% "_pad_val" [endValue])))]),
  result "_pad_impl._pad_val" (aligned v label),
  result "_compress_impl" (tagged label)
    (standard a (call% "np.compress" [ref% "condition",mag,axis,kw "out" (ref% "out")])),
  result "_unique_impl" (either (tagged label) (op "Tuple" [ref% "head",
    star (atKey res (op "slice" [lit "1",null,null]))]))
    (may (store "head" (make (atKey res (lit "0")) label)) ::
      standard (ref% "ar") (call% "np.unique" [mag,args,kwargs])),
  result "_make_stack_impl" (ref% "_impl") [implementation],
  result "_make_stack_impl._impl" (tagged out) [
    first [star (ref% "tup")],store "out_unit" (call% "_first_unit_of" [ref% "tup"]),
    store "mags" (stream (ref% "tup")),store "result" (call% "np_func" [ref% "mags",args,kwargs])],
  result "_split_impl" (either res (stream res)) (sections (ref% "np.split")),
  result "_array_split_impl" (either res (stream res)) (sections (ref% "np.array_split")),
  result "_nanpercentile_impl" (tagged label) (standard a (call% "np.nanpercentile" [mag,ref% "q",args,kwargs])),
  result "_nanquantile_impl" (tagged label) (standard a (call% "np.nanquantile" [mag,ref% "q",args,kwargs])),
  result "_prod_impl" (either (call% "np.prod" [mag,ref% "axis",args,kwargs]) (make res out)) [
    store "unit" (unitsOf a),store "mag" (call% "np.asarray" [valueOf a]),
    may (store "result" (call% "np.prod" [mag,ref% "axis",args,kwargs])),
    may (store "out_unit" (either (call% "_product_unit" [reg,label,mag,ref% "axis"])
      (call% "_masked_product_unit" [reg,label,mag,ref% "axis",atKey (ref% "kwargs") (strVal "where")]))),
    may (store "reg" (either (registryOf a) (call% "_first_registry" [a])))],
  result "_result_type_impl" (call% "np.result_type" [star (stream (ref% "arrays_and_dtypes"))]),
  result "_may_share_memory_impl" (memory (ref% "np.may_share_memory")),
  result "_shares_memory_impl" (memory (ref% "np.shares_memory")),
  result "_array_equal_impl" (either (lit "False") (call% "bool" [call% "np.array_equal"
    [ref% "m1",ref% "m2",equalNan]])) [first [ref% "a1",ref% "a2"],
      store "u1" (unitsOf (ref% "a1")),store "u2" (unitsOf (ref% "a2")),
      store "m1" (valueOf (ref% "a1")),store "m2" (either (valueOf (ref% "a2"))
        (call% "_convert_mag" [ref% "m2",ref% "u2",ref% "u1",reg]))],
  result "_allclose_impl" (call% "bool" [comparison (ref% "np.allclose")]) tolerance,
  result "_isclose_impl" (comparison (ref% "np.isclose")) tolerance,
  fails "_ArrayQuantityUnavailable.__init__" [raises "ModuleNotFoundError"]
]

theorem checkedFunctions : Verified claimsFunctions pyNumpySupport :=
  verify_sound (by decide)

end Pintrs.Outcomes.ArrayFunctions
