import Pintrs.Outcomes

namespace Pintrs.Outcomes.ArrayCreation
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
private def output := kw "out" (ref% "out")
private def dtype := kw "dtype" (ref% "dtype")
private def order := kw "order" (ref% "order")
private def subok := kw "subok" (ref% "subok")
private def shape := kw "shape" (ref% "shape")
private def fill := ref% "fill_value"
private def arr := ref% "arr"
private def values := ref% "values"
private def start := ref% "start"
private def stop := ref% "stop"
private def startMag := ref% "start_mag"
private def stopMag := ref% "stop_mag"
private def num := ref% "num"
private def endpoint := ref% "endpoint"
private def options := [kw "num" num,kw "endpoint" endpoint,kw "retstep" (ref% "retstep"),dtype,axis]
private def interval := store "out_unit" (either (ref% "start_u") (ref% "stop_u"))
private def sources := first [start,stop]
private def startValue := store "start_mag" (align (valueOf start) (ref% "start_u") out)
private def stopValue := store "stop_mag" (align (valueOf stop) (ref% "stop_u") out)
private def pureNumber (v : Test) := call% "_convert_mag" [valueOf v,unitsOf v,dim,reg]
private def geometric (lo hi : Test) := call% "np.geomspace" [lo,hi,num,endpoint,ref% "dtype",ref% "axis"]
private def stacked (op : Test) := [first [star (ref% "arrays")],
  store "out_unit" (call% "_first_unit_of" [ref% "arrays"]),store "mags" (stream (ref% "arrays")),store "result" op]
def claimsCreation : List Contract := [
  result "_linspace_impl" (alternatives [
    applyTo (ref% "linspace_fn") ([start,stop] ++ options),
    pair (make (ref% "arr") out) (make (ref% "step") out),make res out]) [
      sources,interval,store "linspace_fn" (ref% "np.linspace"),
      may startValue,may stopValue,may (store "?" res),
      may (store "result" (applyTo (ref% "linspace_fn") ([startMag,stopMag] ++ options)))],
  result "_logspace_impl" (call% "np.logspace" [startMag,stopMag,num,endpoint,ref% "base",ref% "dtype",ref% "axis"]) [
    sources,store "start_mag" (pureNumber start),store "stop_mag" (pureNumber stop)],
  result "_geomspace_impl" (either (geometric start stop) (make res out))
    [sources,interval,may startValue,may stopValue,may (store "result" (geometric startMag stopMag))],
  result "_full_impl" (tagged label)
    (standard fill (call% "np.full" [ref% "shape",mag,dtype,order])),
  result "_full_like_impl" (tagged label) [
    first [a,fill],store "a_u" (unitsOf a),store "fill_u" (unitsOf fill),
    store "unit" (either (ref% "a_u") (ref% "fill_u")),store "mag" (valueOf a),
    store "fill_mag" (either (valueOf fill) (call% "_convert_mag" [ref% "fill_mag",
      call% "_bare_src" [ref% "fill_u",ref% "a_u",reg],ref% "a_u",reg])),
    store "result" (call% "np.full_like" [mag,ref% "fill_mag",dtype,order,subok,shape])],
  result "_zeros_like_impl" (tagged label)
    (standard a (call% "np.zeros_like" [mag,dtype,order,subok,shape])),
  result "_ones_like_impl" (tagged label)
    (standard a (call% "np.ones_like" [mag,dtype,order,subok,shape])),
  result "_empty_like_impl" (tagged label)
    (standard (ref% "prototype") (call% "np.empty_like" [mag,dtype,order,subok,shape])),
  result "_broadcast_to_impl" (tagged label) (standard (ref% "array") (call% "np.broadcast_to" [mag,ref% "shape",subok])),
  result "_append_impl" (tagged out) [first [arr,values],
    store "arr_u" (unitsOf arr),store "val_u" (unitsOf values),store "out_unit" (either (ref% "arr_u") (ref% "val_u")),
    store "arr_mag" (align (valueOf arr) (ref% "arr_u") out),
    store "val_mag" (align (valueOf values) (ref% "val_u") out),
    store "result" (call% "np.append" [ref% "arr_mag",ref% "val_mag",axis])],
  result "_concatenate_impl" (tagged out) (stacked (call% "np.concatenate"
    [ref% "mags",axis,output,dtype,kw "casting" (ref% "casting")])),
  result "_stack_impl" (tagged out) (stacked (call% "np.stack" [ref% "mags",axis,output])),
  result "_where_impl" (either (call% "np.where" [ref% "condition"]) (tagged out)) [
    may (first [x,ref% "y"]),may (store "out_unit" (either (ref% "x_u") (ref% "y_u"))),
    may (store "x_mag" (align (valueOf x) (ref% "x_u") out)),
    may (store "y_mag" (align (valueOf (ref% "y")) (ref% "y_u") out)),
    may (store "result" (call% "np.where" [ref% "condition",ref% "x_mag",ref% "y_mag"]))],
  result "_clip_impl" (tagged label) [first [a,ref% "a_min",ref% "a_max"],store "unit" (unitsOf a),
    store "a_mag" (valueOf a),store "a_min_mag" (either null (aligned (ref% "a_min") label)),
    store "a_max_mag" (either null (aligned (ref% "a_max") label)),
    store "result" (call% "np.clip" [ref% "a_mag",ref% "a_min_mag",ref% "a_max_mag",output,kwargs])],
  result "_around_impl" (tagged label) [first [a],store "unit" (unitsOf a),
    store "result" (call% "np.around" [valueOf a,kw "decimals" (ref% "decimals"),output])],
  result "_fix_impl" (tagged label) [first [x],store "unit" (unitsOf x),
    store "result" (call% "np.trunc" [valueOf x,output])],
  result "_average_impl" (either (tagged label) (pair (make (ref% "avg") label) (ref% "sum_w"))) [
    first [a],store "unit" (unitsOf a),store "w" (either null (valueOf (ref% "weights"))),
    store "result" (call% "np.average" [valueOf a,axis,kw "weights" (ref% "w"),kw "returned" (ref% "returned")]),
    may (store "?" res)],
  result "_insert_impl" (tagged label) [first [arr,values],store "unit" (unitsOf arr),
    store "val_mag" (aligned values label),store "result" (call% "np.insert" [valueOf arr,ref% "obj",ref% "val_mag",axis])],
  result "_nan_to_num_impl" (tagged label) [first [x],store "unit" (unitsOf x),
    store "result" (call% "np.nan_to_num" [valueOf x,kw "copy" (ref% "copy"),
      kw "nan" (either (call% "_repl" [ref% "nan"]) (lit "0.0")),
      kw "posinf" (call% "_repl" [ref% "posinf"]),kw "neginf" (call% "_repl" [ref% "neginf"])])],
  result "_nan_to_num_impl._repl" (either null (call% "float" [call% "np.asarray" [
    align (ref% "v_mag") (unitsOf (ref% "v")) label]]))
    [may (store "v_mag" (call% "np.asarray" [valueOf (ref% "v"),kw "dtype" (ref% "float")]))],
  result "_make_unary_reducer" (ref% "_impl") [implementation],
  result "_make_unary_reducer._impl" (tagged out)
    (may (store "out_unit" (either label (call% "unit_transform" [label,reg]))) ::
      standard a (call% "np_func" [mag,args,kwargs])),
  result "_var_unit_transform" (call% "str" [bin "Mult" (ref% "u") (ref% "u")])
    [store "u" (call% "reg.Unit" [label])],
  result "_make_pass_through" (ref% "_impl") [implementation],
  result "_make_pass_through._impl" (call% "np_func" [valueOf a,args,kwargs])
]

theorem checkedCreation : Verified claimsCreation pyNumpySupport :=
  verify_sound (by decide)

end Pintrs.Outcomes.ArrayCreation
