import Pintrs.Outcomes

namespace Pintrs.Outcomes.Registry
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def self := ref% "self"
private def name := ref% "name"
private def config := call% "_get_config" [self]
private def ready := execute% "_ensure_registry_initialized" [self]
private def active := store "active" (call% "_get_active_contexts" [self])
private def state := pair self (ref% "active")
private def names := star (ref% "names")
private def current := call% "getattr" [ref% "_context_state",strVal "current",null]
private def systems := call% "list" [call% "System._REGISTRY.keys" []]
def claimsRegistry : List Contract := [
  result "_ureg_get_dimensionality_compat" (call% "_parse_dimensionality" [ref% "dim_str"])
    [store "dim_str" (call% "_original_get_dimensionality" [self,ref% "unit"])],
  result "_ureg_wraps" (call% "wraps" [self,ref% "ret",ref% "args",ref% "strict"]),
  result "_ureg_check" (call% "check" [self,star (ref% "args")]),
  result "_ureg_measurement" (call% "Measurement" [ref% "q",ref% "error"])
    [store "q" (call% "self.Quantity" [ref% "value",either (ref% "units") (strVal "dimensionless")])],
  effect "_ureg_setup_matplotlib" [execute% "setup_matplotlib" [ref% "enable"]],
  effect "_ensure_registry_initialized" [guards (op "Not" [ref% "ureg._initialized"]),
    may (execute% "_register_delta_units" [ref% "ureg"]),may (store "ureg._initialized" (lit "True"))],
  effect "_ureg_context" [ready,active,store "prev_state" current,
    ⟨fun a => a.kind == .enter,call% "active" [star (ref% "contexts")],true⟩,
    may (store "_context_state.current" (either state (ref% "prev_state")))],
  effect "_ureg_add_context" [guards (call% "isinstance" [ref% "context",ref% "Context"]),
    may (index% "Context._REGISTRY" (ref% "context.name") (ref% "context"))],
  effect "_ureg_remove_context" [execute% "Context._REGISTRY.pop" [name,null]],
  effect "_ureg_enable_contexts" [active,execute% "active.enable" [names],store "_context_state.current" state],
  effect "_ureg_disable_contexts" [active,execute% "active.disable" [names],guards (either (ref% "active.active") (bin "Eq" current state)),
    may (store "_context_state.current" (either state null))],
  result "_ureg_with_context" (call% "_ureg_context" [self,names]),
  result "_ureg_get_group" (ref% "grp") [ready,execute% "build_groups_from_definitions" [self],
    execute% "_build_builtin_groups" [self],store "grp" (either (call% "Group.get" [name]) (call% "Group" [name]))],
  result "_ureg_get_system" (ref% "sys") [ready,execute% "build_systems_from_definitions" [self],
    store "sys" (either (call% "System.get" [name]) (call% "System" [name]))],
  result "_ureg_parse_units_as_container" (call% "dict" [call% "u._units_dict" []])
    [store "u" (call% "self.parse_units" [ref% "units"])],
  result "_ureg_parse_pattern" (call% "re.findall" [ref% "pattern",ref% "input_string"]),
  result "_ureg_pi_theorem" (alternatives [op "List" [],stream (ref% "names"),ref% "result"]) [
    may (store "names" (call% "list" [call% "quantities.keys" []])),
    may (store "?" (call% "self.get_base_units" [ref% "unit_str"])),
    may (store "base_d" (call% "dict" [call% "base_unit._units_dict" []])),
    may (execute% "dim_maps.append" [ref% "base_d"]),may (execute% "matrix.append" [ref% "row"]),
    may (store "null_vectors" (call% "_null_space" [ref% "matrix",ref% "n_dims",ref% "n_vars"])),
    may (index% "group" name (atKey (ref% "normalized_vec") (ref% "i"))),
    may (execute% "result.append" [ref% "group"])],
  result "_null_space" (ref% "vectors") [store "aug" (stream (ref% "matrix")),
    store "pivot_cols" (op "List" []),may (execute% "pivot_cols.append" [ref% "col"]),
    may (store "scale" (atKey (atKey (ref% "aug") (ref% "row_idx")) (ref% "col"))),
    store "rank" (call% "len" [ref% "pivot_cols"]),store "free_cols" (stream (call% "range" [ref% "n_cols"])),
    store "vectors" (op "List" []),
    may (store "vec" (bin "Mult" (op "List" [lit "0.0"]) (ref% "n_cols"))),
    ⟨fun a => a.dest == "vec[]",either
      (both (component 2 (ref% "free_col")) (component 0 (lit "1.0")))
      (both (component 2 (ref% "pc")) (component 0 (op "USub" [
        atKey (atKey (ref% "aug") (ref% "i")) (ref% "free_col")]))),false⟩,
    may (execute% "vectors.append" [ref% "vec"])],
  result "_get_context_registry" current,
  result "_make_config_property" (call% "property" [ref% "getter",ref% "setter"]),
  result "_make_config_property.getter" (atKey config name),
  effect "_make_config_property.setter" [store "cfg" config,index% "cfg" name (ref% "value")],
  effect "_ureg_set_fmt_locale" [indexAt "_get_config()" config (strVal "fmt_locale") (ref% "locale")],
  result "_is_duck_array" (alternatives [boolean,call% "hasattr" [ref% "value",strVal "__array_function__"],
    call% "hasattr" [ref% "value",strVal "__array_ufunc__"]]) [guards (call% "isinstance"
      [ref% "value",alternatives [ref% "np.ndarray",pair (ref% "list") (ref% "tuple"),ref% "_RustQuantity"]])],
  effect "_SystemLister.__init__" [store "self._ureg" (ref% "ureg")],
  result "_SystemLister.__dir__" systems,
  result "_SystemLister.__getattr__" (call% "_ureg_get_system" [ref% "self._ureg",name]),
  result "_SystemLister.__repr__" (rendered [strVal "<SystemLister(",formatted systems,strVal ")>"]),
  result "_ureg_sys_getter" (call% "_SystemLister" [self]),
  effect "_Formatter.__init__" [store "self.default_format" (strVal ""),store "self.fmt_locale" null],
  result "_ureg_formatter_getter" (ref% "f") [store "cfg" config,store "f" (call% "_Formatter" []),
    store "f.fmt_locale" (atKey (ref% "cfg") (strVal "fmt_locale"))],
  effect "_ureg_define_alias" [store "parts" (meth (meth (call% "definition.replace"
      [strVal "@alias",strVal ""]) "strip" []) "split" [strVal "="]),
    may (store "base_name" (meth (atKey (ref% "parts") (lit "0")) "strip" [])),
    may (execute% "_original_define" [self,
      rendered [formatted (ref% "alias"),strVal " = ",formatted (ref% "base_name")]])],
  result "_unit_systems" (call% "frozenset" [ref% "result"]) [
    store "unit_names" (stream (call% "self._units_dict" [])),store "result" (call% "set" []),
    each (call% "System._REGISTRY.items" []),may (guards (bin "BitAnd"
      (ref% "unit_names") (call% "set" [call% "system.rules.values" []]))),
    may (execute% "result.add" [ref% "sys_name"])]
]

theorem checkedRegistry : Verified claimsRegistry pyInit :=
  verify_sound (by decide)

end Pintrs.Outcomes.Registry
