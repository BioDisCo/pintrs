import Pintrs.Outcomes

namespace Pintrs.Outcomes.Contexts
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def transform (p : Test) := call% "func" [ref% "ureg",p,kw "**" (ref% "self._defaults")]

private def edge (src dst : Test) (handler : String) : Clause :=
  ⟨fun a => a.rhs == "ctx.add_transformation()" && a.arguments.contains handler,
    call% "ctx.add_transformation" [src,dst,direct handler],true⟩
def claimsContext : List Contract := [
  effect "Context.__init__" [store "self.name" (ref% "name"), store "self._transforms" (op "dict" []),
    store "self._defaults" (call% "dict" [either (ref% "defaults") (op "dict" [])]),
    execute% "self._defaults.update" [ref% "kwargs"],
    may (index% "Context._REGISTRY" (ref% "name") (ref% "self"))],
  result "Context.transforms" (call% "dict" [ref% "self._transforms"]),
  result "Context.defaults" (call% "dict" [ref% "self._defaults"]),
  effect "Context.add_transformation" [
    index% "self._transforms" (pair (ref% "src") (ref% "dst")) (ref% "func")],
  result "Context.transform" (alternatives [null,ref% "result",transform (ref% "mag")]) [
    store "func" (call% "self._transforms.get" [pair (call% "str" [ref% "src_dim"]) (call% "str" [ref% "dst_dim"])]),
    may (store "result" (transform (ref% "quantity"))),
    may (store "mag" (call% "float" [either (call% "quantity.m_as" [ref% "si_unit"]) (ref% "base.magnitude")]))],
  result "Context.from_lines" (call% "Context" [ref% "name"]) [
    store "name" (either (meth (atKey (ref% "lines") (lit "0")) "strip" []) (strVal ""))],
  result "Context.get" (call% "Context._REGISTRY.get" [ref% "name"]),
  result "_build_spectroscopy_context" (ref% "ctx") [
    store "ctx" (call% "Context" [strVal "spectroscopy"]),
    edge (ref% "_DIM_LENGTH") (ref% "_DIM_FREQUENCY") "_len_to_freq",
    edge (ref% "_DIM_FREQUENCY") (ref% "_DIM_LENGTH") "_freq_to_len",
    edge (ref% "_DIM_LENGTH") (ref% "_DIM_ENERGY") "_len_to_energy",
    edge (ref% "_DIM_ENERGY") (ref% "_DIM_LENGTH") "_energy_to_len",
    edge (ref% "_DIM_FREQUENCY") (ref% "_DIM_ENERGY") "_freq_to_energy",
    edge (ref% "_DIM_ENERGY") (ref% "_DIM_FREQUENCY") "_energy_to_freq"],
  result "_build_boltzmann_context" (ref% "ctx") [
    store "ctx" (call% "Context" [strVal "Boltzmann"]),
    edge (ref% "_DIM_ENERGY") (strVal "[temperature]") "_energy_to_temp",
    edge (strVal "[temperature]") (ref% "_DIM_ENERGY") "_temp_to_energy"],
  result "_build_chemistry_context" (ref% "ctx") [
    store "ctx" (call% "Context" [strVal "chemistry"]),
    edge (strVal "[substance]") (strVal "[dimensionless]") "_amount_to_count",
    edge (strVal "[dimensionless]") (strVal "[substance]") "_count_to_amount"],
  effect "ActiveContexts.__init__" [store "self._active" (op "List" [])],
  result "ActiveContexts.active" (call% "list" [ref% "self._active"]),
  effect "ActiveContexts.disable" [each (ref% "names"),
    may (store "found" (call% "Context.get" [ref% "name"])),
    may (execute% "self._active.remove" [ref% "ctx"])],
  effect "ActiveContexts.clear" [execute% "self._active.clear" []],
  effect "ActiveContexts.__call__" [store "prev" (ref% "self._active"),
    execute% "self.enable" [star (ref% "names")],store "self._active" (ref% "prev")]
]

theorem checkedContext : Verified claimsContext pyContext :=
  verify_sound (by decide)

def claimsDefinitions : List Contract := [
  result "_extract_unit_name" (alternatives [null,ref% "name",atKey (call% "name.split" []) (lit "0")])
    [store "line" (call% "line.strip" []),
     may (store "name" (meth (atKey (call% "line.split" [either (strVal ":") (strVal "=")])
       (lit "0")) "strip" []))],
  effect "_parse_definition_blocks" [
    store "lines" (call% "text.splitlines" []),store "_parsed" (lit "True"),
    may (index% "_BUILTIN_GROUPS" (ref% "name") (pair (ref% "unit_names") (ref% "used"))),
    may (index% "_BUILTIN_SYSTEMS" (ref% "name") (pair (ref% "rules") (ref% "used_groups"))),
    may (execute% "unit_names.append" [ref% "uname"]),may (execute% "rules.append" [ref% "stripped"])],
  effect "_load_definitions" [
    guards (either (ref% "_parsed") (call% "_DEFINITIONS_FILE.exists" [])),
    may (store "text" (call% "_DEFINITIONS_FILE.read_text" [])),
    may (execute% "_parse_definition_blocks" [ref% "text"]),may (execute% "_use_embedded_definitions" [])],
  effect "_use_embedded_definitions" [store "_parsed" (lit "True")],
  effect "build_groups_from_definitions" [execute% "_load_definitions" [],
    may (store "grp" (call% "Group" [ref% "name"])),may (execute% "grp.add_units" [ref% "uname"]),
    may (execute% "grp.add_used_groups" [ref% "used"]),may (execute% "root.add_units" [ref% "unit_name"])],
  effect "build_systems_from_definitions" [execute% "_load_definitions" [],
    may (store "sys" (call% "System" [ref% "name"])),
    may (store "dim" (call% "ureg.get_dimensionality" [either (ref% "old_unit") (ref% "unit_name")])),
    may (execute% "sys.add_rule" [ref% "dim",either (ref% "new_unit") (ref% "unit_name")])]
]

theorem checkedDefinitions : Verified claimsDefinitions pyDefinitions :=
  verify_sound (by decide)

end Pintrs.Outcomes.Contexts
