import Pintrs.Outcomes

namespace Pintrs.Outcomes.Groups
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def description (members : Test) :=
  together [operator "JoinedStr",argument 1 (formatted (ref% "self.name")),
    argument 3 (formatted (call% "len" [members]))]

private def heading := either (meth (atKey (ref% "lines") (lit "0")) "strip" []) (strVal "")

private def standards (name : String) (units : List String) : Clause :=
  let dims := ["[length]","[mass]","[time]","[temperature]","[current]","[substance]","[luminosity]"]
  ⟨fun a => a.rhs == name ++ ".add_rule()",
    alternatives ((dims.zip units).map fun (d,u) =>
      meth (direct name) "add_rule" [strVal d,strVal u]),false⟩
def claimsGroup : List Contract := [
  effect "Group.__init__" [store "self.name" (ref% "name"),store "self._units" (call% "set" []),
    store "self._used_groups" (call% "set" []),may (index% "Group._REGISTRY" (ref% "name") (ref% "self"))],
  effect "Group.add_units" [execute% "self._units.update" [ref% "units"]],
  effect "Group.remove_units" [update "Sub" "self._units" (ref% "self._units") (call% "set" [ref% "units"])],
  effect "Group.add_used_groups" [each (ref% "groups"),
    may (guards (call% "self._would_create_cycle" [ref% "gname"])),
    raises "ValueError", execute% "self._used_groups.update" [ref% "groups"]],
  result "Group._would_create_cycle" (either (lit "True")
    (call% "self._has_path_to" [ref% "candidate",ref% "self.name",ref% "visited"]))
    [guards (bin "Eq" (ref% "candidate") (ref% "self.name")),may (store "visited" (call% "set" []))],
  result "Group._has_path_to" boolean [
    guards (alternatives [bin "In" (ref% "start") (ref% "visited"),bin "Is" (ref% "grp") null,
      bin "Eq" (ref% "used") (ref% "target"),
      call% "Group._has_path_to" [ref% "used",ref% "target",ref% "visited"]]),
    may (execute% "visited.add" [ref% "start"]),may (store "grp" (call% "Group._REGISTRY.get" [ref% "start"])),
    may (each (ref% "grp._used_groups"))],
  effect "Group.remove_used_groups" [update "Sub" "self._used_groups" (ref% "self._used_groups")
    (call% "set" [ref% "groups"])],
  result "Group.members" (call% "frozenset" [ref% "result"]) [
    store "result" (call% "set" [ref% "self._units"]),each (ref% "self._used_groups"),
    may (store "grp" (call% "Group._REGISTRY.get" [ref% "gname"])),
    may (update "BitOr" "result" (ref% "result") (ref% "grp.members"))],
  result "Group.__contains__" (bin "In" (ref% "unit") (ref% "self.members")),
  result "Group.__iter__" (call% "iter" [ref% "self.members"]),
  result "Group.__len__" (call% "len" [ref% "self.members"]),
  result "Group.__repr__" (description (ref% "self.members")),
  result "Group.get" (call% "Group._REGISTRY.get" [ref% "name"]),
  result "Group.from_lines" (ref% "grp") [store "name" heading,store "grp" (call% "cls" [ref% "name"]),
    may (execute% "grp.add_units" [ref% "token"])],
  result "_ensure_root_group" (either (ref% "existing") (ref% "root")) [
    store "existing" (call% "Group.get" [strVal "root"]),may (store "root" (call% "Group" [strVal "root"])),
    may (execute% "root.add_units" [ref% "unit_name"])],
  effect "_build_builtin_groups" [store "root" (call% "_ensure_root_group" [ref% "ureg"]),
    may (store "valid_units" (either (ref% "root.members") null)),
    may (execute% "us.add_used_groups" [strVal "imperial"]),
    may (store "imperial" (call% "Group" [strVal "imperial"])),may (execute% "imperial.add_units" [ref% "u"]),
    may (store "us" (call% "Group" [strVal "US_customary"])),may (execute% "us.add_units" [ref% "u"]),
    may (store "metric" (call% "Group" [strVal "metric"])),may (execute% "metric.add_units" [ref% "u"]),
    may (store "cgs" (call% "Group" [strVal "cgs"])),may (execute% "cgs.add_units" [ref% "u"])]
]

theorem checkedGroup : Verified claimsGroup pyGroup :=
  verify_sound (by decide)

def claimsSystem : List Contract := [
  effect "System.__init__" [store "self.name" (ref% "name"),store "self._rules" (op "dict" []),
    may (index% "System._REGISTRY" (ref% "name") (ref% "self"))],
  effect "System.add_rule" [index% "self._rules" (ref% "dimension") (ref% "unit")],
  effect "System.remove_rule" [execute% "self._rules.pop" [ref% "dimension",null]],
  result "System.__repr__" (description (ref% "self._rules")),
  result "System.get" (call% "System._REGISTRY.get" [ref% "name"]),
  result "System.from_lines" (ref% "sys") [store "sys" (call% "cls" [either (ref% "lines") (ref% "name")]),
    may (store "name" heading),may (store "dim" (call% "ureg.get_dimensionality" [ref% "unit"])),
    ⟨fun a => a.rhs == "sys.add_rule()",either
      (call% "sys.add_rule" [call% "str" [ref% "dim"],ref% "unit"])
      (call% "sys.add_rule" [call% "dim.strip" [],call% "unit.strip" []]),false⟩],
  effect "_build_builtin_systems" [
    may (execute% "si.add_rule" [ref% "dim",ref% "unit"]),
    may (each (call% "mks.base_units.items" [])),
    standards "mks" ["meter","kilogram","second","kelvin","ampere","mole","candela"],
    standards "cgs" ["centimeter","gram","second","kelvin","ampere"],
    standards "imperial" ["foot","pound","second","degree_Fahrenheit"],
    standards "us" ["foot","pound","second","degree_Fahrenheit"],
    standards "gaussian" ["centimeter","gram","second"],
    standards "atomic" ["bohr","electron_mass","atomic_unit_of_time","atomic_unit_of_temperature","atomic_unit_of_current"],
    standards "planck" ["planck_length","planck_mass","planck_time","planck_temperature"]]
]

theorem checkedSystem : Verified claimsSystem pySystem :=
  verify_sound (by decide)

end Pintrs.Outcomes.Groups
