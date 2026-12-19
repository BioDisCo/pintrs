import Pintrs.Outcomes

namespace Pintrs.Outcomes.Formatting
open PyO3.Post PyO3.Control Pintrs.PythonControl
set_option maxHeartbeats 16000000
set_option maxRecDepth 40000

private def parsed := store "?" (call% "_parse_format_spec" [ref% "spec"])
private def number (x : Test) := call% "str" [either x (call% "int" [x])]
private def neg (s : String) := op "USub" [lit s]
private def command (x : Test) := rendered [strVal "\\\\",formatted x]
private def positive := call% "separator.join" [ref% "pos_parts"]
private def styled (style sep : String) := call% "_format_components" [ref% "components",
  kw "exp_formatter" (strVal style),kw "separator" (strVal sep),kw "div_char" (strVal "/")]
def claimsFormatting : List Contract := [
  result "_format_default_magnitude" (number (ref% "value")),
  result "_parse_format_spec" (op "Tuple" [ref% "mag_fmt",ref% "unit_mode",ref% "use_abbrev"]) [
    store "use_abbrev" (bin "In" (strVal "~") (ref% "spec")),
    store "clean" (call% "spec.replace" [strVal "~",strVal ""]),
    store "unit_mode" (alternatives [strVal "D",strVal "Lx",atKey (ref% "clean") (neg "1")]),
    store "mag_fmt" (either (ref% "clean") (atKey (ref% "clean")
      (op "slice" [null,either (neg "1") (neg "2"),null])))],
  result "_get_components" (either (ref% "raw") (call% "_parse_unit_str_to_components" [ref% "symbol_str",ref% "raw"]))
    [store "raw" (call% "list" [call% "unit._units_dict" []]),may (store "symbol_str" (call% "unit._units_str" []))],
  result "_parse_unit_str_to_components" (either (ref% "raw") (ref% "result")) [
    may (store "parts" (call% "unit_str.split" [strVal " / "])),
    may (store "result" (op "List" [])),may (store "?" (call% "_parse_unit_token" [ref% "token"])),
    may (execute% "result.append" [pair (ref% "name") (either (ref% "exp") (op "USub" [ref% "exp"]))])],
  result "_parse_unit_token" (either (pair (call% "name.strip" []) (call% "float" [ref% "exp_str"]))
    (pair (ref% "token") (lit "1.0"))) [store "token" (call% "token.strip" []),
      may (store "?" (call% "token.rsplit" [strVal " ** ",lit "1"]))],
  result "_format_components" (alternatives [
    rendered [strVal "$",formatted (ref% "numer"),strVal "$"],
    rendered [strVal "$\\\\frac{",formatted (ref% "numer"),strVal "}{",formatted (ref% "denom"),strVal "}$"],
    positive,strVal "dimensionless",bin "Add" (bin "Add" (strVal "1") (ref% "div_char"))
      (call% "div_char.join" [ref% "neg_parts"]),
    call% "div_char.join" [op "List" [positive,star (ref% "neg_parts")]]]) [
      store "pos" (stream (ref% "components")),store "neg" (stream (ref% "components")),
      store "pos_parts" (stream (ref% "pos")),store "neg_parts" (stream (ref% "neg"))],
  result "_format_components._fmt" (alternatives [ref% "name",
    bin "Add" (ref% "name") (call% "s.translate" [ref% "_SUPERSCRIPT_MAP"]),
    rendered [strVal "\\\\mathrm{",formatted (ref% "escaped"),strVal "}^{",formatted (ref% "e_str"),strVal "}"],
    rendered [formatted (ref% "name"),strVal "<sup>",formatted (ref% "e_str"),strVal "</sup>"],
    rendered [formatted (ref% "name"),strVal " ** ",formatted (ref% "e_str")]]) [
      store "a" (call% "abs" [ref% "exp"]),may (store "e_str" (number (ref% "a"))),
      may (store "s" (number (ref% "a")))],
  result "_split_si_prefix" (either (op "List" [command (ref% "prefix"),command (ref% "base")])
    (op "List" [command (ref% "name")])) [
      each (call% "sorted" [ref% "_SI_PREFIXES",kw "key" (ref% "len"),kw "reverse" (lit "True")])],
  result "_format_siunitx" (meth (strVal "") "join" [ref% "parts"]) [store "parts" (op "List" []),
    may (store "si_name" (call% "_SIUNITX_NAMES.get" [ref% "name",ref% "name"])),
    may (store "cmd_parts" (call% "_split_si_prefix" [ref% "si_name"])),
    may (store "cmd" (meth (strVal "") "join" [ref% "cmd_parts"])),
    may (execute% "parts.append" [either (ref% "cmd") (operator "Add")])],
  result "format_unit" (alternatives [
    styled "pretty" "·",styled "html" " ",call% "_format_components" [ref% "components",kw "exp_formatter" (strVal "latex")],
    call% "_format_siunitx" [ref% "components"],call% "_format_components" [ref% "components"]])
    [parsed,store "components" (call% "_get_components" [ref% "unit",ref% "use_abbrev"])],
  result "format_quantity" (either
    (rendered [strVal "\\\\SI[]{",formatted (ref% "mag_str"),strVal "}{",formatted (ref% "unit_str"),strVal "}"])
    (rendered [formatted (ref% "mag_str"),strVal " ",formatted (ref% "unit_str")])) [
      parsed,store "q" (either (ref% "quantity") (call% "quantity.to_compact" [])),
      store "mag_str" (either (call% "format" [ref% "q.magnitude",ref% "mag_fmt"])
        (call% "_format_default_magnitude" [ref% "q.magnitude"])),
      store "unit_spec" (bin "Add" (either (strVal "~") (strVal "")) (ref% "unit_mode")),
      store "unit_str" (call% "format_unit" [ref% "q.units",ref% "unit_spec"])]
]

theorem checkedFormatting : Verified claimsFormatting pyFormatting :=
  verify_sound (by decide)

end Pintrs.Outcomes.Formatting
