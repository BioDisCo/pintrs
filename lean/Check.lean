import Pintrs
open Lean
run_cmd do
  let env ← getEnv
  let mut count : Nat := 0
  for (name, info) in env.constants do
    if `Pintrs |>.isPrefixOf name then
      if let .thmInfo _ := info then
        count := count + 1
        let axioms ← collectAxioms name
        for a in axioms do
          unless #[`propext, `Classical.choice, `Quot.sound].contains a do
            throwError "unexpected axiom {a} in {name}"
  logInfo m!"checked {count} theorem declarations"
