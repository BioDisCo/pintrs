import PyO3.Post
import Pintrs.PythonControl

/-! Specifications of values and effects in a Python frame. Each predicate
restricts the actual primitive results witnessed by PyO3.Post.Produces. -/
namespace Pintrs.Outcomes
open PyO3.Post PyO3.Control

def alternatives (ps : List Test) : Test := fun x => ps.any (· x)
def together (ps : List Test) : Test := fun x => ps.all (· x)

private def positions : List Test → List Origin → Bool
  | [], [] => true
  | p :: ps, x :: xs => p x && positions ps xs
  | _, _ => false

def operands (p : Test) (ps : List Test) : Test :=
  fun x => p x && positions ps x.inputs

def op (k : String) := operands (operator k)
def lit (s : String) := op ("literal " ++ s) []
def strVal (s : String) := lit ("'" ++ s ++ "'")
def field (k : String) (p : Test) := op ("attribute " ++ k) [p]
def kw (n : String) (v : Test) := op ("keyword " ++ n) [v]
def star (p : Test) := op "starred" [p]
def pair (x y : Test) := op "Tuple" [x,y]
def atKey (x i : Test) := op "getitem" [x,i]
def bin (k : String) (l r : Test) := op k [l,r]
def formatted (p : Test) := both (operator "format -1") (argument 0 p)
def rendered (ps : List Test) := op "JoinedStr" ps
def direct (n : String) := op ("read " ++ n) []

open Lean in
macro "ref% " n:str : term => do
  let x :: xs := n.getString.splitOn "." | Macro.throwError "empty path"
  let mut p ← `(direct $(Syntax.mkStrLit x))
  for k in xs do p ← `(field $(Syntax.mkStrLit k) $p)
  return p

def applyTo (p : Test) := operands (invocation p)
macro "call% " n:str a:term:max : term => `(applyTo (ref% $n) $a)
def meth (x : Test) (k : String) := applyTo (field k x)
def stream (p : Test) : Test := fun x =>
  match x with
  | .closure _ _ => positions [p] x.inputs
  | _ => false

def null := lit "None"
def boolean := either (lit "True") (lit "False")
def unsupported := ref% "NotImplemented"

def update (k n : String) (x y : Test) : Clause :=
  ⟨fun a => a.kind == .execute && a.name == k ++ " " ++ n,
    both (component 0 x) (component 1 y),true⟩
def store (n : String) (p : Test) : Clause :=
  ⟨fun a => a.dest == n,component 0 p,true⟩
def indexAt (n : String) (addr : Test) (key value : Test) : Clause :=
  ⟨fun a => a.dest == n ++ "[]",
    together [component 0 value, component 1 addr, component 2 key],true⟩
macro "index% " n:str k:term:max p:term:max : term => `(indexAt $n (ref% $n) $k $p)
def executeAt (n : String) (callee : Test) (args : List Test) : Clause :=
  ⟨fun a => a.kind == .execute && a.rhs == n ++ "()" && a.dest == "",
    component 0 (applyTo callee args),true⟩
macro "execute% " n:str a:term:max : term => `(executeAt $n (ref% $n) $a)
def guards (p : Test) : Clause := ⟨fun a => a.kind == .test, p, true⟩
def each (p : Test) : Clause := ⟨fun a => a.kind == .iterate, p, true⟩
def may (c : Clause) : Clause := {c with required := false}
def raises (k : String) : Clause :=
  ⟨fun a => a.kind == .raiseError, component 0 (applyTo (direct k) [direct "msg"]), false⟩
def result (name : String) (p : Test) (effects : List Clause := []) : Contract :=
  ⟨name,.value p,effects⟩
def effect (name : String) (effects : List Clause) : Contract :=
  ⟨name,.unit,effects⟩
def fails (name : String) (effects : List Clause) : Contract :=
  ⟨name,.fails,effects⟩

end Pintrs.Outcomes
