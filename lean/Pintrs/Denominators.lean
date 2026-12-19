import PyO3.Extract

namespace Pintrs.Denominators

/-- String primitives restricted to one-character delimiters. -/
def method_replace (cs : List Char) (before after : String) : List Char :=
  cs.map fun c => if [c] = before.toList then after.toList.headD c else c

def method_split (cs : List Char) (sep : String) :=
  cs.splitOnP fun c => [c] == sep.toList

def factors : List Char → List (List Char) :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py" "_denominator_parts" using Denominators

def separator (c : Char) := c == '/' || c == '*'

private theorem scan (cs acc : List Char) :
    List.splitOnPPrepend (fun c => [c] == "*".toList) (method_replace cs "/" "*") acc =
      List.splitOnPPrepend separator cs acc := by
  induction cs generalizing acc with
  | nil => rfl
  | cons c cs ih =>
    have slash : "/".toList = ['/'] := by decide
    have star : "*".toList = ['*'] := by decide
    unfold method_replace at *
    rw [slash,star] at *
    by_cases h : c = '/' <;>
      simp only [List.map_cons,List.splitOnPPrepend_cons_eq_ite,List.splitOnP_eq_splitOnPPrepend,
        List.cons.injEq,and_true,h,ite_false,ite_true,List.headD_cons,separator] <;>
      simp_all [-List.splitOnPPrepend_nil_right]

theorem all_factors (cs : List Char) : factors cs = cs.splitOnP separator :=
  scan cs []

end Pintrs.Denominators
