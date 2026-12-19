import PyO3.Post

/-! Order constraints matter on failing paths too. An action can be
visible even when the remainder of an operation raises. -/
namespace Pintrs.Prerequisites
open PyO3.Control PyO3.Post
set_option maxHeartbeats 6000000
set_option maxRecDepth 40000
noncomputable section

def product : Code :=
  pythonControlFromFile% "../../python/pintrs/numpy_support.py" "_prod_impl"
def ufunc : Code :=
  pythonControlFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity.__array_ufunc__"
def batch : Code :=
  pythonControlFromFile% "../../python/pintrs/context.py" "ActiveContexts.enable"
def publish : Code :=
  pythonControlFromFile% "../../python/pintrs/__init__.py" "_ureg_enable_contexts"

def powers (a : Action) :=
  a.dest == "out_unit" && (a.rhs == "_product_unit()" || a.rhs == "_masked_product_unit()")
def reduce (a : Action) := a.dest == "result" && a.rhs == "np.prod()"
def dispatch (a : Action) := a.dest == "result"
def additive (a : Action) := a.dest == "processed" && a.rhs == "self._check_additive_compat()"
def trig (a : Action) := a.dest == "processed" && a.rhs == "self._check_trig_units()"
def copied (a : Action) := a.dest == "pending" && a.rhs == "list()"
def change (a : Action) := a.dest == "self._active"
def enabled (a : Action) := a.rhs == "active.enable()"
def publicState (a : Action) := a.dest == "_context_state.current"

theorem sites_present :
    (!product.all (fun a => !reduce a) && !ufunc.all (fun a => !dispatch a) &&
      !batch.all (fun a => !change a) && !publish.all (fun a => !publicState a)) := by decide

variable {S V : Type} {m : Machine S V} {s t : S} {out : Exit V} {trace : List Action}

theorem validate_before_output (run : Run m none product s out t trace) :
    Earlier m powers reduce trace := earlier run (by decide)

theorem prepare_before_ufunc (run : Run m none ufunc s out t trace) :
    Earlier m additive trig trace ∧ Earlier m trig dispatch trace ∧ Earlier m additive dispatch trace :=
  ⟨earlier run (by decide),earlier run (by decide),earlier run (by decide)⟩

theorem copy_before_update (run : Run m none batch s out t trace) :
    Earlier m copied change trace := earlier run (by decide)

theorem enable_before_publish (run : Run m none publish s out t trace) :
    Earlier m enabled publicState trace := earlier run (by decide)

end
end Pintrs.Prerequisites
