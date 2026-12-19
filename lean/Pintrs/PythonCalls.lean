import PyO3.Agreement
import Pintrs.Exports
import Pintrs.PythonControl

namespace Pintrs.PythonCalls
open PyO3.Control PyO3.Expression PythonControl
set_option maxHeartbeats 18000000
set_option maxRecDepth 40000

/-- Contracts for explicit positional calls. The same spelling can occur
on different native classes or on a dynamically substituted object. -/
def signatures : List (String × String × Nat) :=
  [("PyUnitRegistry","_f64_quantity",2), ("PyUnitRegistry","_scalar_quantity",2),
   ("PyUnitRegistry","_convert_array",3), ("PyUnitRegistry","_convert_complex_array",3),
   ("PyUnitRegistry","_is_non_multiplicative",1), ("PyUnitRegistry","_is_log_unit",1),
   ("PyUnitRegistry","_get_conversion_factor",2), ("PyUnitRegistry","_get_root_units",1),
   ("PyUnitRegistry","Unit",1), ("PyUnitRegistry","parse_units",1),
   ("PyUnitRegistry","convert",3), ("PyUnitRegistry","get_dimensionality",1),
   ("PyQuantity","m_as",1), ("PyQuantity","to",1), ("PyArrayQuantity","to",1),
   ("PyQuantity","to_base_units",0), ("PyArrayQuantity","to_base_units",0),
   ("PyQuantity","to_root_units",0), ("PyQuantity","_units_dict",0),
   ("PyUnit","_units_dict",0), ("PyQuantity","_units_str",0),
   ("PyUnit","_units_str",0), ("PyUnitRegistry","get_base_units",1),
   ("PyQuantity","is_compatible_with",1)]

def native : List (String × String × List String) :=
  Exports.exports.filterMap fun row =>
    match row with
    | "inputs" :: owner :: name :: args => some (owner,name,args)
    | _ => none

def linked (spec : String × String × Nat) : Bool :=
  native.any fun (owner,method,args) =>
    owner == spec.1 && args.length == spec.2.2 &&
      Exports.methods.contains (owner,method,spec.2.1)

theorem links : signatures.all linked := by decide

def matchesInputs (site : Site) : Bool :=
  signatures.all fun (_,name,n) =>
    site.name != name || (site.plain && site.positional == n)

private theorem checked :
    library.all (fun b => b.code.all (fun a => a.inputs.all matchesInputs)) := by decide

/-- The measured argument count of every direct positional invocation of
a tracked name agrees with the declared Rust slots. Includes expressions
inside comprehensions when the closure contract runs their input plans. -/
theorem arguments {S V : Type} {rt : Runtime S V} {s t : S} {out : Exit V}
    {trace : List Action} {b : Body} (member : b ∈ library)
    (run : Run rt.machine none b.code s out t trace)
    {a : Action} (action : a ∈ trace) {x : PyO3.Expression.Plan} (within : Within x a.inputs)
    {e i r j sites} (eval : Eval (rt.model a e) x i r j sites)
    {site : Site} (called : site ∈ sites) {owner : String} {count : Nat}
    (requested : (owner,site.name,count) ∈ signatures) :
    site.plain ∧ ∃ method args, (owner,method,site.name) ∈ Exports.methods ∧
      (owner,method,args) ∈ native ∧ args.length = site.positional := by
  have allowed := List.all_eq_true.mp checked b member
  have root := List.all_eq_true.mp (run.checked _ allowed) a action
  have contract := List.all_eq_true.mp (eval.checked _ (within.checked _ root)) site called
  have instanceOk := List.all_eq_true.mp contract _ requested
  simp at instanceOk
  obtain ⟨⟨c,m,args⟩,mem,correct⟩ := List.any_eq_true.mp (List.all_eq_true.mp links _ requested)
  simp at correct
  obtain ⟨⟨rfl,arity⟩,method⟩ := correct
  exact ⟨instanceOk.1,m,args,method,mem,arity.trans instanceOk.2.symm⟩

/-- A change of runtime representation (for instance an extra private
cache) is invisible to every modeled caller if primitive operations have
the same outcomes and preserve the relation on states. -/
theorem representation {S T V : Type} {m : Runtime S V} {n : Runtime T V}
    {R : S → T → Prop} (law : PyO3.Compatible R m n)
    {b : Body} (member : b ∈ library) {s t u w r q xs ys} (initial : R s t)
    (left : Run m.machine none b.code s r u xs) (right : Run n.machine none b.code t q w ys) :
    r = q ∧ R u w ∧ xs = ys ∧ Completes q ∧
      ∀ a ∈ ys, stable b.name a ∧ aligned a ∧ a.inputs.all matchesInputs := by
  obtain ⟨exit,related,trace⟩ := Run.compare law.actions left right initial
  obtain ⟨complete,safe⟩ := executions member right
  have roles := right.checked _ (List.all_eq_true.mp checked b member)
  refine ⟨exit,related,trace,complete,fun a h => ?_⟩
  exact ⟨(safe _ h).1,(safe _ h).2,List.all_eq_true.mp roles a h⟩

end Pintrs.PythonCalls
