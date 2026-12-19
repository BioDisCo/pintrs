import Pintrs.Alignment
import PyO3.Post

/-! Connect the finite Python execution of the mixed-operand ufunc loop
to the typed conversion theorem at its indexed write. -/
namespace Pintrs.AlignmentStep
open PyO3.Control PyO3.Expression PyO3.Post ArrayAPI
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 2400000

def code : Code :=
  pythonControlFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity._check_additive_compat"

def converts (a : Action) := a.dest == "result[]" && a.rhs == "_convert_mag()"
def expression := (collect converts code).headD .empty
theorem checked : unique converts code expression := by decide

variable {S V : Type} {rt : Runtime S V} {s t : S} {out : Exit V}
  {trace : List Action} {a : Action} {ex : Option V} {i j : S} {vs : List V} {sites : List Site}

def read (d : Algebra V) (name : String) := d.op ("read " ++ name) []
def sourceValue (d : Algebra V) := d.op "getitem" [read d "processed",read d "idx"]
def unitText (d : Algebra V) (name : String) := d.call (read d "str") [read d name]
def registry (d : Algebra V) := d.op "attribute _registry" [read d "self"]

theorem operands (run : Run rt.machine none code s out t trace)
    (visit : a ∈ trace) (sel : converts a)
    (eval : Eval (rt.model a ex) a.inputs i (.ok vs) j sites)
    (d : Algebra V) (law : Agrees d (rt.model a ex)) :
    vs = [d.call (read d "_convert_mag") [sourceValue d,unitText d "unit",
          unitText d "base_unit",registry d], read d "result",read d "idx"] :=
  inputs_eq checked run visit sel eval d law (read d "None")

/-- The wrapper has already unpacked the operand. Only the meaning of
the primitive values and dispatch at this visit is assumed. The same
registry and conversion operation cover both Rust and NumPy buffers. -/
structure Codec (d : Algebra V) where
  buffer : Buffer → V
  text : String → V
  environment : Environment → V
  dispatch : ∀ x src dst env y, Assignment.Python.align x src dst env = .ok y →
    d.call (read d "_convert_mag") [buffer x,text src,text dst,environment env] = buffer y

theorem physical (run : Run rt.machine none code s out t trace)
    (visit : a ∈ trace) (sel : converts a)
    (eval : Eval (rt.model a ex) a.inputs i (.ok vs) j sites)
    (d : Algebra V) (law : Agrees d (rt.model a ex)) (codec : Codec d)
    (env : Environment) (data : Arrays.Data) (src dst : String)
    (operand : sourceValue d = codec.buffer (.real data))
    (name : unitText d "unit" = codec.text src)
    (target : unitText d "base_unit" = codec.text dst)
    (reg : registry d = codec.environment env)
    (u v : Units) (hu : env.snapshot.parse src = .ok u) (hv : env.snapshot.parse dst = .ok v)
    {p q : Scale} (hp : Denotes env.snapshot.registry u p)
    (hq : Denotes env.snapshot.registry v q) (vp : p.Valid) (vq : q.Valid)
    (dim : dimension env.snapshot.registry u = dimension env.snapshot.registry v)
    (domain : ∀ x ∈ data.values, q.accepts (p.physical x)) :
    ∃ ys, vs = [codec.buffer (.real ⟨data.shape,ys⟩), read d "result",read d "idx"] ∧
        ys.map q.physical = data.values.map p.physical := by
  obtain ⟨ys,converted,h⟩ := Alignment.physical env data src dst u v hu hv hp hq vp vq dim domain
  refine ⟨ys,?_,h⟩
  rw [operands run visit sel eval d law,operand,name,target,reg,codec.dispatch _ _ _ _ _ converted]

end
end Pintrs.AlignmentStep
