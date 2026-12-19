import Pintrs.Objects
import Pintrs.Factory
import Pintrs.ContextSafety

namespace Pintrs.Settings
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

inductive Value where
  | flag (b : Bool)
  | typeTag (v : Factory.Tag)
  | emptyList
  | other (id : Nat)

abbrev Map := String → Option Value
abbrev emptyDict : Map := fun _ => none
abbrev emptyList := Value.emptyList
abbrev call_dict := @id Map
abbrev keywords_preprocessors (f : Map → Map) (d : Map) (v : Value) : Map :=
  fun k => if k = "preprocessors" then some v else f d k
abbrev bitOr (a b : Map) : Map := fun k => (b k).or (a k)
def initial : Map → Map → Map :=
  pythonTypedFromFile% "../../python/pintrs/__init__.py"
    "_initial_config@_DEFAULT_CONFIG" using Settings

theorem provided (defaults options : Map) (k : String) (v : Value)
    (h : options k = some v) : initial defaults options k = some v := by
  simp [initial, bitOr, h]

theorem fallback (defaults options : Map) (k : String) (h : options k = none) :
    initial defaults options k =
      if k = "preprocessors" then some .emptyList else defaults k := by
  simp [initial, bitOr, keywords_preprocessors, call_dict, emptyList, h]

structure State where
  options : Option Map
  config : Option Map
  contexts : Option ContextSafety.Stack

abbrev field__config := State.config
abbrev field__contexts := State.contexts
abbrev field__init_kwargs := State.options
abbrev set__config (s : State) (v : Option Map) := {s with config := v}
abbrev set__contexts (s : State) (v : Option ContextSafety.Stack) := {s with contexts := v}
abbrev orElse (x : Option Map) (f : Unit → Map) := x.getD (f ())
abbrev isNone {α : Type} (x : Option α) := x = none
abbrev call_ActiveContexts (_ : Unit) : Except Unit (Option ContextSafety.Stack) := .ok (some [])

def contexts : State → Except Unit (Option ContextSafety.Stack) × State :=
  pythonStateFromFile% "../../python/pintrs/__init__.py" "_get_active_contexts" using Settings

theorem context_cache (s : State) :
    let result := some (s.contexts.getD [])
    contexts s = (.ok result, {s with contexts := result}) := by
  cases s with
  | mk _ _ active => cases active <;> simp [contexts, isNone, field__contexts,
      RustFragment.Fold.bindStateResult, set__contexts]

class Defaults where
  config : Map

variable [Defaults]

abbrev call__initial_config (o : Map) : Except Unit (Option Map) :=
  .ok (some (initial Defaults.config o))

def config : State → Except Unit (Option Map) × State :=
  pythonStateFromFile% "../../python/pintrs/__init__.py" "_get_config" using Settings

theorem cached (s : State) :
    let result := some (s.config.getD (initial Defaults.config (s.options.getD emptyDict)))
    config s = (.ok result, {s with config := result}) := by
  cases s with
  | mk _ active _ => cases active <;> simp [config, field__config, isNone,
      RustFragment.Fold.bindStateResult, set__config, orElse,
      field__init_kwargs]

def decode (read : Nat → Map) (active : Nat → ContextSafety.Stack)
    (w : Objects.Wrapper) : State :=
  ⟨w.kwargs.map read,w.config.map read,w.contexts.map active⟩

variable [Constructors.DefaultRegistry]

theorem fresh (r : Bindings.Snapshot) (h : Constructors.DefaultRegistry.make = .ok r)
    (read : Nat → Map) (active : Nat → ContextSafety.Stack) (args : Option Nat) :
    ∃ w, Objects.newRegistry () args = .ok w ∧
      let s := decode read active w
      config s = (.ok (some (initial Defaults.config ((args.map read).getD emptyDict))),
        {s with config := some (initial Defaults.config ((args.map read).getD emptyDict))}) ∧
      contexts s = (.ok (some []),{s with contexts := some []}) ∧ ¬w.initialized := by
  refine ⟨_, (Objects.constructed r h args).2.1, ?_⟩
  exact ⟨cached _, context_cache _, id⟩

def view (r : Bindings.Snapshot) (cfg : Map) : Factory.Config :=
  ⟨r, cfg "force_ndarray" = some (.flag true), match cfg "non_int_type" with
    | some (.typeTag tag) => some tag
    | _ => none⟩

variable [Factory.Parser] [Factory.ArrayConversion]

/-- Constructor options reach the first numeric call without needing a
prior read of a configuration property. -/
theorem first_array (r : Bindings.Snapshot) (h : Constructors.DefaultRegistry.make = .ok r)
    (read : Nat → Map) (active : Nat → ContextSafety.Stack) (args : Nat)
    (force : read args "force_ndarray" = some (.flag true))
    (x : Factory.Input) (units : Option String)
    (numeric : x.tag = .float ∨ x.tag = .int) (scalar : ¬x.duck) :
    ∃ w cfg after, Objects.newRegistry () (some args) = .ok w ∧
      config (decode read active w) = (.ok (some cfg),after) ∧
      Factory.make (view w.inner cfg) x units =
        .array x (units.getD "dimensionless") w.inner := by
  obtain ⟨w, hw, hc, _⟩ := fresh r h read active (some args)
  exact ⟨w,_,_,hw,hc,Factory.forced _ _ _ (provided _ _ _ _ force) numeric scalar⟩

end
end Pintrs.Settings
