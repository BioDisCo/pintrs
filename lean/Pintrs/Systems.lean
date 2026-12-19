import Pintrs.Public
import PyO3

namespace Pintrs.Systems
open Bindings
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

abbrev Rules := String → Option String
instance : Coe (Option String) String := ⟨fun s => s.getD ""⟩
abbrev field__rules := @id Rules
abbrev call_dict := @id Rules
abbrev method_get := @id Rules
abbrev isNone (u : Option String) := u = none
abbrev contains (k : String) (m : Rules) := m k ≠ none

def rules : Rules → Rules :=
  pythonTypedFromFile% "../../python/pintrs/system.py" "System.rules" using Systems
def base : Rules → Rules :=
  pythonTypedFromFile% "../../python/pintrs/system.py" "System.base_units" using Systems
def method_preferred_unit_for : Rules → Rules :=
  pythonTypedFromFile% "../../python/pintrs/system.py" "System.preferred_unit_for" using Systems
def getRule : Rules → Rules :=
  pythonTypedFromFile% "../../python/pintrs/system.py" "System.get_rule" using Systems
def includes : Rules → String → Prop :=
  pythonTypedFromFile% "../../python/pintrs/system.py" "System.__contains__" using Systems

theorem consistent (m : Rules) (s : String) :
    rules m = base m ∧ getRule m s = rules m s ∧
    (includes m s ↔ getRule m s ≠ none) := ⟨rfl,rfl,Iff.rfl⟩

class Render where
  dimension : Units → String
variable [Render]

abbrev method_get_dimensionality := Public.dim
abbrev call_str (d : Result Units) := (d.map Render.dimension).toOption.getD ""
abbrev method_convert (r : Snapshot) (x : Result ℝ) (a : String) (b : Option String) :=
  x.bind fun v => Public.convert r v a (b.getD "")

def route : Rules → Snapshot → Result ℝ → String → Result ℝ × String :=
  pythonTypedFromFile% "../../python/pintrs/system.py" "System.convert" using Systems

theorem unchanged (m : Rules) (r : Snapshot) (x : ℝ) (a : String) (u : Units)
    (hu : Public.dim r a = .ok u) (miss : m (Render.dimension u) = none) :
    route m r (.ok x) a = (.ok x,a) := by
  simp [route, call_str, method_get_dimensionality, hu, Except.map, Except.toOption,
    field__rules, method_get, miss, isNone]

theorem selected (m : Rules) (r : Snapshot) (x : ℝ) (a b : String) (u : Units)
    (hu : Public.dim r a = .ok u) (hit : m (Render.dimension u) = some b) :
    route m r (.ok x) a = (Public.convert r x a b,b) := by
  simp [route, call_str, method_get_dimensionality, hu, Except.map, Except.toOption,
    field__rules, method_get, hit, isNone, method_convert, Except.bind]

theorem physical (m : Rules) (r : Snapshot) (x : ℝ) (a b : String) (du u v : Units)
    (hdim : Public.dim r a = .ok du) (hit : m (Render.dimension du) = some b)
    (ha : r.parse a = .ok u) (hb : r.parse b = .ok v)
    {s d : Scale} (hu : Denotes r.registry u s) (hv : Denotes r.registry v d)
    (hs : s.Valid) (hd : d.Valid) (h : dimension r.registry u = dimension r.registry v)
    (domain : d.accepts (s.physical x)) :
    ∃ y, route m r (.ok x) a = (.ok y,b) ∧ d.physical y = s.physical x := by
  obtain ⟨y,hc,he⟩ := Public.conservation r x a b u v ha hb hu hv hs hd h domain
  exact ⟨y, (selected m r x a b du hdim hit).trans (by rw [hc]), he⟩

end
end Pintrs.Systems
