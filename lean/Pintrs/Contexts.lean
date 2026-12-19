import Pintrs.Bridge

namespace Pintrs.Contexts
set_option linter.style.nameCheck false
open scoped Classical
noncomputable section

/-- SI exponents of length, time, mass and temperature, in that order. -/
abbrev Dim := ℤ × ℤ × ℤ × ℤ
@[ext] structure Reading where
  value : ℝ
  dim : Dim


instance : Mul Reading := ⟨fun a b => ⟨a.value * b.value, a.dim + b.dim⟩⟩
instance : Div Reading := ⟨fun a b => ⟨a.value / b.value, a.dim - b.dim⟩⟩

def length : Dim := (1,0,0,0)
def frequency : Dim := (0,-1,0,0)
def energy : Dim := (2,-2,1,0)
def temperature : Dim := (0,0,0,1)

def method_Quantity (_ : Unit) (x : ℝ) (s : String) : Reading :=
  ⟨x, match s with
    | "meter / second" => (1,-1,0,0)
    | "joule * meter" => (3,-2,1,0)
    | "joule / hertz" => (2,-1,1,0)
    | "joule / kelvin" => (2,-2,1,-1)
    | _ => (0,0,0,0)⟩

abbrev Transform := Unit → Reading → Unit → Reading
def lf : ℝ → Transform :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "_build_spectroscopy_context._len_to_freq@_SPEED_OF_LIGHT" using Contexts
def fl : ℝ → Transform :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "_build_spectroscopy_context._freq_to_len@_SPEED_OF_LIGHT" using Contexts
def le : ℝ → ℝ → Transform :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "_build_spectroscopy_context._len_to_energy@_PLANCK,_SPEED_OF_LIGHT" using Contexts
def el : ℝ → ℝ → Transform :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "_build_spectroscopy_context._energy_to_len@_PLANCK,_SPEED_OF_LIGHT" using Contexts
def fe : ℝ → Transform :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "_build_spectroscopy_context._freq_to_energy@_PLANCK" using Contexts
def ef : ℝ → Transform :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "_build_spectroscopy_context._energy_to_freq@_PLANCK" using Contexts
def et : ℝ → Transform :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "_build_boltzmann_context._energy_to_temp@_K_BOLTZMANN" using Contexts
def te : ℝ → Transform :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "_build_boltzmann_context._temp_to_energy@_K_BOLTZMANN" using Contexts
def ac : ℝ → Unit → ℝ → Unit → ℝ :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "_build_chemistry_context._amount_to_count@_AVOGADRO" using Contexts
def ca : ℝ → Unit → ℝ → Unit → ℝ :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "_build_chemistry_context._count_to_amount@_AVOGADRO" using Contexts

theorem spectroscopy (c h x : ℝ) (hc : 0 < c) (hh : 0 < h) (hx : 0 < x) :
    let l : Reading := ⟨x,length⟩
    let f := lf c () l ()
    let e := le h c () l ()
    f.dim = frequency ∧ e.dim = energy ∧ fl c () f () = l ∧
    el h c () e () = l ∧ fe h () f () = e ∧ ef h () e () = f := by
  dsimp only
  refine ⟨rfl, rfl, ?_, ?_, ?_, ?_⟩ <;> refine Reading.ext ?_ rfl
  · change c / (c / x) = x
    field_simp
  · change h * c / (h * c / x) = x
    field_simp
  · exact (mul_div_assoc h c x).symm
  · change h * c / x / h = c / x
    field_simp

theorem boltzmann (k x : ℝ) (hk : 0 < k) :
    (et k () ⟨x,energy⟩ ()).dim = temperature ∧
    (te k () ⟨x,temperature⟩ ()).dim = energy ∧
    et k () (te k () ⟨x,temperature⟩ ()) () = ⟨x,temperature⟩ ∧
    te k () (et k () ⟨x,energy⟩ ()) () = ⟨x,energy⟩ := by
  refine ⟨rfl, rfl, Reading.ext ?_ rfl, Reading.ext ?_ rfl⟩
  · exact mul_div_cancel_right₀ x hk.ne'
  · exact div_mul_cancel₀ x hk.ne'

theorem chemistry (n x : ℝ) (hn : 0 < n) :
    ca n () (ac n () x ()) () = x ∧ ac n () (ca n () x ()) () = x :=
  ⟨mul_div_cancel_right₀ x hn.ne', div_mul_cancel₀ x hn.ne'⟩

abbrev Context := Unit → Reading → String → String → Option Reading
abbrev field__active := @id (List Context)
abbrev method_transform := @id Context
abbrev isNone (x : Option Reading) := x = none
def firstReturn {α β : Type} (xs : List α) (step : α → Option β) (fallback : Unit → β) :=
  (xs.findSome? step).getD (fallback ())

def find : List Context → Context :=
  pythonTypedFromFile% "../../python/pintrs/context.py" "ActiveContexts.find_transform" using Contexts

theorem priority (xs ys : List Context) (f : Context) (q x : Reading) (a b : String)
    (miss : ∀ g ∈ xs, g () q a b = none) (hit : f () q a b = some x) :
    find (xs ++ f :: ys) () q a b = some x := by
  induction xs with
  | nil => simp [find, firstReturn, field__active, method_transform, hit, isNone]
  | cons g xs ih =>
    simp [find, firstReturn, field__active, method_transform, miss g (by simp), isNone] at *
    exact ih miss

end
end Pintrs.Contexts
