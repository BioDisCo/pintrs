import Pintrs.Assignment

/-! A shared conversion theorem for the right operand of comparisons
and for mixed scalar, native and NumPy array ufunc arguments. -/
namespace Pintrs.Alignment
open ArrayAPI Bindings Assignment.Python
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false
set_option maxHeartbeats 1300000

theorem physical (r : Environment) (x : Arrays.Data) (a b : String) (u v : Units)
    (hu : r.snapshot.parse a = .ok u) (hv : r.snapshot.parse b = .ok v)
    {s d : Scale} (hs : Denotes r.snapshot.registry u s)
    (hd : Denotes r.snapshot.registry v d) (vs : s.Valid) (vd : d.Valid)
    (h : dimension r.snapshot.registry u = dimension r.snapshot.registry v)
    (domain : ∀ t ∈ x.values, d.accepts (s.physical t)) :
    ∃ ys, align (.real x) a b r = .ok (.real ⟨x.shape,ys⟩) ∧
        ys.map d.physical = x.values.map s.physical := by
  by_cases eq : a = b
  · subst b
    rw [hu] at hv
    cases hv
    have same : s = d := Except.ok.inj ((scale_of hs).1.symm.trans (scale_of hd).1)
    subst d
    exact ⟨x.values,by simp [align,orElse],rfl⟩
  by_cases path : Nonlinear r a b
  · obtain ⟨ys,hy,phys⟩ := real_array_physical r.snapshot a b u v hu hv hs hd vs vd h x.values domain
    refine ⟨ys,?_,phys⟩
    rw [delegated _ _ _ _ eq path, real_path _ _ _ _ path, Arrays.Real.success _ _ _ _ _ hy]
    rfl
  · simp [Nonlinear, method__is_non_multiplicative, (Public.classes _ _ _ hu).1,
      (Public.classes _ _ _ hv).1] at path
    simp [align, isNone, orElse, eq, method__is_non_multiplicative, (Public.classes _ _ _ hu).1,
      (Public.classes _ _ _ hv).1, path, call_isinstance, method__get_conversion_factor,
      (Public.compatibility _ _ _ _ _ hu hv).2.1,h]
    rw [(scale_of hs).2 path.1,(scale_of hd).2 path.2]
    rw [(scale_of hd).2 path.2] at vd
    change factor r.snapshot.registry v ≠ 0 at vd
    refine ⟨x.values.map (· * (factor r.snapshot.registry u / factor r.snapshot.registry v)), rfl,?_⟩
    rw [List.map_map]
    apply List.map_congr_left
    intro z _
    simp only [Function.comp_apply,Scale.physical]
    field_simp

export ArrayAPI (global_np field__magnitude field__units_str field__registry method_iscomplexobj)
abbrev call_TypeError (_ : String) := Error.definition
abbrev method__get_other_mag_and_units (_ : ArrayAPI.Array) := @id (Buffer × String)
abbrev call__convert_mag := align
abbrev method__bare_compare_magnitude (q : ArrayAPI.Array) (_ : Buffer) := q.mag
abbrev isNone (_ : String) := False
local instance : Coe Buffer (Result Buffer) := ⟨Except.ok⟩
abbrev Compare := Buffer → Result Buffer → Result (List Bool)

def order : ArrayAPI.Array → (Buffer × String) → Compare → Result (List Bool) :=
  pythonTypedFromFile% "../../python/pintrs/numpy_support.py" "ArrayQuantity._order" using Alignment

theorem comparison (r : Environment) (lhs rhs : Arrays.Data) (a b : String) (cmp : Compare)
    (u v : Units) (hu : r.snapshot.parse a = .ok u) (hv : r.snapshot.parse b = .ok v)
    {s d : Scale} (hs : Denotes r.snapshot.registry u s)
    (hd : Denotes r.snapshot.registry v d) (vs : s.Valid) (vd : d.Valid)
    (h : dimension r.snapshot.registry u = dimension r.snapshot.registry v)
    (domain : ∀ t ∈ rhs.values, d.accepts (s.physical t)) :
    ∃ ys, order ⟨.real lhs,b,r⟩ (.real rhs,a) cmp =
          cmp (.real lhs) (.ok (.real ⟨rhs.shape,ys⟩)) ∧
        ys.map d.physical = rhs.values.map s.physical := by
  obtain ⟨ys,eq,phys⟩ := physical r rhs a b u v hu hv hs hd vs vd h domain
  refine ⟨ys,?_,phys⟩
  simp [order,isNone,field__magnitude,method_iscomplexobj,method__get_other_mag_and_units,
    field__registry,field__units_str,call__convert_mag,eq]

end
end Pintrs.Alignment
