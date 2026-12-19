import Pintrs.ExpressionCache

/-! The scanner consumes only ASCII signs, digits, dot and exponent marker.
We count characters in the suffix model. The UTF-8 byte lengths of the
unchanged suffix cancel in the prefix length and in all tests for progress. -/
namespace Pintrs.NumberText
open scoped Classical
noncomputable section
set_option linter.style.nameCheck false

abbrev Text := List Char
abbrev method_starts_with (s : Text) (c : Char) := s.head? = some c
abbrev method_is_ascii_digit := Char.isDigit
abbrev method_trim_start_matches (s : Text) (p : Char → Bool) := s.dropWhile p
abbrev method_strip_prefix (s : Text) (c : Char) :=
  if s.head? = some c then some s.tail else none
abbrev method_len := @List.length Char
abbrev slice_from (s : Text) (n : Nat) := s.drop n
abbrev slice_to (s : Text) (n : Nat) := s.take n
abbrev method_trim (s : Text) := (ExpressionCache.method_trim (String.ofList s)).toList
class AsText (α : Type) where
  read : α → Text
instance : AsText String := ⟨String.toList⟩
instance : AsText Text := ⟨id⟩
abbrev method_to_string {α : Type} [AsText α] := @AsText.read α _

def call_skip_sign : Text → Text :=
  rustFoldFromFile% "../../src/lib.rs" "skip_sign" using NumberText
def call_skip_mantissa : Text → Text :=
  rustFoldFromFile% "../../src/lib.rs" "skip_mantissa" using NumberText
def call_skip_exponent : Text → Text :=
  rustFoldFromFile% "../../src/lib.rs" "skip_exponent" using NumberText
def split : Text → Text × Text :=
  rustFoldFromFile% "../../src/lib.rs" "parse_quantity_string" using NumberText

def parse (s : String) : String × String :=
  let parts := split s.toList
  (String.ofList parts.1, String.ofList parts.2)

def signed (s : Text) :=
  match s with
  | '+' :: xs | '-' :: xs => xs
  | xs => xs

def noDigits (s : Text) := ∀ c, s.head? = some c → c.isDigit = false

theorem sign (s : Text) : call_skip_sign s = signed s := by
  cases s with
  | nil => rfl
  | cons c cs =>
    by_cases hp : c = '+' <;> by_cases hm : c = '-' <;>
      simp_all [call_skip_sign, method_starts_with, slice_from, signed]

theorem digits (xs rest : Text) (hd : ∀ c ∈ xs, c.isDigit = true) (hr : noDigits rest) :
    (xs ++ rest).dropWhile Char.isDigit = rest := by
  induction xs with
  | nil =>
    cases rest with
    | nil => rfl
    | cons c cs => simp [hr c rfl]
  | cons c xs ih =>
    simp [hd c (by simp), ih (fun d h => hd d (by simp [h]))]

theorem marker (s : Text) (c : Char) (hc : c = 'e' ∨ c = 'E')
    (h : noDigits (signed s)) : call_skip_exponent (c :: s) = c :: s := by
  have empty := digits [] (signed s) (by simp) h
  simp only [List.nil_append] at empty
  rcases hc with rfl | rfl <;>
    simp [call_skip_exponent, method_starts_with, slice_from, sign, method_trim_start_matches,
      method_is_ascii_digit, empty]

theorem scientific (c : Char) (hc : c = 'e' ∨ c = 'E')
    (s xs rest : Text) (hs : signed s = xs ++ rest) (hne : xs ≠ [])
    (hd : ∀ d ∈ xs, d.isDigit = true) (hr : noDigits rest) :
    call_skip_exponent (c :: s) = rest := by
  rcases hc with rfl | rfl <;>
    simp [call_skip_exponent, method_starts_with, slice_from, sign, hs, method_trim_start_matches,
      method_is_ascii_digit, digits xs rest hd hr, method_len, hne]

theorem unit_only (s : Text) (t : Text) (ht : method_trim s = t)
    (hs : signed t = t) (hd : noDigits t) (hp : t.head? ≠ some '.') :
    split s = (['1'],t) := by
  have empty := digits [] t (by simp) hd
  simp only [List.nil_append] at empty
  simp [split, ht, call_skip_mantissa, sign, hs, method_trim_start_matches,
    method_is_ascii_digit, empty, method_strip_prefix, hp]
  rfl

theorem attached (text m suffix : Text) (trim : method_trim text = m ++ suffix)
    (hm : m ≠ []) (hs : call_skip_mantissa (m ++ suffix) = suffix)
    (he : call_skip_exponent suffix = suffix) :
    split text = (m, method_trim suffix) := by
  simp [split, trim, hs, he, method_len, hm, method_to_string, AsText.read]


/-- For every signed integer or decimal mantissa and every e/E-initial
unit whose next characters do not form an exponent, keep the full unit. -/
theorem adjacent_marker (text m pre integral frac rest : Text) (c : Char)
    (trim : method_trim text = m ++ c :: rest) (nonempty : m ≠ [])
    (signpart : signed (m ++ c :: rest) = integral ++ pre)
    (whole : ∀ x ∈ integral, x.isDigit = true)
    (decimal : pre = c :: rest ∨
      (pre = '.' :: (frac ++ c :: rest) ∧ ∀ x ∈ frac, x.isDigit = true))
    (hc : c = 'e' ∨ c = 'E') (noexp : noDigits (signed rest)) :
    split text = (m, method_trim (c :: rest)) := by
  apply attached text m (c :: rest) trim nonempty _ (marker rest c hc noexp)
  have hc' : noDigits (c :: rest) := by
    rcases hc with rfl | rfl <;> intro k hk <;> simp at hk <;> subst k <;> decide
  have hd : noDigits pre := by
    rcases decimal with eq | ⟨eq,_⟩
    · exact eq.symm ▸ hc'
    · subst pre
      intro k hk
      simp at hk
      subst k
      decide
  simp only [call_skip_mantissa, sign, signpart, method_trim_start_matches,
    method_is_ascii_digit, digits integral pre whole hd, method_strip_prefix]
  rcases decimal with eq | ⟨eq,hf⟩
  · subst pre
    rcases hc with rfl | rfl <;> rfl
  · subst pre
    exact digits frac (c :: rest) hf hc'

end
end Pintrs.NumberText
