# Verifying pintrs

The central question is whether changing the unit of a reading changes the
physical quantity it represents. For resolved units of the same dimension,
the answer should be no. The proof covers arbitrary readings and registry
entries under the scale and domain assumptions below.

## Run the checks

Use adjacent checkouts of `pintrs` and
[`BioDisCo/language-semantics`](https://github.com/BioDisCo/language-semantics).
The verified revision of `language-semantics` is
`99b47119b3f9408c4206c9dbf1c489373050bd13`. Lake loads `rust-lean/`
and `pyo3-lean/` from that checkout.
The [Lake configuration](lakefile.toml) uses relative paths for them and
pins `pythonLean` to `python-lean-v0.3.0` and Mathlib to `v4.34.0`.
The [manifest](lake-manifest.json) locks the Git revisions. The build
requires Rust, Cargo, Python 3.12 or later and elan.

From the pintrs root, with the Python test environment active, run

```sh
python -m pip install -e . numpy pytest
cargo test
python -m pytest tests/test_conversion_invariants.py tests/test_measurement_invariants.py
cd lean
lake exe cache get
lake build --wfail
lake env lean Check.lean
python inventory.py | diff -u inventory.md -
```

Native tests embed CPython. Run them with the same virtual environment
active, with NumPy visible to the embedded interpreter. Maturin enables
the Cargo `extension-module` feature when building the extension. Ordinary
`cargo test` instead links libpython for the test executable.

Use the cache step on first build. [Check.lean](Check.lean) checks that the
public theorem declarations in `Pintrs` use only Lean's standard axioms of
propositional extensionality, classical choice and quotient soundness.
In each shared package run `lake test`.
In `rust-lean` also run `cargo test --locked --manifest-path extractor/Cargo.toml`.

## How Python and Rust meet

[ExpressionAPI.create_and_convert](Pintrs/ExpressionAPI.lean) starts at Python's
`UnitRegistry.Quantity` implementation, follows the ordinary numeric path
into the Rust constructor, and uses the public conversion wrapper. Given
a standard registry, two expressions in the supported grammar with
numeric coefficient one, valid compatible scales and an admissible
reading, Lean derives both parses. It proves that the constructed and
converted quantities have the expected named exponents and registry
and that the conversion preserves the physical value. The destination
also parses to the same units when using the cache left by the source
parse. The statement quantifies over the reading, both units and the
registry.

1. [Exports](Pintrs/Exports.lean) reads class registrations and method
   names, including PyO3 renames and constructors, and Python imports and
   assignments. The theorem checks uniqueness of declared method names
   per class and the bindings used by the conversion path.
2. [Bridge](Pintrs/Bridge.lean) reads the saved `Quantity.to` alias and
   its replacement in `__init__.py`. The bridge extracts the guarded call
   as a `PythonFragment.Expr`. The pinned `PythonFragment.Protected.eval`
   invokes an operation backed by the extracted Rust `PyQuantity::to`.
   [Exceptions](Pintrs/Exceptions.lean) checks the Rust error conversion
   for all five domain error classes. Only a dimensionality error enters
   context fallback. The argument decoder accepts text, units and quantities.
3. The shared `pyo3-lean` package uses CPython's AST and the shared typed
   term elaborator for Python branches, closures, method calls, handlers
   and state updates outside the guarded expression. Those constructs use
   the typed extension, separate from the pinned evaluator. Rust bodies
   come from `syn` before macro expansion. Model definitions in each proof
   give the meaning of primitive operations and external calls.
4. Lake tracks every production Rust and Python file. Changing the
   applicable Rust exception mapping, the Python exception guard or the
   position of the first write relative to unit lookup in `ArrayQuantity.ito`
   breaks the corresponding proof.
   The [public regressions](../tests/test_conversion_invariants.py) also
   exercise runtime behavior through the compiled extension.

## Coverage and proof boundaries

The [inventory](inventory.md) checks all 311 Rust and 499 Python function
bodies, including nested functions and all 165 `#[pymethods]` methods.
The inventory fails on missing source files, unmatched selectors, Rust
functions without typed extractions or a proof module outside the checked
imports. A lexical body counts once even when several proofs select it.

* All 311 Rust bodies have typed source models. Some use a narrower
  interpretation, such as a formatting contract for a native error.
* [PythonControl](Pintrs/PythonControl.lean) checks the names of all 499
  Python bodies against an independent scan. The shared semantics read
  their statements and expression inputs. Every finite modeled execution
  respects the loop boundaries. Direct writes to existing array data,
  units, dtype and registry fields are confined to the specified sites.
  The proof checks the operands passed to `fill`, `put` and indexed writes
  on the NumPy quantity. State preservation assumes that the other
  primitives respect the corresponding fields.
* [PythonCalls](Pintrs/PythonCalls.lean) checks 24 method signatures,
  including the real and complex array converters. For each matching
  positional call in any body, the number of evaluated arguments agrees
  with the Rust parameter slots after removing the receiver and Python
  token. This covers calls in deferred bodies when the model runs them.
  The method spelling alone does not establish a runtime object's class.
  For example, `_units_str` is a method on a scalar and a property on a
  native array. The property is excluded from the method contracts.
  `representation` also compares finite executions across two runtimes
  with different state representations. If matched primitive operations
  and statement completions return the same observations and preserve
  a relation on states, each body returns or raises identically, visits
  the same actions and ends in related states. The proof does not assume
  termination on arbitrary inputs.
* 92 Python functions have specialized typed models. 408 have individual
  outcome contracts. One, `ArrayQuantity._order`, has both. Every Python
  function has at least one of these two forms of coverage. The inventory
  rejects a missing selection or duplicate contract. The two forms of
  coverage establish different properties, described below.
* [Effects](Pintrs/Effects.lean) checks direct field assignments in all
  810 bodies. Only scalar assignment and Python array in-place conversion
  directly rebind tracked magnitude or units on a live quantity. The
  check excludes indirect mutations through buffers, callbacks and
  macros.

### Reading a Python outcome contract

The links in the outcome column lead to declarations in 17 modules.
[Outcomes](Pintrs/Outcomes.lean) defines the predicates. Each set of
declarations ends with a kernel-checked `Verified` theorem over the
corresponding production file. The shared `PyO3.Post.verify_sound`
requires a unique lexical definition and covers all finite runs of that
body under the ordinary rule for Python return values. For a returned
value, `Produces` witnesses the primitive operations and the actual
operand values that produced it. A value contract excludes fallthrough.
A unit contract permits falling through or a bare return. A failure
contract rules out normal completion.

A required effect must occur on every normal run. A `may` clause checks
every matching input evaluation, including on exceptional paths, and also
requires at least one matching instruction in the file. The clause leaves
open whether a particular run reaches that instruction. For example,
[PintArray.__setitem__](Pintrs/OutcomesPandas.lean) requires an indexed
write to the column at the caller's key. Its alternatives include taking
the magnitude after conversion into the column units. The semantics of
the write itself, including casting, are a runtime contract.

These are restrictions on observable values, calls and effects. The union
of alternative outcomes can lose correlations between branch guards and
results. A local read by itself does not identify which earlier assignment
supplied the value. Comprehension contracts constrain the outer iterable
and rely on the closure implementation for the elements. For instance,
the `_null_space` contract checks pivot bookkeeping and construction of
the candidate vectors. It does not show that they form a basis for every
input matrix. The inventory measures source coverage.

[AlignmentStep](Pintrs/AlignmentStep.lean) gives an example of turning
this model into a numerical theorem. `inputs_eq` reduces the operands at an
actual indexed write in the ufunc alignment loop to an equation in a
local interpretation of Python operations. Under the dispatch and value
encoding laws, [Alignment](Pintrs/Alignment.lean) then proves that each
converted element represents the original physical value. This covers
identical units, ordinary scale ratios and nonlinear conversion of real
arrays. The comparison proof uses the same theorem with the left operand
as the target. [Prerequisites](Pintrs/Prerequisites.lean) proves that a
trace reaching the general ufunc call first completes additive and
trigonometric checks. It also checks the ordering of product validation
and context publication on paths that raise.

### Further source-level results

[GenericConversion](Pintrs/GenericConversion.lean) reads `GenericQuantity.to`
and `to_base_units`. For compatible, valid scales and admissible inputs
the result represents the same physical value and agrees with the Rust
scalar conversion in exact arithmetic. Converting zero gives the affine
change of origin. Applying it after scaling keeps a `Decimal` or `Fraction`
reading in its native type. Logarithmic conversions use the scalar
conversion directly. The root theorem requires the formatted root to parse
back with the same dimension and unit scale. The model assumes successful,
lossless casts. At runtime the registry coefficients and logarithmic
operations use binary64, and decimal arithmetic uses the active context.

[GenericKeys](Pintrs/GenericKeys.lean) follows generic equality, hashing
and ordering through the same base-unit key. For two generic quantities
with successful, stable key construction, equality holds exactly when
both weak comparisons hold. With valid scales and compatible roots,
`physical_order` proves that all five comparisons agree with comparison
of the physical values. Different root units give inequality and a
dimensionality error when ordered. The hash proof uses the Rust unit
equality and hash implementations on distinct keys in each exponent map.
It assumes a stable registry, numeric context and Python numeric hash.
Computing the base key costs a conversion for non-base units. This keeps
the type of the magnitude and avoids rounding one operand into the other
operand's unit depending on the direction of comparison.

[Uncertainty](Pintrs/Uncertainty.lean) models independent first-order
uncertainties in exact reals. For affine units the squared physical
uncertainty is invariant under conversion including a change of origin.
For sums and differences the two squared physical uncertainties add
in the result scale. This requires compatible source and result units
and the same result scale in the two registries. The proof uses the
extracted Rust conversion ratio after successful parsing and excludes
logarithmic scales. A nominal quantity operation supplies the central
value and output units. For a product of readings $x,y$ with uncertainties
$u,v$, the squared uncertainty is $(yu)^2+(xv)^2$. For a quotient with
$y \ne 0$ it is $(u/y)^2+(xv/y^2)^2$. These formulas include zero
numerators. `math.hypot` is interpreted as the exact Euclidean norm.

[ProductUnits](Pintrs/ProductUnits.lean) proves that the exponent for each
key is its input exponent repeated once per reduced element. Array sizes
and products use unbounded naturals, and exponents use exact reals. NumPy
supplies validated axes and broadcast mask rows. The masked theorem
counts selected factors in every row, rejects different counts for a
unit-bearing output and uses the ordinary reduced shape for no output
cells. The masked helper runs before the dimensioned `np.prod` call so
that a mismatched mask cannot change an `out` buffer through that call.

[Denominators](Pintrs/Denominators.lean) proves that normalization and
splitting of any denominator separates every slash and multiplication
sign. The proof uses lists of characters and single-character string
operations. [Bridge.numeric_context](Pintrs/Bridge.lean) shows that a
numeric result from an active transformation is interpreted using the
Rust-resolved root units of its parsed destination.

[ModuleAPI](Pintrs/ModuleAPI.lean) follows the Rust module initializer.
Successful import requires all four class and six exception registrations
to succeed. The first failing operation determines the error. Python can
replace a method after import, as it does for formatting. In that case a
theorem about the native body alone applies to the native implementation.

## Registry startup, configuration and contexts

[Startup](Pintrs/Startup.lean) reads the Rust initialization path and
tracks both embedded definition files as parameters. It proves the order
of import expansion, prefix indexing, dimensions, unit resolution,
kilogram promotion and aliases. [DependencyPass](Pintrs/DependencyPass.lean)
proves that an unsuccessful registration leaves the registry intact.
Each continuing pass retries precisely the previous failures in order,
with strictly fewer pending declarations. The final state is a fixed
point. Every remaining declaration fails in that state, including
unresolved cycles. The old 20-pass limit left the first entry in a reverse
chain of 33 declarations undefined. The bound is now the initial number
of declarations. The loop still stops as soon as it finishes or stalls.

[Kilogram](Pintrs/Kilogram.lean) proves that a gram exponent $p$ becomes
the kilogram exponent in a valid root map without a prior kilogram entry.
For positive prefix factor $k$, the new factor $f'$ satisfies
$f' k^p = f$. Promotion updates entries in place and preserves display
order. [PrefixSelection](Pintrs/PrefixSelection.lean) decodes the SI
table's finite binary64 constants as exact rationals and proves strict
ordering and positivity. When the search returns a prefix, it is the
largest eligible factor giving a magnitude in $[1,1000)$.

[Settings](Pintrs/Settings.lean) connects the extracted PyO3 constructor
to Python's lazy configuration. Configuration, initialization status and
active contexts now live on the wrapper. Previously a new object could
inherit values from a dead wrapper whose Python ID had been reused.
The first numeric call also skipped constructor options until a property
was read. The theorem covers arbitrary constructor option maps. With
NumPy available, `force_ndarray=True` sends an ordinary numeric scalar
to the array constructor on its first call.

[ContextSafety](Pintrs/ContextSafety.lean) verifies `ActiveContexts.enable`
and the generator implementing its context manager. A successful batch
keeps the previous order and appends each new context once, even through
aliases. An unknown name after any valid prefix raises a key error and
leaves the old list intact. The old code could leave spectroscopy enabled
after the request failed. Validation now uses a temporary list. Scoped
activation saves the original reference and restores it on normal and
exceptional exits, assuming ordinary local-variable and attribute access
and no mutation of the saved list through another alias.
`public_rejection` follows `_ureg_enable_contexts` through failure of
the inner method. The failed batch cannot publish a different registry
on the thread. `thread_local` follows `_ureg_context` through entry,
suspension and finalization. It assumes that lookup and manager
operations leave the thread-local binding alone, that a failed store
leaves it intact, and that restoring a previously saved binding succeeds.

## How expressions reach quantities and definitions

[Grouping](Pintrs/Grouping.lean) proves that the Rust delimiter check
accepts exactly balanced strings. [GroupingAPI](Pintrs/GroupingAPI.lean)
follows an unbalanced target through a coherent cache, PyO3 and Python
exception handling. [Loading](Pintrs/Loading.lean) proves that the error
leaves the registry unchanged for a derived relation. Previously, expressions
such as `m/(s` could silently resolve to metres per second.

[Lexing](Pintrs/Lexing.lean) and [Precedence](Pintrs/Precedence.lean)
prove evaluation for valid derivations of numeric expressions with
sufficient recursion depth. Each scanner and operator loop has a finite
execution witness. Arithmetic uses exact reals. Decimal parsing is a
parameter, including for the decimal expansion substituted for π.
The theorem assumes nonzero divisors and positive power bases. It makes
no claim about floating-point rounding or rejection of every invalid input.

[PrefixText](Pintrs/PrefixText.lean) connects evaluation to prefix
registration and the rebuilt prefix order. [UnitText](Pintrs/UnitText.lean)
covers symbols and aliases on either side of the attribute separator,
the distinction between `[]` and a base dimension, and the last valid
value of each numeric field. A malformed numeric field fails the whole
declaration. [DefinitionFile](Pintrs/DefinitionFile.lean) characterizes
the output of `parse_definitions` on arbitrary line sequences, including
comments, directives and skipped system blocks.
[DefinitionAPI](Pintrs/DefinitionAPI.lean) follows Python's `_ureg_define`
into PyO3. Strict definition stops at the first error and retains earlier
registrations. Bulk loading skips invalid entries. Previously a malformed
prefix or numeric attribute could silently disappear in strict mode.

[UnitLexing](Pintrs/UnitLexing.lean) and [ScannerTotal](Pintrs/ScannerTotal.lean)
prove termination for every finite character list and characterize
success and failure. A malformed numeric literal such as `1e` in
`1e * meter` or `meter**1e` now raises `DefinitionSyntaxError`. Previously
the scanner could discard the number and effectively use one. The
grouping and scanner proofs also cover failed conversions through a
coherent cache. The scanner can produce a token stream outside the
grammar of the evaluation theorem.

### Why there are two Rust evaluators

For `hour / meter`, a quantity retains the named units with exponents
$1$ and $-1$. A definition needs a factor of $3600$, the root units
second and metre, and time divided by length. A numeric multiplier
contributes to the definition's factor. In a unit argument the numeric
coefficient must cancel to one. For example, `(2 * hour) / 2` names an
hour, but `2 * hour` as a unit argument raises `DefinitionSyntaxError`.
The original evaluator silently discarded the two. A quantity string
such as `"2 hour"` still supplies a magnitude. A dimension reference such
as `[time]` also has a special meaning in a definition. The evaluators
share the scanner, delimiter checks, power reader, numeric arithmetic
and group boundary search. Keeping separate accumulators lets quantity
parsing avoid computing expanded units, dimensions and physical scale.

[Evaluation](Pintrs/Evaluation.lean) extracts both loops, including the
shared helpers. [ProductEvaluation](Pintrs/ProductEvaluation.lean) gives
one mathematical meaning to each nonempty product of numbers, resolved
names and parenthesized subexpressions with explicit multiplication or
division and optional numeric powers. For any sufficient nesting depth,
`evaluate` proves that both runs succeed and compute the corresponding
exponents, numeric coefficient and physical scale. Both lookups follow
from the same direct entry or the first eligible prefix in registry order.
The statement quantifies over every key and allows cancellation.
It requires valid resolved containers, positive
unit factors, nonzero divisors and positive power bases except at power
one. It excludes implicit products, bare dimension references and
special empty inputs.

[ExpressionAPI](Pintrs/ExpressionAPI.lean) connects this result to text.
`parse_both` uses the same case-sensitive registry and decimal parser
on both paths. `define` proves registration of a fresh derived unit with
or without attributes, including the computed scale, roots, dimensions
and explicit spellings. `reject_scale` proves that a coefficient different
from one causes a unit argument to fail without changing the cache or
quantity, while a definition retains its physical scale. `reject_construction`
covers `Unit`, `parse_units` and numeric `Quantity`. `physical` proves
conservation by `Quantity.to`, `m_as` and `ito` when the coefficient is one
and the expected named exponents denote a valid compatible scale.
The expected container can list the names in any order. Neither theorem
assumes a successful parse of the unit expression. `Valid.unique` proves
that all valid derivations for the same text and table have identical
coefficients, scales and exponent maps, even at different depths.
The runtime compares the computed binary64 coefficient with one exactly.
Rounding can therefore change acceptance at this boundary.

## Why the microsecond regression escaped the conversion proof

The conversion theorem starts with two resolved units. The original registry
created an alias for the plural of `μ` (micron), so direct lookup of `μs`
found length before trying the micro prefix on seconds. The arithmetic for a
resolved length could be correct while the original text had been misread.

[Registration](Pintrs/Registration.lean) reads `add_prefix`, `register_name`
and `register_unit`. Every explicit name, symbol and alias maps to the
registered key. Generating a plural preserves a pre-existing mapping, and
an already registered prefix receives no implicit plural. A fresh ordinary
plural still maps to the new key. The proofs follow all iterations over
aliases, including the empty list.

[Loading](Pintrs/Loading.lean) reads `try_add_unit` and
`rebuild_sorted_prefixes`. The latter collects exactly the nonempty names,
symbols and aliases with their factors and sorts by descending UTF-8 byte
length. `PrefixOrder.derived_keeps_resolution` connects successful derived-unit
registration to the lookup in [Resolution](Pintrs/Resolution.lean).
For any registered prefix `p` with consistent scale, resolution of `p` followed
by `s` gives the scaled root units and dimensionality of seconds. This requires
a current prefix index, a registered `s`, no existing direct definition of
the combined spelling, and a declaration that does not explicitly redefine
either spelling or replace the seconds entry. The result uses exact real
scales. The prefix must already exist when the alias is registered.
The tests also exercise the compiled registry with the shipped definitions.
The production change centralizes inferred plurals in `register_name` so
canonical names and aliases use the same rule. It adds a prefix lookup
during registration and leaves the conversion path unchanged.

## What Lean checks

| Module | Main results |
| --- | --- |
| [Identity](Pintrs/Identity.lean) | For unique keys, `same_iff_perm` characterizes equality independently of insertion order. `Identity.equal_hash` proves equal containers feed identical keys and exponent words to a hasher starting in the same state. |
| [Units](Pintrs/Units.lean) | Multiplication adds exponents, division subtracts them, and raising to a power scales them. Zero exponents disappear, a unit divided by itself cancels, and `display_power_exact` recovers the absolute exponent when an omitted power means one. |
| [Dimensions](Pintrs/Dimensions.lean) | `Cache.populate_correct` proves that filling a coherent cache preserves its other entries and failed lookups leave it unchanged. `dimensions` and `root_units` compute weighted sums of exponents. `root_factor` computes the product of scale factors raised to their exponents. `conversion_factor` checks the single-unit shortcut and the general case. |
| [Registry](Pintrs/Registry.lean) | `reject_incompatible` gives dimension errors priority. `reject_ambiguous` rules out products and powers containing a misplaced offset or logarithmic unit. `convert_physical` and `round_trip` prove conservation and reversal for valid compatible scales. |
| [Conversion](Pintrs/Conversion.lean) and [Complex](Pintrs/Complex.lean) | `viaRoot_physical` and `complex_viaRoot` cover all pairs of scales. `unwrapped_phase` proves preservation of the full angle under logarithmic changes of reference. `array_eq_map` relates the native real array paths to scalar evaluation. |
| [Bindings](Pintrs/Bindings.lean) | `scalar_physical` connects `to`, `m_as` and `ito`. `atomic` proves that errors leave the scalar magnitude, units and registry unchanged. The two `base_physical` theorems check conversion to root units. `Native.array_physical`, `real_array_physical` and `complex_array_physical` prove the elementwise results for arbitrary finite input sequences. |
| [Constructors](Pintrs/Constructors.lean) and [Catalog](Pintrs/Catalog.lean) | Numeric construction, recovery of magnitudes and exponents through tuple serialization with a fresh registry, exact membership of compatible unit lists, symbol lookup and coherent dimension labels. |
| [UnitProducts](Pintrs/UnitProducts.lean) | Unit multiplication combines exponents. Numeric scaling rejects offset and logarithmic units and otherwise preserves the registry. |
| [Containers](Pintrs/Containers.lean) and [UnitAPI](Pintrs/UnitAPI.lean) | Normalization, singleton construction, renaming, dimension queries, unit algebra and the contract between equality and hashing. |
| [Definitions](Pintrs/Definitions.lean), [Resolution](Pintrs/Resolution.lean) and [ExpressionCache](Pintrs/ExpressionCache.lean) | Complete consumption of tokenized expressions, required closing parentheses, recursive powers, direct lookup precedence, first matching prefix, cache transparency and invalidation. |
| [Public](Pintrs/Public.lean), [Systems](Pintrs/Systems.lean) and [Preferences](Pintrs/Preferences.lean) | Registry conversion, compatibility queries, system rules, first compatible preferred unit, base fallback and in-place updates. |
| [Scalar](Pintrs/Scalar.lean), [Addition](Pintrs/Addition.lean) and [Division](Pintrs/Division.lean) | Dimensionless casts, offset and delta rules, multiplicative guards, powers, the floor quotient and remainder for nonzero divisors, and agreement with reflected operations. |
| [QuantityKeys](Pintrs/QuantityKeys.lean) and [Levels](Pintrs/Levels.lean) | Compatible quantity ordering agrees with equality. Equal quantities hash equally. Ordering against bare numbers uses the reference magnitude for dimensionless quantities. Relative logarithmic levels and referenced powers have different keys. |
| [Arrays](Pintrs/Arrays.lean) and [ArrayAPI](Pintrs/ArrayAPI.lean) | A fallible unit lookup happens before the first in-place assignment. Real and complex paths cover element order, shape and routing to native conversion under the stated dtype assumptions. |
| [Pandas](Pintrs/Pandas.lean) | Real column conversion agrees with the NumPy wrapper and preserves every physical value. Reindexing converts a quantity fill to the column units, preserves the dtype and inserts it at every missing index. Failed conversion propagates. The pandas indexing contract rejects indices below $-1$ in fill mode. |
| [Assignment](Pintrs/Assignment.lean) | Conversion before indexed assignment. Native scalar and vector writes preserve physical values. Bare inputs for dimensionless targets denote base ratios. The Python path delegates nonlinear changes of units to the same conversion used by `m_as`. The theorem observes the write handed to NumPy, before indexing, broadcasting and casting. |
| [NativeOps](Pintrs/NativeOps.lean) and [Operators](Pintrs/Operators.lean) | One-dimensional addition, subtraction, singleton broadcasting, division, reductions, reflected calls and Python fallback. The fast router models lists and tuples in its `.other` case. |
| [Entrypoints](Pintrs/Entrypoints.lean) | Calling a registry without extra keywords follows the preprocessed expression parser. Empty Python format specifications call native string rendering. Nonempty specifications dispatch to the Python formatters. |
| [NumberText](Pintrs/NumberText.lean) and [ParseAPI](Pintrs/ParseAPI.lean) | Python applies any finite sequence of pure preprocessors in order. The Rust scanner consumes a signed scientific exponent when digits follow. It preserves an adjacent unit starting with `e` or `E` when they do not. Successful numeric and unit parsing then produce the expected public reading. |
| [Rendering](Pintrs/Rendering.lean) and [DisplayAPI](Pintrs/DisplayAPI.lean) | Every negative power contributes a separate division in the dimensionality string, canonical name or symbol form. Scalar, array, unit and registry dimensionality agree given a coherent cache and successful resolution. |
| [Compact](Pintrs/Compact.lean) | Even an arbitrary suggested name must parse and convert successfully before it can replace the input. Offset and logarithmic scales skip prefix selection. The result preserves the physical value on valid domains. An explicit target is converted first. |
| [Objects](Pintrs/Objects.lean) and [Calls](Pintrs/Calls.lean) | Registry wrapper lookup, cloning, array construction, arguments returned to pickle, sorted registry iteration, absolute and relative measurement errors, and the seconds passed to `datetime.timedelta`. |
| [Views](Pintrs/Views.lean) and [Iteration](Pintrs/Iteration.lean) | Scalar indexing and vector slicing retain units and registry. Reshaping forwards the NumPy result, unit string and registry to Python. Iteration reads indices in order and propagates the first failed read, extraction or boxing operation. |
| [Contexts](Pintrs/Contexts.lean) | Spectroscopy paths agree. Temperature and energy, and amount and count, are inverse pairs with positive constants. The first active context returning a result takes priority. |

## Regression evidence

The [native suite](../tests/native/) contains 2,071 individually named
cases. The count includes parameter combinations.

| Group | Cases | Checks |
| --- | ---: | --- |
| Original inline tests and focused regressions | 61 | 13 original tests and 48 cases for parsers, maps, conversions, bindings and arrays |
| [Conversions](../tests/native/conversions.rs) | 1,461 | 1,208 compatible pairs against independent scales and 253 incompatible pairs, both directions |
| [Prefixes](../tests/native/prefixes.rs) | 232 | 24 decimal prefixes across nine units and eight binary prefixes across two units, including reciprocals and squares |
| [Python operators](../tests/native/operators.rs) | 219 | 13 groups across 16 scales through PyO3, plus 11 targeted protocol and failure cases |
| [Array operators](../tests/native/array_ops.rs) | 98 | Eight groups across 12 scales, plus fallback and error checks using NumPy |

The [public regressions](../tests/test_conversion_invariants.py) use the
installed extension. Each parameter combination counts as one case.

| Python 3.13 environment | Original `6e91920` | Updated sources |
| --- | ---: | ---: |
| Native Rust tests before the startup regression | 2,001 passed, 69 failed | 2,070 passed |
| Additional reverse-chain startup regression | 1 failed | 1 passed |
| Public conversion and array regressions | 32 passed, 196 failed | 228 passed |
| [Measurement regressions](../tests/test_measurement_invariants.py) | 4 passed, 18 failed | 22 passed |
| [Additional pandas regressions](../tests/test_pandas.py) | 1 passed, 4 failed | 5 passed |

The original Rust sources used the same tests and Cargo linking configuration,
omitting assertions on two internal methods absent from that revision
(`reference_value` and `apply_complex`). Twelve failures involved the missing
`_convert_complex_array` Python method. The remaining 57 also reproduced
with those twelve tests excluded. The baseline Python extension was built
from the original checkout. The startup failure was reproduced by adding
the reverse chain to a copy of the bundled definitions and calling the
original public constructor. The permanent test injects the same chain
through the extracted initialization helper and includes a cycle.
The updated full Python suite passed 2,587 tests with the optional
dependencies installed. The denominator cases also reproduced a failure
in an intermediate revision after the Rust formatter started emitting
repeated division signs. The original formatter used a different layout.

For native line coverage, install `rustup component add llvm-tools-preview`
and run `bash tests/native/coverage.sh` from the repository root with the
test environment active. LLVM recorded 1,753 of 3,267 production lines
(53.66%) with the first 60 cases and 3,015 of 3,270 (92.20%) after expansion
and the registration fix. This counts instrumented lines in `src/*.rs` before
the trailing test modules. It excludes Python tests and says nothing about
the fraction of behavior proved in Lean.

In a clean copy, reversing the prefix guard or prefix sort order, changing the
exponent test,
replacing denominator division with multiplication, returning the old
magnitude after compaction, or skipping iteration broke the corresponding
Lean proofs. The bridge checks also detected a changed exception class,
a changed Python handler and an early array write. Reversing the
coefficient sign, multiplying by a denominator group's scale, dropping
invalid lines or skipping the Python call to the original definition
method each breaks the corresponding proof. Lean also detects a reversed
coefficient check and multiplication by a denominator group's numeric
coefficient. Reversing the context duplicate check, forcing a pandas
fill into metres and dropping a positional argument to the conversion
factor lookup each failed its respective proof in a temporary copy.
The newer proofs rejected swapping the source and destination of a
ufunc conversion, omitting conversion on a pandas assignment, using total
size for an axis reduction and using the wrong operand in the product
uncertainty formula. Subtracting the conversion offset instead of adding it
also broke the generic conservation theorem. Hashing the input magnitude
and unit directly broke the equality and hash theorem.

The measurement implementation scales differences directly on linear and
affine paths. This avoids subtracting two nearly equal readings or
dividing by a zero central value. Nonlinear interval conversion still
uses both endpoints. Numeric context results use the registry's root
unit lookup in place of a fixed list of dimension strings. Array products
share one exponent calculation across the Python and native array
interfaces. Only explicit masks require counting selected factors.

The batch context change copies the current active list once per enable
operation. The scalar constructor consults the registry's configuration
before dispatch, including on the first call. The former lookup by object
ID was cheaper in some local measurements, but could silently select the
wrong configuration. The new implementation trades that shortcut for
correctness and releases the registry settings with the wrapper.

The shared conversion plan lets scalar and vector proofs use one scale
classification and one conservation theorem. Extracting the registry's
reference magnitude for comparisons also avoids building a temporary map
of root units. The Rust scanner now borrows slices of the input instead
of collecting a vector of characters. Canonical and compact units share
one formatter with dimensionality. Compaction checks proposed names through
registry parsing and conversion. This extra lookup prevents double prefixes
and handles collisions with direct definitions. Comparing different units now requires a reference value
for both operands. In one local microbenchmark, comparing one metre with
100 centimetres took 0.74 µs, up from 0.57 µs. Hashing the metre quantity
took 0.13 µs, down from 0.50 µs. Timings depend on the machine and workload.

## Arithmetic and assumptions

For a reading $x$, the reference magnitude $P(x)$ is $fx$ on a linear
scale, $fx+o$ on an affine scale and $f b^{x/m}$ on a logarithmic scale.
For a conversion from $s$ to $d$ returning $y$, Lean proves
$P_d(y)=P_s(x)$. The real scale functions are injective on the stated
domains, which gives the round trip. A single prepared conversion works for
every admissible element of a batch.

* Container equality and hashing use raw 64-bit exponent words, including
  distinct NaN payloads. The sorting contract uses lexicographic key order.
* Unit algebra, dimensionality, factors and real conversions use exact
  real arithmetic, with Mathlib's real power and logarithm. Physical factors
  for fractional powers are positive. Linear and affine scales require a
  nonzero factor. Logarithmic scales require a positive factor and base,
  a base different from one, and a nonzero multiplier. A real logarithmic
  destination requires a positive reference magnitude.
* Complex conversion uses exact complex arithmetic. Conversion to a log
  scale requires a nonzero reference. Linear and affine inputs use the
  principal logarithm. A direct change between log scales keeps the phase
  unwrapped. The complex theorem states conservation, since the exponential
  is periodic and a general complex round trip need not recover the input.
* Division uses real floor and truncation with nonzero divisor. Signed
  zero, IEEE rounding, overflow, NaNs in physical arithmetic, accuracy
  of transcendental functions and loss of precision in Python argument
  extraction are outside these results. Python integer comparisons beyond
  binary64 precision are covered by a runtime regression.
* Rust scalar comparison keys use a common reference for different units and sort
  compound factors by name. Within one registry, identical units compare
  their readings directly. Equality uses exact comparison of the computed
  values. A rounded conversion may fail equality. Use numerical tolerances
  when appropriate and avoid mutating a quantity stored as a dictionary key.

## Trust boundary

The parser front ends, lowering, representation of types, standard library
contracts and mappings from Python objects to Rust arguments are trusted.
The results assume a coherent registry snapshot, valid resolved entries
and successful locks and allocation. Base conversion assumes a root
expression of the same dimension and linear scale one. Lower-level
conversion results take parsing as a premise. The text theorem above
discharges it on the supported grammar. It assumes the conversion
registry describes the named units in the expected container. These
theorems do not verify every bundled definition or the full grammar.

The scanner models character lists. It consumes only ASCII numeric syntax,
so the byte length of a multibyte suffix cancels when finding the prefix.
Whitespace trimming, decimal parsing and decimal printing use library
contracts. The rendering theorem concerns the placement and sign of factors.
Full string round trips also require unambiguous unit names, valid numeric
spellings and successful parsing. The registration proofs
assume a dimension name for base declarations. The Python alias handler
uses a callback contract. A failed derived declaration leaves the registry
unchanged at the point where it was attempted.

Context lookup and dynamic calls use explicit contracts. The context
formula proofs assume positive constants and the indicated input units.
They do not certify every registered callback or dynamically replaced
method. The NumPy model observes ordered logical elements and specified
library operations. Arbitrary strides, object dtypes, third-party protocols,
general Python formatting, pickle reconstruction, and Matplotlib
integration remain outside the value proofs. The pandas model assumes
one-dimensional real columns, compatible meanings for the requested
unit in both registries, and the indexing behavior of
`pandas.api.extensions.take`. It treats missing entries separately from
real numbers. Primitive operators, truth tests, unpacking, closure
execution, imports and the effects of foreign functions are explicit
contracts. The bridge does not verify procedural macro expansion,
the generated C ABI, reference counting, the GIL, aliasing through buffers
or concurrent registry mutation.
