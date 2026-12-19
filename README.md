# pintrs

If you like [`pint`](https://pint.readthedocs.io/) but wish it were faster, `pintrs` is for you. Same API, same workflow, but with the heavy lifting done in Rust.

## Installation

Version 0.5.0 requires Python 3.11 or later. For Python 3.9 or 3.10, use `pintrs<0.5`.

```bash
pip install pintrs
```

## Migration

`pintrs` is designed as a drop-in replacement. Swap your dependency, update your imports, and you're done.

```diff
- pint
+ pintrs
```

```diff
- from pint import UnitRegistry
+ from pintrs import UnitRegistry

ureg = UnitRegistry()
distance = 5 * ureg.kilometer
time = 2 * ureg.hour
speed = (distance / time).to("m/s")
```

## Unit expressions and definitions

Use `ureg.Quantity("2 hour")` for a reading or
`ureg.define("double_hour = 2 * hour")` for a new unit.
A unit argument such as the target of `.to(...)` must have a numeric
coefficient of one. For example, `(2 * hour) / 2` is valid.
`ureg.Quantity(1, "2 * hour")` raises `DefinitionSyntaxError`.

For new definitions, `ureg.define(...)` stops at the first malformed
numeric field or failed unit registration and keeps earlier registrations.
`ureg.load_definitions(...)` skips those failures.

## How much faster?

Measured on 2026-12-19 with the pintrs 0.5.0 release wheel, Pint 0.26.1,
NumPy 2.4.3 and Python 3.13.5 on an Intel Core i5-12600K (Linux x86_64).
Both libraries ran on the same performance core. Each time is the best of
five runs of 10,000 operations, excluding registry construction and array
setup. Speedups use unrounded timings. Results vary by machine and dependency
versions. Run `python examples/benchmark.py` to reproduce the comparison.
On this machine the command was `taskset -c 4 python examples/benchmark.py`.

**Scalar operations:**

| Operation | pintrs | pint | Speedup |
|---|--:|--:|--:|
| Quantity from string (`"9.81 m/s**2"`) | 0.73 us | 91.67 us | **125.3x** |
| Conversion (km → m) | 0.54 us | 14.66 us | **27.3x** |
| Multiply by scalar | 0.50 us | 8.17 us | **16.3x** |
| Quantity creation | 0.67 us | 7.62 us | **11.4x** |
| To base units | 0.26 us | 11.82 us | **46.1x** |
| Addition (same units) | 1.16 us | 9.62 us | **8.3x** |
| Multiply quantities | 1.23 us | 9.79 us | **8.0x** |
| Parse units (`"kg * m / s ** 2"`) | 0.57 us | 3.37 us | **5.9x** |

**NumPy arrays (1000 float64 elements, created with `ureg.Quantity`):**

| Operation | pintrs | pint | Speedup |
|---|--:|--:|--:|
| Conversion (m → km) | 1.95 us | 10.32 us | **5.3x** |
| Sum | 2.03 us | 22.67 us | **11.2x** |
| Create | 2.29 us | 8.00 us | **3.5x** |
| Multiply by scalar | 2.19 us | 12.31 us | **5.6x** |
| Addition | 1.73 us | 6.67 us | **3.9x** |
| Temperature conversion (°C → K) | 1.77 us | 17.29 us | **9.7x** |
| Logarithmic conversion (dBm → W) | 15.51 us | 27.56 us | **1.8x** |

## Verification

The [Lean proofs](lean/README.md) read Rust and Python source, including
the PyO3 calls behind quantity construction and conversion. They cover
unit algebra, conservation of physical values, comparison and hashing,
and failures during in-place conversion. They also cover registry startup,
context rollback after an unknown name, and unit conversion for pandas
columns and fill values. Further results cover generic numeric types,
measurement uncertainty, and unit exponents for masked products.
The [source inventory](lean/inventory.md) links every production function
to its proof modules. Coverage ranges from constraints on returns and
writes to conservation theorems under exact arithmetic. The [native Rust tests](tests/native/)
include PyO3 and NumPy paths. The [Python regressions](tests/test_conversion_invariants.py)
exercise the compiled extension through the public API.

## Something not working?

If you hit a compatibility issue or something behaves differently from `pint`, please [open an issue](https://github.com/BioDisCo/pintrs/issues). Migration should be painless, and if it isn't, we want to know about it.
