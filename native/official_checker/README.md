# Native official-metric compatibility checker

This standalone checker is approved for the owner's local Squares merge tooling,
with an explicit --python fallback to the unchanged official Python metric.
It is not wired into FamilyForge workers, Squares CI, publication or admission
checks. This branch changes none of those gates and includes no packing inputs,
layouts, credentials or copied official Python metric.

The Python official remains the source of truth. Six full dataset/mode byte
comparisons and deterministic differential fuzzing provide finite evidence,
not a proof of equivalence for every adversarial rounding input.

## Build

Requires a C++17 compiler, OpenMP, MPFR and GMP development headers/libraries.
The binary wire format currently requires a little-endian IEEE-754 host.
For example, install g++, libmpfr-dev and libgmp-dev using your package manager.

    make
    python3 -m unittest -v test_native.py

The default tests cover the native wire protocol, invalid/truncated envelopes,
thread determinism, and generated synthetic geometry. To run all 916
differential cases, supply the unchanged official metric yourself.

    OFFICIAL_METRIC=/path/to/unchanged/_official_metric.py make test

Use the reference environment for differential evidence, Python 3.12.2,
mpmath 1.4.1, pandas 3.1.0 and numpy 2.5.4. Unicode tables were generated with
that Python runtime. gen_unicode.py regenerates them explicitly and is not
run implicitly during builds.

## Compatibility adapter

native_backend.py contains the binary transport and local backend selection.
evaluate_many(tasks, metric, threads) returns the original per-group tuple
schema. --python selects the supplied metric implementation, not an
approximation. A native build or process failure raises; there is no silent
successful certification or automatic result substitution. No backend cache
is written by this adapter. Existing local signatures and report serializers
remain owned by the calling merge tools.

driver.py is an optional whole-file pandas input/report adapter. Supply
_official_metric.py and the existing public-format structure checker as
format_check.py on PYTHONPATH; neither is bundled or modified here.

    PYTHONPATH=/path/to/reference-modules python3 driver.py input.csv --mode literal --backend native --output native.json
    PYTHONPATH=/path/to/reference-modules python3 driver.py input.csv --mode literal --backend python --output python.json
    cmp native.json python.json
    cmp native.details.csv python.details.csv

Repeat with --mode pandas on the actual whole CSV. The shared pandas parser,
format adapter, Python summation and JSON/CSV serializer deliberately remain
Python. Native geometry does not pretend to reimplement pandas inference.

## Numerics and limits

The C++ geometry uses deterministic group-order output, OpenMP group
parallelism, 203-bit MPFR measurement, the float broadphase/SAT policy and
outward-rounded interval escalation at 169/336/668/1664 bits. Fast-math and
floating-point contraction are disabled. Raw doubles cross the binary wire
without decimal conversion. L output uses exact rational half-even rounding
to 50 fractional digits.

MPFR transcendental functions are not mpmath's integer algorithms.
Matching precision/directed rounding and finite tests cannot establish universal
equivalence. Unsupported envelopes fail closed. Treat this as local trusted
tooling, not a hardened sandbox for arbitrary hostile processes or unbounded
inputs. Run externally supplied data under resource limits.

verification.json and RESULTS.md contain sanitized hashes, counters and
measurements only. No input CSVs, full coordinate-bearing reports, caches,
local paths or secrets are published.
