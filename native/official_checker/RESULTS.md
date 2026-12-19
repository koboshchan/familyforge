# Completed byte-parity evidence, December 18, 2026

All six dataset/mode combinations passed independent cmp of complete raw JSON reports and details CSVs. Main, round7 and round4 each contain 1,000 groups and were tested in both literal and actual full-file pandas modes. All 916 deterministic fuzz cases also matched raw bytes. The official metric is byte-identical to the original; no CI or admission gate was changed.

## Measured timings

Fresh uncached official main literal geometry: 254.846 s. Current native geometry: 14.272 s, a 17.86x observed speedup.
Including measured parsing: official 257.918 s versus native 17.227 s, 14.97x.
These are sequential local measurements, not controlled concurrent A/B runs. Other official reference paths reused already evaluated group signatures and are not full-runtime benchmarks. Native uses three threads; official uses four worker processes.

* main-literal: native geometry 14.272 s; including parsing 17.227 s.
* main-pandas: native geometry 13.159 s; including parsing 17.147 s.
* round7-literal: native geometry 12.191 s; including parsing 13.585 s.
* round7-pandas: native geometry 12.278 s; including parsing 15.949 s.
* round4-literal: native geometry 13.429 s; including parsing 14.935 s.
* round4-pandas: native geometry 12.533 s; including parsing 15.470 s.

## Evidence and limits

Only sanitized report/detail hashes, timings and counters are published in
verification.json. Full inputs, reports and local caches are not included.
The official Python source was byte-identical before and after local integration.
No Squares CI or publication check was changed.

Finite byte-parity testing does not prove universal equivalence, especially for
adversarial transcendental rounding. This is approved for the owner's local
merge tooling with an explicit Python fallback, not a replacement repository
admission gate.

Native binary SHA256: 15053434c192f0a4d50134e80d3e52c3b1b59f6b009f01fc1f712df62e5ed040
Native source SHA256: 0f9ee53387491d55acee979f0196e1f9bdf5460e4c3827be311623962ba6038b
