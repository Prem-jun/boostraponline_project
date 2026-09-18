# Full SPC Benchmark Results: AI4I 2020 Dataset

Chunk size 100, chunk alarm threshold C = 5, 6 in-control of 100 chunks.

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Conventional Bootstrap (B=200) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|
| **Overall Coverage Rate (%)** | 69.69 | 58.37 | 98.82 | 98.03 | 99.82 | Marginal, in-sample against final limits. Not comparable across methods -- EWMA scores its own smoothed statistic, not raw values. |
| **Sample-level FAR (%)** | 30.31 | 41.63 | 1.18 | 1.97 | 0.18 | 100 - coverage, same caveat. |
| **Chunk-level FAR (%)** | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | Over 6 in-control chunks only. |
| **ARL0 (In-Control Run Length)** | 0.00 | 0.00 | 6.00 | 6.00 | 6.00 | Right-censored at the observation window when no false alarm occurs. |
| **ARL1 (Detection Delay)** | 1.02 | 1.00 | 2.59 | 1.68 | 11.40 | NaN when nothing was ever detected. Not ARL0-matched across methods. |
| **State values retained** | 10 | 15 | 50000 | 2050000 | 433 | Axis A: numeric values retained, excluding config constants and evaluation bookkeeping. Implementation-independent. Says nothing about latency. |
| **State KB (count x 8 B)** | 0.08 | 0.12 | 390.62 | 16015.62 | 3.38 | Axis B: axis A at float64 width -- what a C implementation would hold, without CPython overhead. Derived, not measured. |
| **Peak Memory Footprint (KB)** | 0.23 | 0.45 | 413.78 | 16038.78 | 0.52 | DEPRECATED. sys.getsizeof does not recurse and sizes a different thing per method -- see results/AI4I_BENCHMARK_FINDINGS.md sec.1. |
| **Avg Latency per Chunk (ms)** | 0.0143 | 0.2732 | 2.8486 | 88.9690 | 97.9556 | Mean; the per-chunk cost is right-skewed, see results/latency_profile.csv. |
