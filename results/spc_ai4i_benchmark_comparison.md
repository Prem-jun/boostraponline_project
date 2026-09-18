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
| **Latency median (ms/chunk)** | 0.0127 | 0.2626 | 0.9341 | 84.0262 | 1.3913 | The reproducible statistic -- CV 2.6% across sessions, where the mean swings 15.5% within one. |
| **Latency mean (ms/chunk)** | 0.0154 | 0.2648 | 1.0841 | 84.3280 | 88.7023 | Right-skewed, so the mean sits far above the typical chunk. Read beside the median. |
| **Latency p95 (ms/chunk)** | 0.0255 | 0.2803 | 1.9878 | 159.7808 | 403.1070 | Driven by chunks that expand a boundary and refit distributions. |
| **Latency max (ms/chunk)** | 0.0796 | 0.3373 | 8.1239 | 169.2955 | 890.5042 | Worst case observed. Real-time feasibility sizes against this, not the mean. |
