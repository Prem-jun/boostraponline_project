# Full SPC Benchmark Results: AI4I 2020 Dataset

Chunk size 100, chunk alarm threshold C = 5, 6 in-control of 100 chunks.

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Conventional Bootstrap (B=200) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|
| **Overall Coverage Rate (%)** | 69.69 | 58.37 | 99.24 | 99.07 | 99.82 | Marginal, in-sample against final limits. Not comparable across methods -- EWMA scores its own smoothed statistic, not raw values. |
| **Joint Coverage (%)** | 11.51 | 0.63 | 97.26 | 96.74 | 99.20 | Inside the limits on ALL D dimensions at once -- what Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D. |
| **Mean Interval Width** | 337.30 | 112.43 | 282.45 | 283.00 | 306.02 | Averaged over dimensions, in the data's own units. The necessary companion to coverage: unbounded limits cover everything. |
| **Detection Rate (%)** | 97.87 | 100.00 | 23.40 | 36.17 | 5.32 | Share of fault chunks alarmed. ARL1 alone cannot separate "slow but thorough" from "fast on the few it catches". |
| **Chunk-level FAR (%)** | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | Over 6 in-control chunks only. |
| **ARL0 (In-Control Run Length)** | 0.00 | 0.00 | 6.00 | 6.00 | 6.00 | Right-censored at the observation window when no false alarm occurs. |
| **ARL1 (Detection Delay)** | 1.02 | 1.00 | 2.59 | 1.68 | 11.40 | NaN when nothing was ever detected. Not ARL0-matched across methods. |
| **State values retained** | 10 | 15 | 50000 | 2050000 | 433 | Axis A: numeric values retained, excluding config constants and evaluation bookkeeping. Implementation-independent. Says nothing about latency. |
| **State KB (count x 8 B)** | 0.08 | 0.12 | 390.62 | 16015.62 | 3.38 | Axis B: axis A at float64 width -- what a C implementation would hold, without CPython overhead. Derived, not measured. |
| **Latency median (ms/chunk)** | 0.0117 | 0.2918 | 0.9242 | 84.9343 | 1.2998 | The reproducible statistic -- CV 2.6% across sessions, where the mean swings 15.5% within one. |
| **Latency mean (ms/chunk)** | 0.0142 | 0.2927 | 0.9334 | 84.5962 | 85.9041 | Right-skewed, so the mean sits far above the typical chunk. Read beside the median. |
| **Latency p95 (ms/chunk)** | 0.0234 | 0.3012 | 1.5626 | 156.5219 | 401.1796 | Driven by chunks that expand a boundary and refit distributions. |
| **Latency max (ms/chunk)** | 0.0738 | 0.3161 | 1.7448 | 169.7189 | 928.8635 | Worst case observed. Real-time feasibility sizes against this, not the mean. |
