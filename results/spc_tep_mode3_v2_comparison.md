# Full SPC Benchmark Results: Tennessee Eastman Process -- Mode 3 (90/10 G:H, base rate)

Chunk size 599, chunk alarm threshold C = 30, 100 in-control of 2899 chunks. Seed 99.

Every metric is reported under both scoring protocols, in separate tables. A reader should hold to one of them: in-sample does not flatter uniformly -- it favours the proposed method on coverage and width and penalises it on detection and ARL1, so mixing rows produces a table that is wrong in its favour on every line. See results/AI4I_BENCHMARK_FINDINGS.md sec.0 for the definitions.

## Table 1 -- one-step-ahead

Each chunk judged against the limits in force **before it arrived**, which is what a deployed chart does. Excludes the first chunk. **These are the figures to quote.**

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Sliding-Window Percentile (W=2000) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|
| **Coverage (%)** | 97.65 | 95.59 | 97.50 | 99.96 | Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others. |
| **Joint Coverage (%)** | 65.39 | 45.80 | 62.74 | 98.98 | Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides. |
| **Width ratio vs in-control** | 1.389 | 0.463 | 2.017 | 12.360 | Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything. |
| **Detection Rate (%)** | 57.98 | 99.89 | 50.14 | 1.39 | Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row. |
| **Chunk-level FAR (%)** | 0.00 | 100.00 | 0.00 | 0.00 | Over 100 in-control chunks only, so it carries little weight on this dataset. |
| **ARL0** | 100.00 | 0.00 | 100.00 | 100.00 | Right-censored at the observation window when no false alarm occurs. |
| **ARL1** | 1.68 | 1.00 | 1.94 | 19.69 | NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own. |
| **State values retained (peak)** | 68 | 102 | 68000 | 4887 | Largest number of numeric values held at any point in the stream, excluding config constants and evaluation bookkeeping. Peak rather than final, because provisioning memory for anything less than the peak is an out-of-memory error. Implementation-independent, and identical under both protocols. |
| **State values mean +/- sd** | 68 +/- 0 | 102 +/- 0 | 67,972 +/- 1,027 | 4,159 +/- 50 | The same count averaged over chunks. Read it BESIDE the peak, never instead of it: a bounded method sits close to its peak, while a method whose state grows with the stream averages about half of it and keeps changing with stream length. Not a memory figure on its own. |
| **State KB (peak x 8 B)** | 0.53 | 0.80 | 531.25 | 38.18 | The peak at float64 width -- what a C implementation would hold, without CPython overhead. Derived, not measured. |

---

## Table 2 -- in-sample

Each chunk judged against the **final** limits, applied retrospectively to the whole stream. The loosest reading available, and the protocol every earlier report in this project used. Kept so those reports can be reconciled.

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Sliding-Window Percentile (W=2000) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|
| **Coverage (%)** | 97.65 | 95.59 | 95.84 | 99.97 | Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others. |
| **Joint Coverage (%)** | 65.40 | 45.81 | 49.23 | 99.14 | Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides. |
| **Width ratio vs in-control** | 1.389 | 0.463 | 0.948 | 12.539 | Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything. |
| **Detection Rate (%)** | 57.98 | 99.89 | 0.00 | 1.18 | Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row. |
| **Chunk-level FAR (%)** | 0.00 | 100.00 | 0.00 | 0.00 | Over 100 in-control chunks only, so it carries little weight on this dataset. |
| **ARL0** | 100.00 | 0.00 | 100.00 | 100.00 | Right-censored at the observation window when no false alarm occurs. |
| **ARL1** | 1.68 | 1.00 | nan | 23.09 | NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own. |

