# Full SPC Benchmark Results: AI4I 2020 Dataset

Chunk size 100, chunk alarm threshold C = 5, 6 in-control of 100 chunks. Seed 99.

Every metric is reported under both scoring protocols, in separate tables. A reader should hold to one of them: in-sample does not flatter uniformly -- it favours the proposed method on coverage and width and penalises it on detection and ARL1, so mixing rows produces a table that is wrong in its favour on every line. See results/AI4I_BENCHMARK_FINDINGS.md sec.0 for the definitions.

## Table 1 -- one-step-ahead

Each chunk judged against the limits in force **before it arrived**, which is what a deployed chart does. Excludes the first chunk. **These are the figures to quote.**

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Full-History Bootstrap (B=200) | Ablation RBULT (no Z-filter) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|---|
| **Coverage (%)** | 69.38 | 58.08 | 94.90 | 93.99 | 98.66 | 98.07 | Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others. |
| **Joint Coverage (%)** | 10.63 | 0.12 | 81.35 | 78.44 | 94.29 | 92.01 | Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides. |
| **Width ratio vs in-control** | 0.926 | 0.309 | 0.982 | 0.979 | 1.238 | 1.047 | Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything. |
| **Detection Rate (%)** | 97.87 | 100.00 | 39.78 | 39.78 | 18.28 | 25.81 | Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row. |
| **Chunk-level FAR (%)** | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | Over 6 in-control chunks only, so it carries little weight on this dataset. |
| **ARL0** | 0.00 | 0.00 | 6.00 | 6.00 | 6.00 | 6.00 | Right-censored at the observation window when no false alarm occurs. |
| **ARL1** | 1.02 | 1.00 | 1.51 | 1.51 | 3.00 | 2.33 | NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own. |
| **State values retained (peak)** | 10 | 15 | 50000 | 2050000 | 347 | 438 | Largest number of numeric values held at any point in the stream, excluding config constants and evaluation bookkeeping. Peak rather than final, because provisioning memory for anything less than the peak is an out-of-memory error. Implementation-independent, and identical under both protocols. |
| **State values mean +/- sd** | 10 +/- 0 | 15 +/- 0 | 25,250 +/- 14,433 | 1,035,250 +/- 591,754 | 280 +/- 76 | 377 +/- 67 | The same count averaged over chunks. Read it BESIDE the peak, never instead of it: a bounded method sits close to its peak, while a method whose state grows with the stream averages about half of it and keeps changing with stream length. Not a memory figure on its own. |
| **State KB (peak x 8 B)** | 0.08 | 0.12 | 390.62 | 16015.62 | 2.71 | 3.42 | The peak at float64 width -- what a C implementation would hold, without CPython overhead. Derived, not measured. |

---

## Table 2 -- in-sample

Each chunk judged against the **final** limits, applied retrospectively to the whole stream. The loosest reading available, and the protocol every earlier report in this project used. Kept so those reports can be reconciled.

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Full-History Bootstrap (B=200) | Ablation RBULT (no Z-filter) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|---|
| **Coverage (%)** | 69.69 | 58.37 | 99.24 | 99.07 | 100.00 | 99.82 | Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others. |
| **Joint Coverage (%)** | 11.51 | 0.63 | 97.26 | 96.74 | 100.00 | 99.20 | Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides. |
| **Width ratio vs in-control** | 0.926 | 0.309 | 1.052 | 1.053 | 1.340 | 1.164 | Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything. |
| **Detection Rate (%)** | 97.87 | 100.00 | 23.40 | 36.17 | 0.00 | 5.32 | Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row. |
| **Chunk-level FAR (%)** | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | Over 6 in-control chunks only, so it carries little weight on this dataset. |
| **ARL0** | 0.00 | 0.00 | 6.00 | 6.00 | 6.00 | 6.00 | Right-censored at the observation window when no false alarm occurs. |
| **ARL1** | 1.02 | 1.00 | 2.59 | 1.68 | nan | 11.40 | NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own. |

