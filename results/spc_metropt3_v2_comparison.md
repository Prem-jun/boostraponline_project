# Full SPC Benchmark Results: MetroPT-3 Air Compressor Dataset

Chunk size 1000, chunk alarm threshold C = 50, 1482 in-control of 1517 chunks. Seed 99.

Every metric is reported under both scoring protocols, in separate tables. A reader should hold to one of them: in-sample does not flatter uniformly -- it favours the proposed method on coverage and width and penalises it on detection and ARL1, so mixing rows produces a table that is wrong in its favour on every line. See results/AI4I_BENCHMARK_FINDINGS.md sec.0 for the definitions.

## Table 1 -- one-step-ahead

Each chunk judged against the limits in force **before it arrived**, which is what a deployed chart does. Excludes the first chunk. **These are the figures to quote.**

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Sliding-Window Bootstrap (W=2000, B=200) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|
| **Coverage (%)** | 77.67 | 50.99 | 98.66 | 94.32 | 99.77 | Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others. |
| **Joint Coverage (%)** | 10.93 | 0.76 | 94.28 | 77.78 | 98.92 | Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides. |
| **Width ratio vs in-control** | 0.983 | 0.328 | 0.911 | 0.736 | 1.435 | Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything. |
| **Detection Rate (%)** | 100.00 | 100.00 | 60.00 | 91.43 | 11.43 | Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row. |
| **Chunk-level FAR (%)** | 99.46 | 100.00 | 8.58 | 52.40 | 2.77 | Over 1482 in-control chunks only, so it carries little weight on this dataset. |
| **ARL0** | 0.01 | 0.00 | 10.58 | 0.91 | 34.29 | Right-censored at the observation window when no false alarm occurs. |
| **ARL1** | 1.00 | 1.00 | 1.48 | 1.09 | 5.25 | NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own. |
| **State values retained (peak)** | 14 | 21 | 10618636 | 414000 | 4818 | Largest number of numeric values held at any point in the stream, excluding config constants and evaluation bookkeeping. Peak rather than final, because provisioning memory for anything less than the peak is an out-of-memory error. Implementation-independent, and identical under both protocols. |
| **State values mean +/- sd** | 14 +/- 0 | 21 +/- 0 | 5,313,000 +/- 3,065,440 | 413,864 +/- 5,313 | 4,430 +/- 337 | The same count averaged over chunks. Read it BESIDE the peak, never instead of it: a bounded method sits close to its peak, while a method whose state grows with the stream averages about half of it and keeps changing with stream length. Not a memory figure on its own. |
| **State KB (peak x 8 B)** | 0.11 | 0.16 | 82958.09 | 3234.38 | 37.64 | The peak at float64 width -- what a C implementation would hold, without CPython overhead. Derived, not measured. |

---

## Table 2 -- in-sample

Each chunk judged against the **final** limits, applied retrospectively to the whole stream. The loosest reading available, and the protocol every earlier report in this project used. Kept so those reports can be reconciled.

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Sliding-Window Bootstrap (W=2000, B=200) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|
| **Coverage (%)** | 77.68 | 51.01 | 99.18 | 93.74 | 99.86 | Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others. |
| **Joint Coverage (%)** | 10.98 | 0.79 | 96.35 | 67.04 | 99.41 | Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides. |
| **Width ratio vs in-control** | 0.983 | 0.328 | 0.988 | 0.754 | 1.623 | Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything. |
| **Detection Rate (%)** | 100.00 | 100.00 | 57.14 | 20.00 | 8.57 | Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row. |
| **Chunk-level FAR (%)** | 99.46 | 100.00 | 8.23 | 12.21 | 2.29 | Over 1482 in-control chunks only, so it carries little weight on this dataset. |
| **ARL0** | 0.01 | 0.00 | 11.06 | 7.15 | 41.37 | Right-censored at the observation window when no false alarm occurs. |
| **ARL1** | 1.00 | 1.00 | 1.55 | 1.71 | 7.00 | NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own. |

