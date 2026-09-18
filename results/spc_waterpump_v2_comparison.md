# Full SPC Benchmark Results: Water Pump Sensor Dataset

Chunk size 500, chunk alarm threshold C = 25, 405 in-control of 441 chunks. Seed 99.

Every metric is reported under both scoring protocols, in separate tables. A reader should hold to one of them: in-sample does not flatter uniformly -- it favours the proposed method on coverage and width and penalises it on detection and ARL1, so mixing rows produces a table that is wrong in its favour on every line. See results/AI4I_BENCHMARK_FINDINGS.md sec.0 for the definitions.

## Table 1 -- one-step-ahead

Each chunk judged against the limits in force **before it arrived**, which is what a deployed chart does. Excludes the first chunk. **These are the figures to quote.**

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Conventional Bootstrap (B=200) | Ablation RBULT (no Z-filter) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|---|
| **Coverage (%)** | 50.95 | 25.53 | 97.55 | 97.41 | 99.49 | 99.15 | Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others. |
| **Joint Coverage (%)** | 0.75 | 0.00 | 84.79 | 83.77 | 96.68 | 95.27 | Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides. |
| **Width ratio vs in-control** | 0.183 | 0.061 | 1.168 | 1.168 | 1.559 | 1.396 | Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything. |
| **Detection Rate (%)** | 100.00 | 100.00 | 72.22 | 72.22 | 27.78 | 41.67 | Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row. |
| **Chunk-level FAR (%)** | 99.51 | 100.00 | 36.88 | 39.60 | 4.70 | 6.93 | Over 405 in-control chunks only, so it carries little weight on this dataset. |
| **ARL0** | 0.00 | 0.00 | 1.70 | 1.52 | 19.25 | 12.97 | Right-censored at the observation window when no false alarm occurs. |
| **ARL1** | 1.00 | 1.00 | 1.15 | 1.15 | 2.10 | 1.40 | NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own. |
| **State values retained** | 20 | 30 | 2203200 | 46267200 | 3150 | 3456 | Numeric values retained, excluding config constants and evaluation bookkeeping. Implementation-independent, and identical under both protocols. |
| **State KB (count x 8 B)** | 0.16 | 0.23 | 17212.50 | 361462.50 | 24.61 | 27.00 | The same count at float64 width -- what a C implementation would hold, without CPython overhead. Derived, not measured. |

---

## Table 2 -- in-sample

Each chunk judged against the **final** limits, applied retrospectively to the whole stream. The loosest reading available, and the protocol every earlier report in this project used. Kept so those reports can be reconciled.

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Conventional Bootstrap (B=200) | Ablation RBULT (no Z-filter) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|---|
| **Coverage (%)** | 51.06 | 25.65 | 99.20 | 99.12 | 100.00 | 100.00 | Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others. |
| **Joint Coverage (%)** | 0.97 | 0.02 | 93.38 | 92.71 | 100.00 | 99.98 | Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides. |
| **Width ratio vs in-control** | 0.183 | 0.061 | 1.292 | 1.292 | 1.831 | 1.566 | Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything. |
| **Detection Rate (%)** | 100.00 | 100.00 | 72.22 | 72.22 | 0.00 | 8.33 | Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row. |
| **Chunk-level FAR (%)** | 99.51 | 100.00 | 32.59 | 36.79 | 0.00 | 0.74 | Over 405 in-control chunks only, so it carries little weight on this dataset. |
| **ARL0** | 0.00 | 0.00 | 2.05 | 1.71 | 405.00 | 100.50 | Right-censored at the observation window when no false alarm occurs. |
| **ARL1** | 1.00 | 1.00 | 1.15 | 1.15 | nan | 3.00 | NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own. |

