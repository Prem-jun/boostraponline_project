# Full SPC Benchmark Results: Industrial Pump Maintenance Dataset

Chunk size 200, chunk alarm threshold C = 10, 0 in-control of 100 chunks. Seed 99.

Every metric is reported under both scoring protocols, in separate tables. A reader should hold to one of them: in-sample does not flatter uniformly -- it favours the proposed method on coverage and width and penalises it on detection and ARL1, so mixing rows produces a table that is wrong in its favour on every line. See results/AI4I_BENCHMARK_FINDINGS.md sec.0 for the definitions.

## Table 1 -- one-step-ahead

Each chunk judged against the limits in force **before it arrived**, which is what a deployed chart does. Excludes the first chunk. **These are the figures to quote.**

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Conventional Bootstrap (B=200) | Ablation RBULT (no Z-filter) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|---|
| **Coverage (%)** | 100.00 | 99.91 | 98.90 | 98.90 | 99.97 | 99.62 | Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others. |
| **Joint Coverage (%)** | 100.00 | 99.57 | 94.63 | 94.63 | 99.84 | 98.10 | Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides. |
| **Width ratio vs in-control** | 1.779 | 0.593 | 0.999 | 0.999 | 1.011 | 1.008 | Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything. |
| **Detection Rate (%)** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row. |
| **Chunk-level FAR (%)** | nan | nan | nan | nan | nan | nan | Over 0 in-control chunks only, so it carries little weight on this dataset. |
| **ARL0** | nan | nan | nan | nan | nan | nan | Right-censored at the observation window when no false alarm occurs. |
| **ARL1** | nan | nan | nan | nan | nan | nan | NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own. |
| **State values retained** | 10 | 15 | 100000 | 4100000 | 343 | 467 | Numeric values retained, excluding config constants and evaluation bookkeeping. Implementation-independent, and identical under both protocols. |
| **State KB (count x 8 B)** | 0.08 | 0.12 | 781.25 | 32031.25 | 2.68 | 3.65 | The same count at float64 width -- what a C implementation would hold, without CPython overhead. Derived, not measured. |

---

## Table 2 -- in-sample

Each chunk judged against the **final** limits, applied retrospectively to the whole stream. The loosest reading available, and the protocol every earlier report in this project used. Kept so those reports can be reconciled.

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Conventional Bootstrap (B=200) | Ablation RBULT (no Z-filter) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|---|
| **Coverage (%)** | 100.00 | 99.91 | 99.00 | 98.99 | 100.00 | 99.64 | Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others. |
| **Joint Coverage (%)** | 100.00 | 99.56 | 95.10 | 95.06 | 100.00 | 98.22 | Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides. |
| **Width ratio vs in-control** | 1.779 | 0.593 | 1.000 | 1.000 | 1.011 | 1.008 | Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything. |
| **Detection Rate (%)** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row. |
| **Chunk-level FAR (%)** | nan | nan | nan | nan | nan | nan | Over 0 in-control chunks only, so it carries little weight on this dataset. |
| **ARL0** | nan | nan | nan | nan | nan | nan | Right-censored at the observation window when no false alarm occurs. |
| **ARL1** | nan | nan | nan | nan | nan | nan | NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own. |

