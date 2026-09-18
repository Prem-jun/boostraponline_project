# Full SPC Benchmark Results: AI4I 2020 Dataset

Chunk size 100, chunk alarm threshold C = 5, 6 in-control of 100 chunks.

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Percentile | Baseline Conventional Bootstrap (B=200) | Ablation RBULT (no Z-filter) | Proposed RBULT-SPC | Note |
|---|---|---|---|---|---|---|---|
| **Coverage in-sample (%)** | 69.69 | 58.37 | 99.24 | 99.07 | 100.00 | 99.82 | Against the FINAL limits applied retrospectively to the whole stream -- the loosest reading, since those limits are the widest the chart ever held. |
| **Coverage 1-step-ahead (%)** | 69.38 | 58.08 | 94.90 | 93.99 | 98.66 | 98.07 | Against the limits in force before each chunk arrived. Excludes the first chunk. EWMA scores its own smoothed statistic, so its column is not comparable. |
| **Joint Cov. in-sample (%)** | 11.51 | 0.63 | 97.26 | 96.74 | 100.00 | 99.20 | Inside the limits on ALL D dimensions at once -- what Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D. |
| **Joint Cov. 1-step-ahead (%)** | 10.63 | 0.12 | 81.35 | 78.44 | 94.29 | 92.01 | The same under the deployed protocol, and the one to quote. |
| **Width ratio in-sample** | 0.926 | 0.309 | 1.052 | 1.053 | 1.340 | 1.164 | FINAL width over the in-control reference, per feature then averaged. 1.0 is correct; above is over-wide. |
| **Width ratio 1-step-ahead** | 0.926 | 0.309 | 0.982 | 0.979 | 1.238 | 1.047 | Mean width HELD AT EACH DECISION over the same reference. Lower than the in-sample figure for a widening-only chart, which spends most of the stream narrower than it ends. |
| **Detection in-sample (%)** | 97.87 | 100.00 | 23.40 | 36.17 | 0.00 | 5.32 | Share of fault chunks alarmed, judged AFTER the chunk updated the limits. Optimistic for a widening-only chart. |
| **Detection 1-step-ahead (%)** | 97.87 | 100.00 | 39.78 | 39.78 | 18.28 | 25.81 | Judged against the limits in force before the chunk arrived -- what a deployed chart does. Excludes chunk 0. |
| **Chunk FAR in-sample (%)** | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | Over 6 in-control chunks only. |
| **Chunk FAR 1-step-ahead (%)** | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | Same, judged against the limits in force before each chunk arrived. |
| **ARL0 in-sample** | 0.00 | 0.00 | 6.00 | 6.00 | 6.00 | 6.00 | Right-censored at the observation window when no false alarm occurs. |
| **ARL0 1-step-ahead** | 0.00 | 0.00 | 6.00 | 6.00 | 6.00 | 6.00 | Same statistic under the deployed protocol. |
| **ARL1 in-sample** | 1.02 | 1.00 | 2.59 | 1.68 | nan | 11.40 | NaN when nothing was ever detected. Not ARL0-matched across methods. |
| **ARL1 1-step-ahead** | 1.02 | 1.00 | 1.51 | 1.51 | 3.00 | 2.33 | The one to read. Still not ARL0-matched, so it does not support a speed claim on its own. |
| **State values retained** | 10 | 15 | 50000 | 2050000 | 346 | 433 | Axis A: numeric values retained, excluding config constants and evaluation bookkeeping. Implementation-independent. Says nothing about latency. |
| **State KB (count x 8 B)** | 0.08 | 0.12 | 390.62 | 16015.62 | 2.70 | 3.38 | Axis B: axis A at float64 width -- what a C implementation would hold, without CPython overhead. Derived, not measured. |
