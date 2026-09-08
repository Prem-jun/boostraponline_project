# Making the Bonferroni Correction Bind — Results and Diagnosis

Experimental line exploring whether `alpha_dim` can be made to control RBULT's interval.
Kept on its own branch: it improves joint coverage decisively but costs detection, and the
calibration target turns out not to be reachable by this route.

## 1. The defect

`alpha_dim` was computed in `__init__` and then used in exactly two places — a docstring
and the reported `fwer_adjusted_alpha_dim` field. It never reached the estimator, and
`BootstrapOnline` has no notion of alpha at all. Interval widths were bit-identical
(5.693849) across `alpha_sys` varied 500x, across bonferroni/sidak/none, and across D from
2 to 34. The "Bonferroni FWER tail adjustment" named in the abstract had no effect on any
output.

What actually sets the width is the Z-score spike filter alone. With `outlier_filter=False`
coverage is exactly 100.000%, because the boundary always expands to cover every retained
point and the tail bootstrap only ever pushes it further out. The samples outside
`[L_d, R_d]` are therefore a subset of those the filter rejected.

This explains the joint-coverage collapse: with limits that do not tighten as D grows,
joint coverage decays as (marginal)^D. Checked against all twelve Tier 2 runs — observed
joint coverage exceeds (marginal)^D in every case and never falls below it, as positive
dependence predicts. TEP Mode 1: marginal 93.70%, (marginal)^34 = 10.95%, observed 48.81%.

## 2. What was implemented

| Arm | Threshold for Algorithm 4 |
|---|---|
| **A** | fixed 3.0 (original) |
| **B** | (1 - alpha_dim) quantile of `\|x - mu*\| / sigma*`, accumulated by P-square |
| **C** | as B, but accumulating raw `x` (no drifting scale) and converting with the current mu*, sigma* |

P-square (Jain & Chlamtac 1985) keeps this at O(D) — five markers per feature. A reservoir
would be O(D*W), the same order as the sliding-window baseline. Verified against numpy
within 0.66% at quantile 0.99853 on normal, lognormal, exponential and t(3) data.

Subsampling every ~10th value into the estimator (with small chunks exempt) cut the added
latency roughly in half — TEP 55-64 ms to 23-30 ms — while leaving joint coverage unchanged.

## 3. Results across all eight Tier 2 datasets

| Dataset | D | joint FAR % A→B | chunk FAR % A→B | **ARL1 A→B** | latency ms A→B |
|---|---:|---|---|---|---|
| AI4I 2020 | 5 | 8.66 → **0.80** | 66.67 → **0.00** | 1.28 → **11.40** | 36 → 85 |
| Industrial Pump | 5 | 2.95 → 1.78 | n/a | n/a | 11 → 20 |
| MetroPT-3 | 7 | 5.11 → **0.59** | 25.24 → **2.29** | 5.25 → 7.00 | 5 → 14 |
| Water Pump | 10 | 0.45 → 0.02 | 29.38 → **0.74** | 3.67 → **3.00** | 25 → 50 |
| TEP Mode 1 | 34 | 51.21 → **0.29** | 0.00 → 0.00 | 1.53 → **28.23** | 11 → 23 |
| TEP Mode 3 | 34 | 82.13 → **0.33** | 100.00 → **0.00** | 1.02 → **31.14** | 11 → 27 |
| TEP Mode 4 | 34 | 49.38 → **0.34** | 1.00 → 0.00 | 1.54 → **19.79** | 12 → 30 |
| TEP Mode 5 | 34 | 54.76 → **0.31** | 37.00 → **0.00** | 1.18 → **16.36** | 12 → 27 |

False alarms improve at every level and on every dataset. **Detection degrades badly**:
ARL1 rises 9-31x on five of the seven datasets where it is defined. Water Pump is the only
case that improves on both sides (ARL1 3.67 → 3.00), and it is also the case where arm A's
calibration error was smallest.

Efficiency, measured against an oracle interval at the data's true `alpha_dim` quantiles,
moves from 0.31-0.37 to 1.27-1.40 on TEP — arm A's intervals were three times too **narrow**,
which is what caused the joint-coverage failure. Arm B overshoots by about a third.

## 4. Why calibration cannot be fixed this way

The design goal was per-dimension FAR = `alpha_dim`. It is not met: arm A overshoots by
43-64x on TEP, arm B undershoots by 9-20x, and arm C — despite estimating the quantile more
accurately — undershoots further still (0.07x vs 0.16x of target on Gaussian D=34).

Two hypotheses were tested and both failed. The z-scale drift explanation predicted arm C
would improve calibration; it made it worse. The "running maximum grows without bound"
explanation predicted FAR would fall with stream length; it is stable at 0.11-0.14x across
20 to 200 chunks.

The measured mechanism, on Gaussian D=10 over 100 chunks:

| | count | vs alpha_dim |
|---|---:|---:|
| rejected by the filter | 2,441 (0.407%) | **0.81x** |
| still outside the FINAL bounds | 406 (0.068%) | **0.14x** |

**The filter hits its target — 0.81x — but 83% of the points it rejects are re-covered as
the boundary widens.** A point judged anomalous at chunk 5 sits comfortably inside the
limits by chunk 50. So the rejection rate and the final false alarm rate are different
quantities, and controlling the first does not control the second. Arm C is *more*
conservative precisely because its threshold is more accurate: it trims less, the boundary
starts tighter, expands more later, and re-covers more.

Reaching FAR = `alpha_dim` therefore requires the boundary itself to be an `alpha_dim`
quantile rather than a running maximum over retained data. That is a change to the core
estimator, not a parameter choice, and is out of scope for a FWER fix.

## 5. Standing

- The defect in §1 is established and reproducible, independent of anything else here.
- Arm B is available as `alpha_driven_filter=True`, **off by default**. Existing results
  reproduce unchanged with the default.
- Arm B is not recommended as a default on the current evidence: it trades a large
  detection loss for a false alarm rate already well below target.
- The right framing is that A and B sit at different points on a trade-off curve, neither
  calibrated, rather than that B is better.

## 6. Reproduce

```bash
python experiments/exp_alpha_filter_ablation.py     # ~10 min, writes results/alpha_filter_ablation.csv
```

Metrics still missing from the ablation and needed before any adoption decision: **detection
rate** (share of fault chunks caught — ARL1 alone cannot distinguish "slow but thorough" from
"fast on the few it catches") and **AUC** of the violation statistic, which would show whether
arm B improves discrimination or merely moves along the existing trade-off curve.
