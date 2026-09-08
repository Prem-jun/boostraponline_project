# Tier 1 migrated to arm B, and the alpha sweep now does something

## The two defects

`experiments/exp_1d_noise_benchmark.py` called `BootstrapOnline.expand_bt_online()`
directly and never instantiated `RBULTControlChart`. Two consequences followed, neither of
them visible in the reported tables.

**1. Tier 1 was running arm A while all of Tier 2 ran arm B.** `alpha_driven_filter` is a
property of the chart class, so the 1D benchmark kept the fixed $\theta = 3.0$ spike filter
that Tier 2 abandoned. The paper presented both tiers as evaluating one method.

**2. `alpha_target` never reached the estimator.** Neither `set_online(minmax_flag)` nor
`expand_bt_online(chunk, outlier, cum, cum_left_right)` accepts alpha. Under arm A the
filter threshold is a constant, and the filter threshold is the only route by which alpha
reaches the boundary — so the $\alpha = 0.05$ and $\alpha = 0.01$ rows described *the same
chart*. Measured across all five distributions before the fix:

```
arm A: max absolute width difference across alpha = 0.0
```

Exactly zero, not merely small. The small differences visible in the old CSV came from two
places that are not the estimator: unseeded bootstrap resampling (0.2% in-sample), and the
pre-sequential seed for chunk 0 at `exp_1d_noise_benchmark.py:131-132`, the one line where
alpha did enter (4.58% pre-sequential).

The `Traditional Offline` baseline *does* use alpha, and its width changes by 89% between
the two levels. So the two-alpha table was a real comparison for the baseline and an inert
one for the proposed method — not like-for-like.

## The fix

`Proposed RBULT` now runs through `RBULTControlChart` at $D = 1$ with
`alpha_driven_filter=True` and `alpha_sys = alpha_target`; Bonferroni leaves
$\alpha_{\text{dim}} = \alpha_{\text{sys}}$ at $D = 1$. Both tiers exercise one code path.
The bootstrap RNG is also seeded per run, so a difference between alpha levels is now
attributable to alpha rather than to resampling noise.

## Verification

Alpha responsiveness, In-Sample protocol, 105 configurations per method:

| Method | rows identical across $\alpha$ | before the fix |
|---|---:|---:|
| Traditional Offline | 0 / 105 | 0 / 105 |
| **Proposed RBULT** | **11 / 105** | ~105 / 105 (differences were RNG) |
| Cumulative Online | **105 / 105** | 105 / 105 |

`Cumulative Online` is now *exactly* identical across alpha, which is the correct result and
confirms both the diagnosis and the seeding: it runs with `outlier=False`, so it has no
spike filter and therefore no route for alpha to reach the boundary. That is a property of
the ablation, not a defect. A new `Alpha_Responsive` column marks it so its two alpha rows
are not read as a comparison.

## What changed in the numbers

Proposed RBULT, all 420 rows:

| | arm A (before) | arm B (after) |
|---|---:|---:|
| mean coverage | 96.345% | 98.554% |
| mean interval width | 40.133 | 43.493 (+8%) |
| mean latency per chunk | 5.02 ms | 14.80 ms (×2.95) |
| **mean $\lvert$coverage − target$\rvert$** | **2.886** | **1.558** |
| — at $\alpha = 0.05$ | 2.929 | 2.645 |
| — at $\alpha = 0.01$ | 2.843 | **0.472** |

The gain is concentrated at $\alpha = 0.01$, and that is expected: arm B's $\theta$ comes out
near $3.7$ at $\alpha = 0.05$, barely above arm A's fixed $3.0$, but near $4.0$ at
$\alpha = 0.01$, where the fixed threshold simply could not reach a 99% target. Before the
fix, coverage was identical at both levels and therefore missed the 99% target on four of
five distributions.

Coverage against target, In-Sample, chunk = 100:

| Distribution | $\alpha=0.05$ (target 95) | $\alpha=0.01$ (target 99) |
|---|---:|---:|
| F-Distribution | 98.56 | 99.29 |
| Gamma | 96.72 | 99.44 |
| Normal | 97.02 | 99.52 |
| Uniform | 97.93 | 99.49 |
| Wald | 97.16 | 99.68 |

Calibration error by method, mean over all rows:

| Method | $\alpha=0.05$ | $\alpha=0.01$ |
|---|---:|---:|
| Traditional Offline | 0.15 | 0.11 |
| **Proposed RBULT** | 2.64 | 0.47 |
| Cumulative Online | 4.89 | 0.94 |

RBULT sits between the full-history percentile baseline and the unfiltered ablation. It does
not beat `Traditional Offline` on calibration and should not be claimed to: that baseline
holds $O(N)$ history, while RBULT holds $O(1)$. The residual over-conservatism at
$\alpha = 0.05$ — 2.64 points — is the same direction as the Tier 2 finding that
per-dimension FAR runs below its target under arm B. **The two tiers now tell a consistent
story, which they did not before.**

## Residual limitation

Eleven of 105 configurations remain inert to alpha. All eleven are heavy impulse-spike
scenarios — nine at C3 (10% spikes) and two at C2 (5%). With contamination at that rate and
magnitude ($4$–$6\sigma$), the boundary is set by the spikes rather than by the target level:
the filter fails safe when filtering would empty a chunk, and no threshold in the usable
range removes 10% of the data. Under heavy contamination the nominal level stops binding.

## Cost

Latency per chunk rose from 5.02 ms to 14.80 ms, a factor of 2.95, from `RBULTControlChart`
overhead — a DataFrame constructed per chunk plus the interval-metric accumulators. Tier 1 is
a synthetic benchmark with no arrival rate, so nothing depends on this; it is recorded
because the old figure appears in the manuscript.
