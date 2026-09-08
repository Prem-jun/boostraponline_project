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

## Scored against the correct answer

Tier 1 is synthetic, so the $1-\alpha$ interval of the generating distribution is known in
closed form and the estimate can be scored against it rather than only against another
estimator. `Oracle_Width` and `Width_Efficiency` $= \bar{W} / W_{\text{oracle}}$ are now
recorded per row. This is the univariate counterpart of `efficiency_vs_oracle` in the Tier 2
ablation, so the two tiers are directly comparable for the first time.

The **clean** distribution is the denominator even under contamination: the noise is
contamination rather than signal, so a chart that widens to swallow $4$–$6\sigma$ spikes has
failed at the estimation task, and scoring it against the contaminated distribution's own
quantiles would reward exactly that. Efficiency therefore rises sharply at C2/C3 by design.

Closed forms were verified against 4M numpy draws to within 0.1% at both levels, including
Wald, where `numpy.random.wald(mean, scale)` and `scipy.stats.invgauss` are parameterised
differently ($\mu_{\text{scipy}} = \text{mean}/\text{scale}$).

### $\alpha = 0.05$, $k = 100$, In-Sample, mean over the five distributions

| Scenario | Cumulative Online | **Proposed RBULT** | Traditional Offline |
|---|---:|---:|---:|
| A (Clean) | 2.08 | **1.07** | 1.00 |
| B1 (GAWN Noise 0.1sigma) | 2.18 | **1.11** | 1.03 |
| B2 (GAWN Noise 0.2sigma) | 2.29 | **1.17** | 1.07 |
| B3 (GAWN Noise 0.3sigma) | 2.41 | **1.25** | 1.12 |
| C1 (Impulse Spikes 1%) | 3.54 | **1.11** | 1.05 |
| C2 (Impulse Spikes 5%) | 3.62 | **2.92** | 2.08 |
| C3 (Impulse Spikes 10%) | 3.62 | **3.30** | 2.75 |

### $\alpha = 0.01$

| Scenario | Cumulative Online | **Proposed RBULT** | Traditional Offline |
|---|---:|---:|---:|
| A (Clean) | 1.48 | **1.08** | 0.98 |
| B1 (GAWN Noise 0.1sigma) | 1.55 | **1.20** | 1.01 |
| B2 (GAWN Noise 0.2sigma) | 1.64 | **1.14** | 1.07 |
| B3 (GAWN Noise 0.3sigma) | 1.73 | **1.18** | 1.13 |
| C1 (Impulse Spikes 1%) | 2.61 | **1.57** | 1.38 |
| C2 (Impulse Spikes 5%) | 2.68 | **2.39** | 2.32 |
| C3 (Impulse Spikes 10%) | 2.68 | **2.46** | 2.38 |

### What it shows

**On a clean stream RBULT is within 7% of the correct interval** ($1.07$ at $\alpha=0.05$,
$1.08$ at $\alpha=0.01$) while holding $O(1)$ state. `Traditional Offline` sits at $1.00$ and
$0.98$, which is the expected reading for a full-history percentile at $N = 10{,}000$ and
serves as a sanity check that the oracle is correct.

**The spike filter earns its place at C1.** With 1% contamination RBULT stays at $1.11$ while
the unfiltered ablation is $3.54$ — three and a half times the correct width. This is the
clearest single result in Tier 1.

**It fails at C2 and C3.** At 5% contamination RBULT reaches $2.92$, worse than the
full-history baseline at $2.08$; at 10% it is $3.30$ against $2.75$. The filter has stopped
separating spikes from tail mass, and the method is closer to the unfiltered ablation
($3.62$) than to the baseline.

Per distribution at $\alpha = 0.05$, showing the breakdown is a property of the filter and
not of any one distribution:

| Scenario | F-Distribution | Gamma | Normal | Uniform | Wald |
|---|---:|---:|---:|---:|---:|
| A (Clean) | 1.12 | 0.99 | 1.15 | 1.03 | 1.06 |
| B1 (GAWN Noise 0.1sigma) | 1.18 | 1.00 | 1.27 | 1.04 | 1.08 |
| B2 (GAWN Noise 0.2sigma) | 1.32 | 1.02 | 1.38 | 1.08 | 1.04 |
| B3 (GAWN Noise 0.3sigma) | 1.37 | 1.16 | 1.50 | 1.17 | 1.08 |
| C1 (Impulse Spikes 1%) | 1.23 | 1.00 | 1.15 | 1.03 | 1.12 |
| C2 (Impulse Spikes 5%) | 3.17 | 2.66 | 2.58 | 3.43 | 2.77 |
| C3 (Impulse Spikes 10%) | 3.50 | 3.12 | 3.03 | 3.58 | 3.25 |

Clean efficiency spans $0.99$–$1.15$ across the five, and C2 spans $2.58$–$3.43$ — the
collapse is uniform.

### Cross-tier consistency

Tier 2's `efficiency_vs_oracle` under arm B runs $1.01$–$1.58$. Tier 1 on clean streams gives
$1.07$. **Both tiers now report the same thing in the same units**: arm B produces intervals
slightly wider than correct, and buys its coverage partly by widening. Before this change
Tier 1 could not make that statement at all, because it had no oracle and its alpha did not
bind.

### Where the filter's limit sits is still unmeasured

Contamination is sampled at 1%, 5% and 10% only. The transition from $1.11$ to $2.92$ happens
somewhere in between and the benchmark cannot locate it. Any claim that RBULT "tolerates
impulse contamination" should state the 1% figure and the 5% figure together, or the grid
should be filled in at 2% and 3% — cheap, since the data is synthetic.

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
