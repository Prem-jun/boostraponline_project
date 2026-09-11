# Paper 1 (RBULT-SPC) — current status

**Last updated:** 11 September 2026
**Branch:** `fwer-alpha-driven-filter`, 6 commits ahead of
`spc-threshold-rule-and-fair-baselines` (`e4734c9`), not yet pushed or merged.

This file is the single place to find what has been measured, what the numbers currently
say, and what is known to be wrong. It exists because several important findings lived only
in commit messages and were not reachable from any document.

**Verdict on publication readiness: not yet submittable to a Q1 journal.** Three blockers,
listed in §5.

---

## 1. What is being tested, and where

| Tier | Data | Purpose | Script |
|---|---|---|---|
| **Tier 1** | 5 synthetic 1D distributions × 7 noise scenarios | Correctness against a **known** answer | `experiments/exp_1d_noise_benchmark.py` |
| **Tier 2** | 8 real multivariate streams | Behaviour on real data, against 3 baselines | `exp_spc_benchmark.py`, `exp_metropt3_benchmark.py`, `exp_pump_benchmark.py`, `exp_waterpump_benchmark.py`, `exp_tep_benchmark.py` |

Supporting studies:

| Question | Script | Findings file |
|---|---|---|
| Does the Bonferroni correction reach the estimator? | `exp_alpha_filter_ablation.py` | `results/FWER_ALPHA_FILTER_FINDINGS.md` |
| How many dimensions does a fault touch? Would k-FWER help? | `exp_fault_dimensionality.py` | `results/FAULT_DIMENSIONALITY_FINDINGS.md` |
| What is the latency *distribution*, not its mean? | `profile_latency.py` | `results/latency_profile.csv` |
| Can the boundaries be allowed to contract? | `exp_contraction_ablation.py` | negative result, in the script docstring |
| What kind of data is each Tier 2 dataset? | `profile_tier2_datasets.py` | `results/tier2_dataset_profile.csv` |
| Does Bonferroni actually control joint FAR? | **designed, not built** | `experiments/DESIGN_synthetic_fwer_validation.md` |

Narrative documents:

| File | Language | Contents |
|---|---|---|
| `paper1_experiment_summary.md` | Thai | Full overview, metric definitions, 19-item changelog |
| `section_experimental_results.md` | English | Workflow traced to code, FWER formulations, dataset characterisation |
| `results/TIER2_RERUN_SUMMARY.md` | English | Main Tier 2 report |
| `results_1d_noise_benchmark/TIER1_ARM_B_MIGRATION.md` | English | Tier 1 migration to arm B, oracle scoring |

---

## 2. The datasets, and a structural problem with them

| Dataset | $D$ | $N$ | $k$ | chunks | **in-control** | fault |
|---|---:|---:|---:|---:|---:|---:|
| AI4I 2020 | 5 | 10,000 | 100 | 100 | **6** | 94 |
| MetroPT-3 | 7 | 1,516,948 | 1000 | 1517 | **1482** | 35 |
| Industrial Pump | 5 | 20,000 | 200 | 100 | **0** | 100 |
| Water Pump | 10 | 220,320 | 500 | 441 | **405** | 36 |
| TEP Mode 1 | 34 | 1,737,100 | 600 | 2896 | **5** | 2891 |
| TEP Mode 3 | 34 | 1,736,501 | 600 | 2895 | **4** | 2891 |
| TEP Mode 4 | 34 | 1,716,135 | 600 | 2861 | **1** | 2860 |
| TEP Mode 5 | 34 | 1,726,917 | 600 | 2879 | **3** | 2876 |

(TEP counts are after within-run differencing, which is the configuration in use.)

**Only MetroPT-3 and Water Pump can support a false-alarm estimate.** Everything else has
between 0 and 6 in-control chunks. Industrial Pump has none at all, so its chunk FAR and
$\text{ARL}_0$ are undefined, not zero — the code now returns `NaN` and the benchmark prints
a warning. Any table column that depends on in-control behaviour is unreadable for six of
the eight datasets, and any experiment needing a held-out in-control split can only use two.

Only MetroPT-3 and Water Pump are genuine time series. AI4I 2020 and Industrial Pump have
lag-1 autocorrelation of 0.008 and 0.001; TEP is 2,900 independent simulation runs
concatenated.

---

## 3. Where the numbers stand

### The alpha-driven filter (arm B) is the adopted configuration

Arm A used a fixed $\theta = 3.0$ spike filter. Because interval width is determined
*entirely* by that filter, $\alpha_{\text{dim}}$ was computed and reported but never reached
the estimator. Arm B sets $\theta$ to the $(1-\alpha_{\text{dim}})$ quantile per chunk.

| | arm A | **arm B (adopted)** |
|---|---:|---:|
| joint coverage | 17.87% – 99.55% | **98.22% – 99.98%** |
| per-dim FAR ÷ $\alpha_{\text{dim}}$ | 0.09 – **63.7** | **0.004 – 0.36** |
| efficiency vs reference width | 0.31 – 1.36 | 1.01 – 1.58 ⚠️ *(see §4)* |
| $\text{ARL}_1$ | 1.02 – 5.25 | **3.00 – 31.14** |

Arm B fixes the joint-coverage collapse and **overshoots in the other direction**: the
per-dimension rate now sits 3× to 250× *below* its own target. Joint FAR passes on every
dataset, but vacuously — the union bound is never approached, so it is never tested.

### Resources

| | |
|---|---|
| Algorithmic state at $D=34$ | **3.23 KB**, independent of stream length — 180× less than the sliding-window bootstrap's 582.87 KB |
| Process resident set | 142.4 MB (the Python scientific stack) — ~44,000× larger, and *not* what the $O(D)$ claim is about |
| Latency, median | 1.89 – 21.04 ms per chunk |
| Latency, worst observed | 1,540 – 12,102 ms |
| Utilization at worst case, $U = C/T$ | MetroPT-3 **0.0181%**, Water Pump **0.0171%** |

The per-chunk cost is heavily right-skewed — on all four TEP modes the **mean exceeds the
95th percentile** — so the mean is not a representative statistic. Only the median is
reproducible (CV 2.6%); the mean varies 15.5% within a session and 1.6× across sessions on
identical code and data. Feasibility is therefore argued as utilization against the chunk
arrival period using a worst-case execution time, not against a millisecond threshold.

### Tier 1

Against closed-form quantiles of the generating distribution (a real oracle):

| Scenario | Cumulative Online | **RBULT** | Traditional Offline |
|---|---:|---:|---:|
| Clean | 2.08 | **1.07** | 1.00 |
| Impulse spikes 1% | 3.54 | **1.11** | 1.05 |
| Impulse spikes 5% | 3.62 | 2.92 | 2.08 |
| Impulse spikes 10% | 3.62 | 3.30 | 2.75 |

The spike filter earns its place at 1% contamination and **fails between 1% and 5%**. Where
exactly is unmeasured — the grid has no 2% or 3% point.

---

## 4. Known defects in the current results

Listed because they affect numbers already written into the documents.

### 4.1 `efficiency_vs_oracle` uses a contaminated denominator — **not yet fixed**

`oracle_widths()` is called with the whole dataframe, fault rows included, so the reference
width is inflated by the anomalies the chart is meant to flag.

| dataset | inflation | reported | corrected |
|---|---:|---:|---:|
| AI4I 2020 | 1.05× | 1.11 | 1.16 |
| MetroPT-3 | 1.02× | 1.58 | 1.62 |
| **Water Pump** | **1.34×** | **1.16** | **1.55** |

**The range 1.01–1.58 quoted throughout should be roughly 1.05–1.62.** Every conclusion's
direction survives, but one specific reading does not: the argument that Water Pump is only
16% wider than reference while its FAR sits 250× below target, and that the miscalibration
is therefore *tail shape rather than width*. At 55% wider that no longer follows. That
argument appears in `section_experimental_results.md` and in the interpretation table of
`DESIGN_synthetic_fwer_validation.md`.

Also a naming problem: Tier 2's reference is an **in-sample empirical quantile**, not an
oracle. Only Tier 1 has a true oracle.

### 4.2 Tier 2 has no RNG seeding

The bootstrap resampling is unseeded, so results move on every run. Re-running AI4I
unchanged shifted coverage 99.84% → 99.76% and joint 99.27% → 98.89%. Tier 1 is now seeded;
Tier 2 is not.

### 4.3 Tier 1's clean-stream results do not test streaming

Over 100 chunks the boundary moves **0–3 times** and the bootstrap fires **0–5 times**; on
clean F-Distribution and Uniform it never moves at all. The benchmark's own
`Sigma_L_Stability` / `Sigma_R_Stability` recorded this all along — **79 of 210** RBULT rows
have both at exactly 0.0, against 0 of 210 for both baselines.

The data is i.i.d. from a fixed distribution, so the first filtered chunk already spans
nearly the whole support. Tier 1's clean-stream figures therefore measure a **one-shot
estimator on a single chunk**, not streaming adaptation. Only Tier 2 exercises the streaming
behaviour (37–73 boundary moves per 300 chunks, 33–258 bootstrap calls).

Practical consequence: **do not run mechanism ablations on Tier 1** — they come back inert.

### 4.4 Detection has never been measured under arm B

`exp_alpha_filter_ablation.py` records coverage, width and ARL but no AUC or per-class
violation counts. The arm-A AUC figures were deleted rather than carried forward, since they
describe a configuration no longer in use.

---

## 5. Blockers for a Q1 submission

1. **Detection is unmeasured under the adopted configuration.** $\text{ARL}_1$ degrades
   9–31× from arm A to arm B and there is no AUC for arm B at all. An SPC paper without
   detection numbers for its own proposed configuration will not survive review.
2. **The FWER claim is unsupported.** Under arm A the correction never reached the
   estimator; under arm B it binds but overshoots so far that the bound is never tested. No
   controlled validation exists — the design is written but not built.
3. **Six of eight datasets cannot support a false-alarm estimate** (§2), so most comparison
   columns are unreadable.

### The claim the numbers actually support

> RBULT-SPC achieves statistical performance **comparable** to full-history baselines while
> holding $O(D)$ state instead of $O(N \cdot D)$.

Not "better". The full-history percentile calibrates more accurately in Tier 1 (0.11/0.15
against 0.47/2.64), and the bootstrap baseline ties or beats on chunk-level FAR in Tier 2.
This is a **systems** contribution, not a statistical one, and should be written that way.

### Minimum path

| # | Task | Effort |
|---|---|---|
| 1 | Measure arm-B detection — AUC and power at matched in-control rate | 1–2 days |
| 2 | Build the synthetic FWER validation (design complete) | ~4 h compute + analysis |
| 3 | Fix the contaminated denominator (§4.1) and propagate | hours |
| 4 | Seed the Tier 2 RNG and re-run | 1 day |
| 5 | Restrict false-alarm claims to the two evaluable datasets | — |

**Journal:** ESWA fits better than *Information Sciences*, which scrutinises theory harder —
and theory is currently the weakest part.

---

## 6. Settled questions, so they are not reopened

**Boundary contraction is unreachable by design.** The two `# Prevent shrinking` clamps in
`_run_expansion_loop` are the second line of defence and never the binding one. The loop is
gated earlier on `difference > 0`, meaning the observed tail carries *more* mass than the
fitted distribution predicts — evidence the interval is too **narrow**. Our failure mode is
the opposite, so the loop is skipped. Verified: with the clamps removed, and with the loop
forced to run every chunk, results are identical with zero contraction steps. Enabling
contraction needs a new path, and since the tail bin is typically empty when the interval is
too wide, an inward target cannot come from the bootstrap at all. That is **Paper 2 scope**.

**k-FWER ("cover 80% of dimensions instead of all") helps false alarms, not high-$D$
detection.** Lehmann & Romano (2005) give a valid generalized Bonferroni
$\alpha_{\text{dim}} = k\alpha_{\text{sys}}/D$. Measured: it helps only where the current
rule is false-alarm-limited. Water Pump improves (FAR 77.8% → 6.4% at $k=5$, detection
unchanged at 100%); MetroPT-3 improves (detection 14.3% → 57.1% at $k=2$, but from the
larger $\alpha_{\text{dim}}$, not the relaxed rule); **TEP at $D=34$, the target case, gains
nothing** — detection falls monotonically with $k$. Faults are **sparse** at the Bonferroni
level: median 3 of 34 dimensions on TEP, and on MetroPT-3 85.7% of fault chunks flag none.
If the goal is $\text{ARL}_1$, Benjamini–Hochberg FDR is the better thing to try next, since
it keeps the "one dimension is enough" rule that TEP needs.

---

## 7. Session log — 8 September 2026

| commit | what |
|---|---|
| `6022c5b` | subsampled P-square, raw-basis arm, full alpha-filter ablation |
| `19c56e6` | separate algorithmic state from process memory; latency as utilization |
| `cc8bfa9` | adopt the alpha-driven filter as default, re-run Tier 2 |
| `a463d49` | refresh every reported figure to arm-B numbers |
| `51036bf` | latency distribution metrics; repair two arm-A analyses |
| `aa1e6d9` | finish the arm-B pass on those subsections |
| `91a4dc6` | rewrite the synthetic FWER design for arm B |
| `1f56b2a` | fault dimensionality + k-FWER sweep |
| `37cd048` | **Tier 1 through `RBULTControlChart` so alpha binds** |
| `f3a4f2d` | Thai changelog |
| `4d83593` | **Tier 1 scored against the closed-form oracle** |
| `0ea0fbf` | contraction is unreachable — negative result |
