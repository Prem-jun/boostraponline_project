# Design: Synthetic Multivariate FWER Validation

**Status:** design, not yet implemented.
**Revised for arm B** (alpha-driven spike filter, adopted as the default). The first draft of
this document was written against arm A and its motivation no longer holds — see §1.1.
**Purpose:** test the paper's central theoretical claim — that Bonferroni correction
$\alpha_{\text{dim}} = \alpha_{\text{sys}}/D$ delivers joint false alarm rate
$\le \alpha_{\text{sys}}$ — under conditions where the ground truth is known exactly.

---

## 1. The gap this fills

The claim cannot be tested on real data, because when the measured joint FAR misses its
target three causes are confounded and none is separable:

| Candidate cause | Separable on real data? |
|---|---|
| The Bonferroni correction is itself insufficient | No |
| RBULT's estimator does not attain its nominal per-dimension level | No |
| Dependence between dimensions | No — the true covariance is unknown |

There is also a structural gap in the evaluation:

| Tier | Dimensionality | Ground truth | Exists |
|---|---|---|---|
| Tier 1 | 1D | Known distribution | Yes |
| **This study** | **2–34D** | **Known covariance** | **No** |
| Tier 2 | 5–34D | None | Yes |

### 1.1 What changed under arm B, and why the question inverted

The first draft argued from arm A's failure: joint coverage below the 95% target on 6 of 8
datasets, reaching 17.9% on TEP Mode 3, with per-dimension FAR running **up to 64x above**
$\alpha_{\text{dim}}$. The expected finding was pre-registered as "Bonferroni is fine, the
estimator undershoots."

Arm B eliminated that failure mode and **overshot in the opposite direction**:

| | arm A (fixed $\theta = 3.0$) | arm B (alpha-driven $\theta$) |
|---|---|---|
| per-dim FAR $\div\ \alpha_{\text{dim}}$ | $0.09$ – $\mathbf{63.7}$ | $\mathbf{0.004}$ – $0.36$ |
| joint coverage | $17.9\%$ – $99.6\%$ | $98.2\%$ – $99.98\%$ |
| `width_ratio_global` | $0.40$ – $1.40$ | $1.01$ – $2.15$ |
| efficiency vs oracle | $0.31$ – $1.36$ | $1.01$ – $1.58$ |
| $\text{ARL}_1$ | $1.02$ – $5.25$ | $3.00$ – $31.14$ |

Every dataset now satisfies joint FAR $\le \alpha_{\text{sys}}$. **But the pass is not
evidence that the correction works**, because the per-dimension rate sits 3x to 250x *below*
its own target. Under the old interpretation table this is row 4 — "FAR met only by inflating
the interval, not a genuine pass." The union bound is never approached, so it is never
tested. The constraint that actually binds is the filter, not Bonferroni.

The research question therefore inverts, from *does the estimator undershoot its nominal
level?* to **how far does it overshoot, where does the excess conservatism come from, and
what does it cost?** The oracle arm answers this exactly as it would have answered the
original: it is still the only construction that attains nominal by definition.

### 1.2 A second question the arm-B numbers raise

Water Pump has an interval only $16\%$ wider than the oracle (efficiency $1.16$) yet a
per-dimension FAR $250\times$ below target. A modest width increase consumes the entire tail
because the tail is heavy. This relation between width and attained level is governed by the
shape of $F$, which is unknown on real data and known exactly here — so the synthetic study
can map it directly, and say how much of the over-conservatism is width and how much is tail
shape.

## 2. Research questions

- **RQ1** *(unchanged)* Does Bonferroni deliver joint FAR $\le \alpha_{\text{sys}}$ when the
  per-dimension intervals attain their nominal level exactly? This is the paper's theoretical
  claim and remains untested by any experiment.
- **RQ2** *(inverted)* By how much does RBULT **overshoot** its nominal per-dimension level
  under arm B, and does the overshoot grow with $D$? On real data the ratio spans
  $0.004$–$0.36$; is that intrinsic or data-specific?
- **RQ3** *(reframed)* Joint FAR $\le \alpha_{\text{sys}}$ now holds everywhere. Decompose the
  margin: how much comes from Bonferroni's own conservatism under positive dependence, and how
  much from the estimator's excess width? **The two are compounding, and only the oracle arm
  can separate them.**
- **RQ4** *(unchanged, now more pointed)* How does dependence $\rho$ change Bonferroni's
  conservativeness? Under strong positive dependence the union bound is loose by construction;
  if the estimator is *also* conservative, the two multiply and the effective level is far
  from nominal.
- **RQ5** *(unchanged)* Does the non-monotonic chunk-size dependence found on TEP reproduce
  under control?
- **RQ6** *(new)* What is the detection cost of the arm-B interval, measured against an oracle
  operating at the same nominal level? See §3.5 — this is the one open gap that blocks
  adopting arm B in the paper.

## 3. Design

### 3.1 Three arms — the oracle is the linchpin

RQ3 is answerable only by comparing against an estimator that attains nominal **by
construction**. Without this arm the study cannot separate the correction from the estimator,
and reduces to a restatement of the Tier 2 finding.

| Arm | Limits per dimension $d$ | Isolates |
|---|---|---|
| **Oracle** | true quantiles $[F_d^{-1}(\alpha_{\text{dim}}/2),\; F_d^{-1}(1-\alpha_{\text{dim}}/2)]$ | Bonferroni alone (RQ1, RQ4) |
| **Empirical** | empirical quantiles at the same levels, from the training sample | the finite-sample penalty |
| **RBULT** | `RBULTControlChart` (arm B, `alpha_driven_filter=True`) | the method under test |

**Oracle vs $\alpha_{\text{sys}}$** answers RQ1.
**RBULT vs Oracle** answers RQ2 and RQ3.
**Empirical vs Oracle** separates "finite sample" from "this particular estimator".

Arm A (`alpha_driven_filter=False`) is run as a **fourth arm on the reduced grid only**
($D \in \{5, 34\}$, $\rho \in \{0, 0.6\}$). The paper claims arm B is the better
configuration; that claim should rest on controlled evidence, not only on the eight real
datasets where the two were compared.

### 3.2 Factors

| Factor | Levels | Rationale |
|---|---|---|
| $D$ | 2, 5, 10, 34 | matches Tier 2 (Pump 5, MetroPT-3 7, Water Pump 10, TEP 34) |
| $\rho$ | 0, 0.3, 0.6, 0.9 | equicorrelation; Bonferroni's conservativeness depends on dependence, and TEP's 34 channels are strongly correlated |
| Marginal | Gaussian, Lognormal | Gaussian matches the theory exactly; lognormal is skewed and heavy-tailed, RBULT's actual target domain — and §1.2 predicts the width/level relation differs sharply between them |
| $\alpha_{\text{sys}}$ | 0.05 | 0.01 as a secondary sweep on a reduced grid |

$4 \times 4 \times 2 = 32$ cells $\times$ 3 arms $\times$ 1,000 replications.

Data generation: draw $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \Sigma)$ with
$\Sigma_{ij} = \rho$ for $i \ne j$, $1$ on the diagonal (positive semi-definite for all
$\rho \ge 0$). For non-Gaussian marginals apply a Gaussian copula: transform
$u_d = \Phi(z_d)$ then $x_d = F_d^{-1}(u_d)$. **The dependence structure is preserved and the
marginal quantiles remain known in closed form**, which is what keeps the oracle exact.

### 3.3 Protocol — held-out evaluation

Each replication:

1. **Train.** Generate $N_{\text{train}}$ in-control samples, stream them to the chart in
   chunks of $k$, establishing $[L_d, R_d]$.
2. **Evaluate.** Generate $N_{\text{eval}}$ **fresh** in-control samples from the same
   distribution and score them against the frozen limits.

Evaluating on held-out data is deliberate. Tier 2's headline coverage is in-sample — final
limits applied retrospectively to the data that produced them. Here the separation is
structural, so the FAR estimate is unbiased by construction and the study does not inherit
the flaw it is meant to examine.

Base configuration: $N_{\text{train}} = 10{,}000$, $N_{\text{eval}} = 10{,}000$, $k = 500$.

### 3.4 Chunk-size sub-study (RQ5)

On a reduced grid ($D \in \{5, 34\}$, $\rho \in \{0, 0.6\}$, Gaussian, 200 reps), sweep
$k \in \{100, 250, 500, 1000, 2000\}$ at fixed $N_{\text{train}}$. On TEP the final interval
width varied non-monotonically with $k$ (widths 62.98 / 31.22 / 34.32 / 36.10 / 45.37 at
$k = 100/150/300/600/1200$) with negligible RNG spread. This tests whether that is a property
of the estimator or of that dataset.

### 3.5 Detection sub-study (RQ6) — new, and the reason to run this at all

The first draft excluded faults on the grounds that the FWER claim concerns in-control
behaviour. That was right for arm A. It is wrong for arm B, because **detection is precisely
what arm B trades away**: $\text{ARL}_1$ degrades from $1.02$–$5.25$ to $3.00$–$31.14$, and
`exp_alpha_filter_ablation.py` records no AUC, so the size of the loss is currently unknown.
The in-control study alone would certify a configuration whose main cost it does not measure.

On the reduced grid, after training in-control, inject a known shift into $m$ of the $D$
dimensions and measure detection power at a **matched** in-control rate:

| Factor | Levels |
|---|---|
| shift size $\delta$ | $0.5\sigma$, $1\sigma$, $2\sigma$, $3\sigma$ |
| affected dimensions $m$ | 1, $\lceil D/4 \rceil$, $D$ |
| arms | Oracle, RBULT arm A, RBULT arm B |

Reported as power at matched FAR, plus $\text{ARL}_1$ and AUC. Matching the in-control rate
before comparing power is what makes the comparison fair — an arm with a wider interval
otherwise looks better on false alarms and worse on power for the same single reason.

The oracle here is the ceiling: it is the most powerful test achievable at that nominal
level under this model. **RBULT's power divided by the oracle's is the quantity the paper
currently cannot state.**

## 4. Metrics

Per replication, per arm:

| Metric | Definition | Target |
|---|---|---|
| `far_dim_d` | fraction of eval samples outside $[L_d, R_d]$, per $d$ | $\alpha_{\text{dim}}$ |
| `far_dim_mean` | mean over $d$ | $\alpha_{\text{dim}}$ |
| `far_dim_ratio` | `far_dim_mean` $\div\ \alpha_{\text{dim}}$ | $1$ — **the headline number** |
| `far_joint` | fraction outside the hyper-rectangle $\prod_d [L_d, R_d]$ | $\le \alpha_{\text{sys}}$ |
| `width_d` | $R_d - L_d$ | — |
| `efficiency` | `width_d` / oracle `width_d`, averaged over $d$ | $\approx 1$ |
| `power` *(§3.5 only)* | detection rate at matched in-control FAR | vs oracle |

`far_dim_ratio` is promoted to the headline because under arm B it is the metric that fails,
and `far_joint` is the metric that passes trivially. Reporting only the latter would repeat
the error this revision exists to correct.

## 5. Analysis plan

For each cell, across the 1,000 replications:

- mean `far_joint` with a Monte Carlo 95% CI
- **two-sided** assessment of $\mathbb{E}[\texttt{far\_dim\_mean}]$ against
  $\alpha_{\text{dim}}$ — the original one-sided test would pass an arbitrarily conservative
  chart, which is the failure mode now in play
- the ratio $\mathbb{E}[\texttt{far\_dim\_ratio}]$, the synthetic analogue of the
  $0.004$–$0.36$ undershoot measured on real data
- the decomposition of the joint margin into a Bonferroni component (oracle's
  $\alpha_{\text{sys}} - \texttt{far\_joint}$) and an estimator component (RBULT's margin
  minus the oracle's)
- `efficiency`, so a low FAR bought by a wide interval is visible
- `power` / oracle `power` on the reduced grid

### Interpretation, fixed in advance

Committing to these readings now prevents rationalising whatever comes out. The table is
rewritten for the arm-B question; rows are keyed on the **per-dimension** ratio, since the
joint criterion is expected to pass in every cell.

| Oracle joint FAR | RBULT `far_dim_ratio` | Reading |
|---|---|---|
| $\le \alpha_{\text{sys}}$ | $\approx 1$ | Correction and estimator both sound. The over-conservatism seen on real data is driven by non-stationarity, not by the method |
| $\le \alpha_{\text{sys}}$ | $\ll 1$ **with efficiency $\approx 1$** | The undershoot comes from **tail shape**, not width — the filter's quantile target is misplaced, and is correctable without widening (§1.2) |
| $\le \alpha_{\text{sys}}$ | $\ll 1$ **with efficiency $\gg 1$** | The estimator is simply too wide. Joint FAR passes for the wrong reason and the paper must say so; the detection loss in §3.5 is the price |
| $\le \alpha_{\text{sys}}$ | $\gg 1$ | Arm B's real-data behaviour does not reproduce under control — would mean the eight datasets, not the method, produced it |
| $> \alpha_{\text{sys}}$ | any | The correction itself is insufficient as applied — would require revisiting the FWER argument |

Given `far_dim_ratio` of $0.004$–$0.36$ and efficiency of $1.01$–$1.58$ on real data,
**row 3 is the outcome I expect, with row 2 contributing on the heavy-tailed marginals.**
Either way the paper gains a controlled statement of a limitation it currently cannot
quantify, which is more defensible than leaving a reviewer to find it.

An honest statement of what a pass would and would not buy: RQ1 passing tells us the union
bound holds where it is tested. It does not tell us the chart is well calibrated, and this
design is built so that the two cannot be confused.

## 6. Cost

The first draft estimated 40–60 min from an assumed 10 ms per chunk. Measurement has since
replaced that assumption and it was optimistic. From `results/latency_profile.csv`, RBULT at
$D = 34$ costs a **median** of 20 ms per chunk but a **mean** of 40–54 ms, because expansion
chunks are far more expensive than steady-state ones. Each replication here streams only 20
chunks, so nearly all of them are early-stream expansion chunks and the mean is the relevant
figure — not the median.

| Component | Estimate |
|---|---|
| Base study, $D = 34$ cells (8 of 32) | 8 × 1,000 reps × 20 chunks × ~50 ms ≈ **2.2 h** |
| Base study, remaining 24 cells | ≈ 1 h |
| Detection sub-study (§3.5) | ≈ 1 h |
| **Total, single-threaded** | **≈ 4 h** |

Roughly 4x the original estimate. The oracle and empirical arms are negligible by comparison.
Run `--quick` (100 reps, ~25 min) first to see the direction; the full 1,000 is for the
reported numbers. The 2-at-a-time parallelism used elsewhere in this repo roughly halves it.

## 7. Threats to validity

- **Equicorrelation is a simplification.** Real covariance is not exchangeable. It isolates
  the effect of dependence strength cleanly, which is the point, but conclusions about
  *specific* datasets do not follow. A factor-model covariance would be the natural extension.
- **The Gaussian copula fixes the dependence family.** Tail dependence differs under other
  copulas, and tail behaviour is exactly what RBULT estimates. A t-copula arm would test this
  and is the first extension I would add. This matters more under arm B than it did under
  arm A, because arm B's threshold is itself a tail quantile estimate.
- **Stationary and i.i.d. by construction.** Real streams are neither, and non-stationarity
  inflates RBULT's intervals substantially. This study therefore gives an *optimistic* bound
  on real-world behaviour — it cannot explain the whole Tier 2 gap, and should not be
  presented as if it does.
- **The P-square threshold estimator is itself approximate.** Arm B's $\theta$ comes from a
  streaming quantile estimate at $1 - \alpha_{\text{dim}}$, verified to within $0.66\%$ of the
  exact quantile in isolation. At $D = 34$, $\alpha_{\text{dim}} = 0.00147$, so the estimate
  sits far into the tail where P-square has fewest markers. Part of any measured overshoot may
  be P-square error rather than the design of the filter; the empirical arm does not separate
  this, and an exact-quantile variant of arm B on the reduced grid would.
- **RNG seeding is required** for this study to be reproducible; Tier 2 currently has none.
  Seed per replication as `seed = base + rep_index` and record it.

## 8. Deliverables

- `experiments/exp_synthetic_fwer.py`
- `results/synthetic_fwer_results.csv` — one row per (cell, arm, replication)
- `results/synthetic_fwer_report.md` — cell summaries, CIs, the decomposition table
- Three figures: joint FAR vs $D$ by arm (one panel per $\rho$); `far_dim_ratio` vs $D$;
  power vs $\delta$ against the oracle ceiling
