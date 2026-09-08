# How many dimensions does a fault touch, and would k-FWER help?

Measured with `experiments/exp_fault_dimensionality.py`. Reference limits are empirical
quantiles fitted on the **first half of the in-control chunks only** and evaluated on the
held-out remainder, so the false alarm figures are not in-sample. The measurement is
deliberately chart-independent: it uses empirical quantiles, not RBULT, so the answer does
not depend on which arm is in use.

## The proposal under test

Replace FWER control — $P(\text{at least one dimension falsely flagged}) \le \alpha_{\text{sys}}$ —
with **k-FWER**: $P(\text{more than } k \text{ dimensions falsely flagged}) \le \alpha_{\text{sys}}$.
Lehmann & Romano (2005) give the generalized Bonferroni that achieves this under arbitrary
dependence, $\alpha_{\text{dim}} = k\,\alpha_{\text{sys}}/D$, so no new assumption is needed.

$k = 1$ **is the current rule**: $\alpha_{\text{dim}} = \alpha_{\text{sys}}/D$ is exactly
Bonferroni, and "at least one dimension flagged" is exactly the present `any_ooc`
aggregation. Every $k > 1$ is the proposal.

The change has two halves that push detection in opposite directions:

| half | effect |
|---|---|
| (a) $\alpha_{\text{dim}}$ grows $k$-fold, so the per-dimension interval **narrows** | helps |
| (b) the alarm needs $k$ dimensions instead of 1, so it is **harder to trigger** | hurts |

Both are applied together below. Testing (b) at a fixed $\alpha_{\text{dim}}$ would measure
only the harmful half.

## 1. Fault dimensionality, at the level the chart actually uses

Dimensions flagged per fault chunk, at $\alpha_{\text{dim}} = \alpha_{\text{sys}}/D$
(Bonferroni) with the chunk rule $C = \lceil 0.05k \rceil$:

| Dataset | $D$ | fault chunks | flag **0** dims | flag exactly 1 | median | p90 | max | median as % of $D$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AI4I 2020 | 5 | 94 | 3.2% | 22.3% | 2 | 3 | 4 | 40% |
| MetroPT-3 | 7 | 35 | **85.7%** | 2.9% | **0** | 1.6 | 3 | 0% |
| Water Pump | 10 | 36 | 0.0% | 0.0% | **9** | 10 | 10 | **90%** |
| TEP Mode 1 | 34 | 2891 | 30.4% | 9.5% | 3 | 8 | 15 | 9% |
| TEP Mode 3 | 34 | 2891 | 22.7% | 12.1% | 3 | 13 | 18 | 9% |

**Faults are sparse, not dense** — median 3 of 34 dimensions on TEP, and on MetroPT-3 the
majority of fault chunks flag *no* dimension at all at this level. Only Water Pump is dense.

This corrects a reading taken from an earlier version of this measurement that reported
23–25 of 34 dimensions on TEP. That version scored every dataset at
$\alpha_{\text{dim}} = 0.05$ rather than at each rule's own level; at $34\times$ the
Bonferroni level far more dimensions flag, and the number said nothing about the regime the
chart operates in. Dimensionality is meaningful only relative to a stated level.

## 2. Sweep over $k$ — detection and false alarms together

| Dataset | $D$ | rule | $\alpha_{\text{dim}}$ | detect | chunk FAR |
|---|---:|---|---:|---:|---:|
| MetroPT-3 | 7 | $k=1$ *(current)* | 0.00714 | 14.3% | 3.4% |
| | | **$k=2$** | 0.01429 | **57.1%** | 3.9% |
| | | $k=4$ | 0.02857 | 37.1% | 1.8% |
| | | $k=7$ | 0.05000 | 0.0% | 0.0% |
| Water Pump | 10 | $k=1$ *(current)* | 0.00500 | 100.0% | **77.8%** |
| | | $k=2$ | 0.01000 | 100.0% | 43.8% |
| | | **$k=5$** | 0.02500 | **100.0%** | **6.4%** |
| | | $k=10$ | 0.05000 | 72.2% | 0.5% |
| TEP Mode 1 | 34 | **$k=1$ *(current)*** | 0.00147 | **69.6%** | 0.0%¹ |
| | | $k=2$ | 0.00294 | 62.1% | 0.0%¹ |
| | | $k=7$ | 0.01029 | 37.8% | 0.0%¹ |
| | | $k=34$ | 0.05000 | 0.0% | 0.0%¹ |
| TEP Mode 3 | 34 | **$k=1$ *(current)*** | 0.00147 | **77.3%** | 0.0%¹ |
| | | $k=2$ | 0.00294 | 66.8% | 0.0%¹ |
| | | $k=7$ | 0.01029 | 45.8% | 0.0%¹ |
| AI4I 2020 | 5 | $k=1$ *(current)* | 0.01000 | 96.8% | 100.0%¹ |
| | | $k=5$ | 0.05000 | 21.3% | 0.0%¹ |

¹ Estimated from **2–3 in-control chunks**. See §4.

## 3. The finding

**k-FWER helps only where the current rule is false-alarm-limited, never where it is
detection-limited.**

- **Water Pump** is the clear case. $k=1$ detects everything but alarms on 78% of in-control
  chunks — useless as a chart. $k=5$ keeps detection at 100% and cuts the false alarm rate to
  6.4%. The gain is entirely in false alarms; detection was never the problem.
- **MetroPT-3** is the case that matches the original motivation. $k=2$ raises detection from
  14.3% to 57.1% at essentially unchanged FAR. Note the driver: raising $k$ alone can only
  *lower* detection, so the $4\times$ gain comes from half (a), the doubled
  $\alpha_{\text{dim}}$ narrowing the interval — not from the relaxed alarm rule.
- **TEP**, the high-$D$ case the proposal was designed for, shows **no gain at all**.
  Detection falls monotonically with $k$ (69.6% → 62.1% → 51.2% → 37.8% → 1.7% → 0%) while
  the measured FAR is already 0. When there is no false-alarm budget left to spend, a
  stricter rule can only cost detection.

So the proposal is sound, and it addresses a real defect — but not the one it was aimed at.
It does not fix high-$D$ behaviour. It fixes charts that alarm too often, and Water Pump is
the only unambiguous instance in the suite.

## 4. Limitations, and they are severe

- **Three of eight datasets could not be evaluated at all.** Industrial Pump has 0 in-control
  chunks, TEP Mode 4 has 1 and TEP Mode 5 has 3 — too few to split into fit and evaluation
  halves.
- **The false alarm column is unusable on AI4I and TEP.** After the split, AI4I and TEP
  Mode 1 leave 3 held-out in-control chunks and TEP Mode 3 leaves 2. TEP's "0.0% FAR" is 0/3
  and 0/2. The conclusion that $k=1$ is optimal on TEP therefore rests on the detection
  column alone, where it is close to tautological: with no measurable false alarms, a
  stricter rule has nothing to buy. **A genuine TEP verdict needs in-control data this
  benchmark does not contain.**
- Only MetroPT-3 (741 held-out in-control chunks) and Water Pump (203) support both columns.
  The two conclusions worth carrying forward come from those two datasets.
- The reference limits are empirical quantiles, not RBULT. This isolates the rule from the
  estimator deliberately, but it means the numbers are an **upper bound** on what RBULT would
  achieve — RBULT's intervals are 1.01–1.58x wider than the oracle under arm B, so its
  detection would be lower at every $k$.

## 5. What follows

$k$ should be a parameter, not a constant, and its value is dataset-dependent: the best $k$
measured here is 1 (TEP), 2 (MetroPT-3) and 5 (Water Pump). A single fixed $\kappa = k/D$
would be wrong on at least one dataset in the suite.

Before implementing, note that half (a) carries the gain on MetroPT-3 and half (b) carries it
on Water Pump. If the aim is detection rather than false-alarm control, **the alternative
worth testing first is Benjamini–Hochberg FDR** in place of Bonferroni: it is adaptive, far
less conservative at large $D$, and keeps the "one dimension is enough" alarm rule that TEP
needs.
