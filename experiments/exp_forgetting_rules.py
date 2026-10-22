"""
Forgetting rules for an expanding control limit.

The problem being tested
------------------------
RBULT's limits move one way: a chunk can push a boundary out, nothing pulls it
back. On a stationary stream that is harmless -- the boundary converges and the
false alarm rate settles slightly below nominal. The damage shows on the most
ordinary SPC scenario there is, a process that shifts and is then repaired:

    measured on Normal, D = 5, k = 200, shift of +3 sigma over chunks 100-139

    chunks 50-99    in control      width 5.46
    chunks 100-139  shifted +3σ     width 8.79
    chunks 170-199  REPAIRED        width 10.12   <- 1.85x wider, permanently

    violation rate, first +3σ fault      3.50%
    violation rate, identical later one  0.02%    <- 175x less visible

The first fault widens the limits far enough to contain itself, so the chart
goes blind to its own failure mode. ARL_0 then grows with age instead of
holding at a design value, which is the one property a control chart is
supposed to have.

What this script varies
-----------------------
Only the aggregation rule that turns per-chunk tail estimates into the standing
boundary. Every rule is fed the SAME per-chunk estimate -- the chunk's own
empirical alpha_dim/2 and 1 - alpha_dim/2 quantiles -- so differences are
attributable to forgetting and not to the estimator underneath.

    monotone      L = min(L, L_new), R = max(R, R_new)        <- RBULT today
    ewma-LAM      L = (1-lam) L + lam L_new                   <- exponential forgetting
    window-W      quantile over the last W chunk estimates    <- sliding window
    chunk-only    L = L_new                                   <- no memory, a floor

`chunk-only` is included as the degenerate end of the scale: it forgets
everything, so it recovers instantly and is also the noisiest.

Scenarios
---------
    stationary   in control throughout            -> is FAR on target?
    shift-return shift at 100, repaired at 140    -> does the limit come back?
    repeat       two identical faults far apart   -> is the second still seen?

Output
------
results/forgetting_rules_results.csv
results/forgetting_rules_comparison.md
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEED = 99
ALPHA_SYS = 0.05
D = 5
CHUNK_SIZE = 200
N_CHUNKS = 300
SHIFT = 3.0
WARMUP = 20              # chunks excluded from scoring for every rule

ALPHA_DIM = ALPHA_SYS / D
P_TAIL = ALPHA_DIM / 2.0

# A '+c' suffix applies the bias correction described below.
RULES = ['monotone', 'ewma-0.05', 'ewma-0.10', 'ewma-0.20',
         'ewma-0.05+c', 'ewma-0.10+c', 'ewma-0.20+c',
         'window-10', 'window-25', 'window-50', 'chunk-only']

# Why the correction is needed. At k = 200 and p = 0.005, k*p = 1, so a chunk's
# empirical p-quantile is essentially its minimum. The sampling distribution of
# that order statistic is skewed, and its MEAN sits 0.156 inside the true
# quantile (-2.420 against -2.576 on a standard normal). Averaging chunk
# estimates -- which is what EWMA does -- inherits that inward bias and yields
# limits that are systematically too narrow. Asking each chunk for the p/2
# quantile instead cancels it almost exactly (-2.582 against -2.576). The
# window rules take a min/max over the window rather than an average, so they
# are not affected and keep the uncorrected target.
BIAS_CORRECTION = 0.5

OUT_CSV = 'results/forgetting_rules_results.csv'
OUT_MD = 'results/forgetting_rules_comparison.md'


def scenarios() -> dict:
    """mu(chunk index) for each scenario, plus the segments to score."""
    return {
        'stationary': (
            lambda i: 0.0,
            {'in_control': [(WARMUP, N_CHUNKS)]},
        ),
        'shift-return': (
            lambda i: SHIFT if 100 <= i < 140 else 0.0,
            {'before': [(WARMUP, 100)], 'fault': [(100, 140)],
             'after_repair': [(150, N_CHUNKS)]},
        ),
        'repeat': (
            lambda i: SHIFT if (100 <= i < 140 or 240 <= i < 280) else 0.0,
            {'before': [(WARMUP, 100)], 'fault_1': [(100, 140)],
             'between': [(150, 240)], 'fault_2': [(240, 280)]},
        ),
    }


class Boundary:
    """One rule, applied per feature. Holds only what the rule needs."""

    def __init__(self, rule: str):
        self.rule = rule
        self.L = None
        self.R = None
        self.histL: list = []
        self.histR: list = []
        self.corrected = rule.endswith('+c')
        base = rule[:-2] if self.corrected else rule
        self.base = base
        if base.startswith('ewma-'):
            self.lam = float(base.split('-')[1])
        elif base.startswith('window-'):
            self.W = int(base.split('-')[1])

    def update(self, lo: float, hi: float) -> None:
        if self.L is None:
            self.L, self.R = lo, hi
            self.histL, self.histR = [lo], [hi]
            return
        if self.base == 'monotone':
            self.L, self.R = min(self.L, lo), max(self.R, hi)
        elif self.base == 'chunk-only':
            self.L, self.R = lo, hi
        elif self.base.startswith('ewma-'):
            self.L = (1 - self.lam) * self.L + self.lam * lo
            self.R = (1 - self.lam) * self.R + self.lam * hi
        else:  # window
            self.histL.append(lo)
            self.histR.append(hi)
            del self.histL[:-self.W]
            del self.histR[:-self.W]
            # Outer envelope of the retained window: the window's own extremes.
            self.L, self.R = min(self.histL), max(self.histR)

    def state_values(self) -> int:
        if self.base.startswith('window-'):
            return len(self.histL) + len(self.histR) + 2
        return 2


def run(rule: str, mu_fn, segments: dict) -> dict:
    rng = np.random.default_rng(SEED)
    bounds = [Boundary(rule) for _ in range(D)]
    rows = []
    for i in range(N_CHUNKS):
        mu = mu_fn(i)
        block = rng.standard_normal((CHUNK_SIZE, D)) + mu
        # Score against the limits in force BEFORE this chunk (one-step-ahead).
        viol = 0
        widths = []
        ready = all(b.L is not None for b in bounds)
        if ready:
            for j, b in enumerate(bounds):
                v = block[:, j]
                viol += int(np.sum((v < b.L) | (v > b.R)))
                widths.append(b.R - b.L)
        rows.append(dict(i=i, mu=mu, ready=ready,
                         viol_pct=100.0 * viol / (CHUNK_SIZE * D) if ready else np.nan,
                         width=float(np.mean(widths)) if ready else np.nan))
        # Update with this chunk's own tail estimate.
        for j, b in enumerate(bounds):
            v = block[:, j]
            pt = P_TAIL * BIAS_CORRECTION if b.corrected else P_TAIL
            b.update(float(np.quantile(v, pt)),
                     float(np.quantile(v, 1.0 - pt)))

    df = pd.DataFrame(rows)
    out = {'rule': rule, 'state_values': sum(b.state_values() for b in bounds)}
    for name, spans in segments.items():
        m = np.zeros(len(df), dtype=bool)
        for a, b in spans:
            m[a:b] = True
        out[f'viol_{name}'] = float(np.nanmean(df.viol_pct[m]))
        out[f'width_{name}'] = float(np.nanmean(df.width[m]))
    return out


def main() -> None:
    oracle_w = float(stats.norm.ppf(1 - P_TAIL) - stats.norm.ppf(P_TAIL))
    rows = []
    for sname, (mu_fn, segments) in scenarios().items():
        for rule in RULES:
            r = run(rule, mu_fn, segments)
            r['scenario'] = sname
            r['oracle_width'] = round(oracle_w, 4)
            rows.append(r)
            print(f'[{sname:13s}] {rule:11s} state={r["state_values"]:4d}  '
                  + '  '.join(f'{k[5:]}={v:.3f}' for k, v in r.items()
                              if k.startswith('viol_')), flush=True)

    df = pd.DataFrame(rows)
    lead = ['scenario', 'rule', 'state_values', 'oracle_width']
    df = df[lead + [c for c in df.columns if c not in lead]]
    os.makedirs('results', exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f'\nwrote {OUT_CSV} ({len(df)} rows)')
    write_md(df, oracle_w)


def write_md(df: pd.DataFrame, oracle_w: float) -> None:
    L = ['# Forgetting rules for an expanding control limit\n']
    L.append(f'Normal, D = {D}, k = {CHUNK_SIZE}, {N_CHUNKS} chunks, shift = +{SHIFT} sigma, '
             f'alpha_sys = {ALPHA_SYS} with Bonferroni so alpha_dim = {ALPHA_DIM}. '
             f'First {WARMUP} chunks excluded from scoring. Seed {SEED}.\n')
    L.append(f'Every rule is fed the same per-chunk tail estimate and differs only in how '
             f'it aggregates. Nominal violation rate is **{100*ALPHA_DIM:.2f}%**; the '
             f'oracle interval width is **{oracle_w:.3f}**.\n')

    st = df[df.scenario == 'stationary']
    L.append('\n## 1. Stationary stream -- is the rule calibrated?\n')
    L.append(f'| Rule | violation % (target 1.00) | width (oracle {oracle_w:.3f}) | state |')
    L.append('|---|---:|---:|---:|')
    for _, r in st.iterrows():
        L.append(f'| {r.rule} | {r.viol_in_control:.3f} | {r.width_in_control:.3f} '
                 f'| {r.state_values:.0f} |')

    sr = df[df.scenario == 'shift-return']
    L.append('\n## 2. Shift at chunk 100, repaired at 140 -- does the limit come back?\n')
    L.append('| Rule | width before | width during fault | width after repair | '
             'recovery (after/before) | detection during fault |')
    L.append('|---|---:|---:|---:|---:|---:|')
    for _, r in sr.iterrows():
        L.append(f'| {r.rule} | {r.width_before:.3f} | {r.width_fault:.3f} | '
                 f'{r.width_after_repair:.3f} | **{r.width_after_repair/r.width_before:.2f}x** '
                 f'| {r.viol_fault:.3f}% |')
    L.append('\n`recovery` of 1.00 means the limit returned exactly to its pre-fault width. '
             'Above 1.00 means permanent inflation.\n')

    rp = df[df.scenario == 'repeat']
    L.append('\n## 3. Two identical faults -- is the second one still visible?\n')
    L.append('| Rule | violation, fault 1 | violation, fault 2 | retained sensitivity |')
    L.append('|---|---:|---:|---:|')
    for _, r in rp.iterrows():
        ratio = r.viol_fault_2 / r.viol_fault_1 if r.viol_fault_1 else np.nan
        L.append(f'| {r.rule} | {r.viol_fault_1:.3f}% | {r.viol_fault_2:.3f}% | '
                 f'**{ratio:.2f}x** |')
    L.append('\n`retained sensitivity` of 1.00 means the second fault is as visible as the '
             'first. Below 1.00 means the chart went blind to its own failure mode.\n')

    with open(OUT_MD, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print(f'wrote {OUT_MD}')


if __name__ == '__main__':
    main()
