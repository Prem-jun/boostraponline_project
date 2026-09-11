"""
How many dimensions does a real fault actually touch?
=====================================================

Decides whether relaxing FWER to k-FWER is worth implementing. The proposal is to stop
requiring the hyper-rectangle to cover every dimension and instead tolerate a fraction of
dimensions being out -- controlling P(more than k dimensions falsely flagged) <= alpha_sys
instead of P(at least one). Lehmann & Romano (2005) give the generalized Bonferroni that
does this under arbitrary dependence:

    alpha_dim = k * alpha_sys / D

With k = ceil(kappa * D) the correction stops shrinking with D: alpha_dim -> kappa *
alpha_sys, which is the whole attraction, since alpha_dim shrinking as 1/D is the root of
the joint-coverage decay we have been chasing.

The change has two halves that push ARL1 in OPPOSITE directions:

  (a) alpha_dim grows by a factor of k, so the per-dimension interval NARROWS   -> helps
  (b) the alarm needs k dimensions instead of 1, so it is HARDER to trigger     -> hurts

Which wins depends entirely on how many dimensions a fault touches, and that has never
been measured. If faults are sparse (one sensor), (b) dominates and the proposal is dead:
at D = 34, kappa = 0.2 needs 7 simultaneous dimensions and a single-sensor fault would
never alarm at all.

Method -- deliberately chart-independent, so the answer does not depend on RBULT's
estimator or on which arm is in use:

  1. Split chunks into in-control (label sum == 0) and out-of-control by the same labels
     the benchmarks use.
  2. Fit per-dimension reference limits as empirical quantiles at
     (alpha_dim/2, 1 - alpha_dim/2), from the FIRST HALF of the in-control chunks only.
  3. Score the held-out in-control chunks and all out-of-control chunks: per chunk, count
     how many dimensions have at least C = ceil(0.05 k) violating samples.
  4. Report that count's distribution -- the headline -- and then sweep the alarm rule
     over k to get detection rate and false alarm rate for each candidate kappa.

Step 2 uses a held-out split because fitting and scoring on the same in-control data would
understate the false alarm rate, which is the error the in-sample coverage figures in
Tier 2 already make.

Each kappa is evaluated with ITS OWN alpha_dim, not a shared one. Testing the alarm rule
at a fixed alpha_dim would measure only half (b) of the change and would make the proposal
look strictly worse than it is.
"""

import os
import sys
import io
import math
import contextlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.exp_alpha_filter_ablation import load

_buf = io.StringIO()

ALPHA_SYS = 0.05
CHUNK_ALARM_RATE = 0.05
RUN_LENGTH = 600   # TEP simulation run length, before differencing

DATASETS = [
    ('AI4I 2020', 'ai4i', 100, False),
    ('MetroPT-3', 'metropt3', 1000, False),
    ('Industrial Pump', 'pump', 200, False),
    ('Water Pump', 'waterpump', 500, False),
    ('TEP Mode 1', 'tep1', 600, True),
    ('TEP Mode 3', 'tep3', 600, True),
    ('TEP Mode 4', 'tep4', 600, True),
    ('TEP Mode 5', 'tep5', 600, True),
]

# The rule is parameterised by k directly, not by kappa, because kappa cannot express the
# baseline: at D = 34, ceil(0.05 * 34) = 2, so no kappa on a coarse grid yields k = 1.
#
# k = 1 IS the current rule -- alpha_dim = 1 * alpha_sys / D is exactly Bonferroni, and
# "at least one dimension flagged" is exactly the present any_ooc aggregation. Every other
# k is the proposal. k = D is the opposite extreme, requiring every dimension at once, and
# is included only as an endpoint.
def k_grid(D):
    ks = [1, 2] + [max(1, math.ceil(f * D)) for f in (0.05, 0.10, 0.20, 0.50)] + [D]
    return sorted(set(k for k in ks if 1 <= k <= D))


def within_run_difference(df, features, label_col, run_length=RUN_LENGTH):
    """First-order difference inside each simulation run, never across runs -- the same
    transform exp_tep_benchmark applies. Each run loses its first sample."""
    n_runs = len(df) // run_length
    blocks = []
    for i in range(n_runs):
        blk = df.iloc[i * run_length:(i + 1) * run_length]
        d = blk[features].diff().iloc[1:]
        d[label_col] = blk[label_col].iloc[1:].values
        blocks.append(d)
    return pd.concat(blocks, ignore_index=True)


def chunk_index(df, k, label_col):
    """Return (chunk slices, labels)."""
    n = int(np.ceil(len(df) / k))
    sl = [(i * k, min((i + 1) * k, len(df))) for i in range(n)]
    lab = [1 if df.iloc[a:b][label_col].sum() > 0 else 0 for a, b in sl]
    return sl, np.array(lab)


def flagged_counts(df, features, sl, fit_rows, alpha_dim, C):
    """Per chunk, how many dimensions have >= C violating samples against limits fitted on
    `fit_rows` at level alpha_dim. Returns an array of counts, one per chunk."""
    lo, hi = {}, {}
    for f in features:
        v = df[f].values[fit_rows]
        v = v[~np.isnan(v)]
        if v.size < 2:
            lo[f], hi[f] = -np.inf, np.inf
            continue
        lo[f], hi[f] = np.quantile(v, [alpha_dim / 2, 1 - alpha_dim / 2])

    counts = np.zeros(len(sl), dtype=int)
    arr = {f: df[f].values for f in features}
    for ci, (a, b) in enumerate(sl):
        n_flag = 0
        for f in features:
            seg = arr[f][a:b]
            seg = seg[~np.isnan(seg)]
            if seg.size == 0:
                continue
            if int(np.sum((seg < lo[f]) | (seg > hi[f]))) >= C:
                n_flag += 1
        counts[ci] = n_flag
    return counts


def analyse(name, key, k, do_diff):
    with contextlib.redirect_stdout(_buf):
        df, features, label_col = load(key)
    if do_diff:
        df = within_run_difference(df, features, label_col)
        # Differencing costs one sample per run, so runs are now RUN_LENGTH - 1 long. The
        # chunk size has to follow, or chunk boundaries drift against run boundaries and
        # almost every chunk straddles two runs. At k = 600 on differenced 599-sample runs
        # that collapsed the in-control count from 100 to 5/4/1/3 across the four modes and
        # made the false-alarm column look unusable -- a bug in this script, not a property
        # of the dataset. exp_tep_benchmark.py already passes k = 599 for its differenced
        # runs; this matches it.
        k = RUN_LENGTH - 1

    D = len(features)
    C = max(1, int(math.ceil(CHUNK_ALARM_RATE * k)))
    sl, lab = chunk_index(df, k, label_col)

    ic_idx = np.where(lab == 0)[0]
    ooc_idx = np.where(lab == 1)[0]
    if len(ic_idx) < 4:
        print(f'  SKIPPED — only {len(ic_idx)} in-control chunks, cannot split fit/eval')
        return None, None

    # fit on the first half of the in-control chunks, evaluate on the rest
    split = len(ic_idx) // 2
    fit_chunks, eval_ic = ic_idx[:split], ic_idx[split:]
    fit_rows = np.concatenate([np.arange(sl[c][0], sl[c][1]) for c in fit_chunks])

    rows, dist = [], None
    for kk in k_grid(D):
        alpha_dim = kk * ALPHA_SYS / D
        cnt = flagged_counts(df, features, sl, fit_rows, alpha_dim, C)
        det = float(np.mean(cnt[ooc_idx] >= kk)) if len(ooc_idx) else np.nan
        far = float(np.mean(cnt[eval_ic] >= kk)) if len(eval_ic) else np.nan
        rows.append(dict(dataset=name, D=D, chunk_k=k, differenced=do_diff,
                         n_ic_eval=len(eval_ic), n_ooc=len(ooc_idx),
                         kappa=kk / D, k_required=kk, alpha_dim=alpha_dim,
                         is_current_rule=(kk == 1),
                         detect_rate=det, chunk_far=far, youden=det - far,
                         mean_dims_flagged_ooc=float(np.mean(cnt[ooc_idx])) if len(ooc_idx) else np.nan,
                         mean_dims_flagged_ic=float(np.mean(cnt[eval_ic])) if len(eval_ic) else np.nan))
        if kk == 1:
            # the headline distribution, measured at the current Bonferroni level
            dist = dict(dataset=name, D=D, n_ooc=len(ooc_idx), n_ic_eval=len(eval_ic),
                        frac_ooc_zero=float(np.mean(cnt[ooc_idx] == 0)),
                        frac_ooc_one=float(np.mean(cnt[ooc_idx] == 1)),
                        median_dims=float(np.median(cnt[ooc_idx])),
                        p90_dims=float(np.percentile(cnt[ooc_idx], 90)),
                        max_dims=int(cnt[ooc_idx].max()),
                        median_frac=float(np.median(cnt[ooc_idx])) / D)
    return rows, dist


if __name__ == '__main__':
    all_rows, all_dist = [], []
    for name, key, k, dd in DATASETS:
        k_used = (RUN_LENGTH - 1) if dd else k
        print(f'\n=== {name} (k={k_used}{", differenced" if dd else ""}) ===', flush=True)
        rows, dist = analyse(name, key, k, dd)
        if rows is None:
            continue
        all_rows += rows
        all_dist.append(dist)
        print(f"  fault chunks: {dist['n_ooc']}, dimensions flagged per fault chunk — "
              f"median {dist['median_dims']:.0f}/{dist['D']} "
              f"({dist['median_frac']*100:.0f}%), p90 {dist['p90_dims']:.0f}, "
              f"max {dist['max_dims']}", flush=True)
        print(f"  {'k':>4} {'k/D':>6} {'alpha_dim':>10} {'detect':>8} {'FAR':>8} {'det-FAR':>8}")
        for r in rows:
            tag = '  <- current rule' if r['is_current_rule'] else ''
            print(f"  {r['k_required']:>4} {r['kappa']:>6.2f} {r['alpha_dim']:>10.5f} "
                  f"{r['detect_rate']:>7.1%} {r['chunk_far']:>7.1%} {r['youden']:>+8.3f}{tag}", flush=True)

    os.makedirs('results', exist_ok=True)
    sweep = pd.DataFrame(all_rows)
    sweep.to_csv('results/fault_dimensionality_sweep.csv', index=False)
    pd.DataFrame(all_dist).to_csv('results/fault_dimensionality.csv', index=False)
    print('\nwrote results/fault_dimensionality.csv and results/fault_dimensionality_sweep.csv')

    pd.set_option('display.width', 220)
    print('\n' + '=' * 100)
    print('Dimensions flagged per FAULT chunk (Bonferroni level, C = ceil(0.05k)):')
    print(pd.DataFrame(all_dist).round(3).to_string(index=False))
    print('\nAlarm-rule sweep — detect minus FAR, higher is better (k = 1 is the current rule):')
    print(sweep.pivot_table(index=['dataset', 'D'], columns='k_required',
                            values='youden').round(3).to_string())
    print('\nBest k per dataset vs the current rule:')
    for ds, g in sweep.groupby('dataset'):
        cur = g[g.is_current_rule].iloc[0]
        best = g.loc[g.youden.idxmax()]
        print(f"  {ds:<16} current k=1: detect {cur.detect_rate:6.1%} FAR {cur.chunk_far:6.1%}"
              f"   |  best k={int(best.k_required):<3} detect {best.detect_rate:6.1%} FAR {best.chunk_far:6.1%}"
              f"   |  gain {best.youden - cur.youden:+.3f}")
