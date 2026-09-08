"""
Should the boundaries be allowed to contract?
=============================================

RBULT's limits are monotone: they widen and never narrow. That is not forced by the
mathematics. The tail bootstrap already returns inward estimates sometimes, and two
explicit clamps in `_run_expansion_loop` discard them:

    # Prevent shrinking
    if self.exp_r < expandR: self.exp_r = expandR

Monotonicity buys guaranteed non-decreasing coverage, genuinely O(D) state and no
oscillation. It costs the ability to recover from a single bad chunk -- one spike that
passes the filter widens the interval permanently -- and it is why coverage saturates near
100% on every Tier 2 dataset and stops discriminating.

Three arms:

  A  monotone (current default)
  B  allow_contraction        -- clamps removed
  C  allow_contraction + contract_every_chunk

B alone is weaker than it sounds. `_run_expansion_loop` runs only on chunks that already
expanded, so B can partly undo the SAME chunk's expansion but can never contract during a
quiet stretch. C runs the tail estimation on every chunk, which is what makes contraction a
mechanism rather than a correction, at the cost of a histogram and a distribution fit per
chunk.

Tier 1 is not included: measured separately, its boundaries move 0-3 times in 100 chunks and
the bootstrap fires 0-5 times, so all three arms are bit-identical there. The mechanism only
engages on the multivariate streams.

RESULT: arms B and C are inert. All three are identical to the last decimal on AI4I and
MetroPT-3, with zero contraction steps even in arm C. The clamps are not what makes the
boundaries monotone -- there is an earlier gate that never opens.

`_run_expansion_loop` begins:

    difference_max = hist_data[-1] - hist_theo[-1]
    difference_min = hist_data[0]  - hist_theo[0]
    if difference_max > 0 or difference_min > 0:
        dif_expand = True
    else:
        dif_expand = False        # the while body never executes

A positive difference means the observed tail carries MORE mass than the fitted
distribution predicts -- evidence the interval is too NARROW. That is the only condition
that opens the loop. When the interval is too wide, which is the actual failure mode under
arm B of the alpha filter (efficiency 1.01-1.58, per-dimension FAR 3-250x below target),
the tail is under-populated, the difference is negative, and the loop is skipped entirely.
`contract_every_chunk` only forces entry into the enclosing `if`; `dif_expand` is still
False.

So the bootstrap does return inward estimates, and the clamps do discard them, but the
clamps are the second line of defence and never the binding one. Contraction is
unreachable by design: the trigger detects one direction of error only.

Allowing contraction therefore requires a new path, not the removal of a guard -- open the
loop on a negative difference and move the boundary toward the data. Note that when the
interval is too wide the tail bin [mu+3s, mu+4s] is typically EMPTY, so there is nothing to
bootstrap from and an inward target has to come from elsewhere (for instance relaxing
toward the chunk maximum at some rate). That is a forgetting mechanism, i.e. Paper 2 scope,
not an ablation of Paper 1.

This script is kept because it establishes the negative result and would detect any future
change that makes the clamps matter.

Reported together, because contraction trades them against each other: coverage and joint
coverage (what monotonicity protects), efficiency against an oracle width (what it costs),
and detection -- ARL1 and the chunk false alarm rate -- which is the reason to want it.
"""

import os
import sys
import io
import time
import contextlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from online_bootstrap.spc_rbult import RBULTControlChart
from experiments.exp_alpha_filter_ablation import DATASETS, load, oracle_widths

_buf = io.StringIO()

ARMS = [
    ('A_monotone', dict(allow_contraction=False, contract_every_chunk=False)),
    ('B_contract_on_expand', dict(allow_contraction=True, contract_every_chunk=False)),
    ('C_contract_every_chunk', dict(allow_contraction=True, contract_every_chunk=True)),
]


def run(df, features, label_col, k, arm_kw, seed=99):
    n_chunks = int(np.ceil(len(df) / k))
    labels = [1 if df.iloc[i * k:(i + 1) * k][label_col].sum() > 0 else 0
              for i in range(n_chunks)]
    np.random.seed(seed)
    t0 = time.perf_counter()
    widths = []
    with contextlib.redirect_stdout(_buf):
        chart = RBULTControlChart(features=features, minmax_flag=False, outlier_filter=True,
                                  alpha_sys=0.05, fwer_correction='bonferroni',
                                  alpha_driven_filter=True, **arm_kw)
        for i in range(n_chunks):
            chart.update_chunk(df.iloc[i * k:(i + 1) * k])
            b = chart.get_control_limits()
            widths.append(np.mean([b[f][1] - b[f][0] for f in features]))
        m = chart.compute_spc_metrics(true_labels=labels, sample_df=df)
    elapsed = time.perf_counter() - t0

    w = np.array(widths)
    d = np.diff(w)
    orc = oracle_widths(df, features, chart.alpha_dim)
    b = chart.get_control_limits()
    eff = np.mean([(b[f][1] - b[f][0]) / orc[f] for f in orc]) if orc else np.nan

    return {
        'coverage': m['overall_coverage_pct'], 'joint': m.get('joint_coverage_pct'),
        'preq_joint': m.get('prequential_joint_coverage_pct'),
        'chunk_far': m.get('false_alarm_rate', np.nan) * 100,
        'arl_0': m.get('arl_0'), 'arl_1': m.get('arl_1'),
        'n_detected_episodes': m.get('n_detected_episodes'),
        'final_width': float(w[-1]), 'max_width': float(w.max()),
        'efficiency_vs_oracle': eff,
        # how much contraction actually happened
        'shrink_steps': int((d < -1e-12).sum()), 'grow_steps': int((d > 1e-12).sum()),
        'total_shrink': float(-d[d < 0].sum()) if (d < 0).any() else 0.0,
        'net_from_peak_pct': float((w.max() - w[-1]) / w.max() * 100) if w.max() > 0 else 0.0,
        'latency_ms': m['avg_latency_ms'], 'latency_median_ms': m['latency_median_ms'],
        'total_time_sec': elapsed,
    }


if __name__ == '__main__':
    rows = []
    for name, key, k in DATASETS:
        print(f'\n=== {name} (k={k}) ===', flush=True)
        with contextlib.redirect_stdout(_buf):
            df, feats, label_col = load(key)
        for arm, kw in ARMS:
            r = run(df, feats, label_col, k, kw)
            r.update({'dataset': name, 'D': len(feats), 'chunk_k': k, 'arm': arm})
            rows.append(r)
            arl1 = '—' if pd.isna(r['arl_1']) else f"{r['arl_1']:.2f}"
            print(f"  {arm:<24} joint {r['joint']:6.2f}%  eff {r['efficiency_vs_oracle']:5.2f}"
                  f"  ARL1 {arl1:>6}  shrinks {r['shrink_steps']:4}"
                  f"  off peak {r['net_from_peak_pct']:5.1f}%  ({r['total_time_sec']:.0f}s)",
                  flush=True)
        del df

    out = pd.DataFrame(rows)[
        ['dataset', 'D', 'chunk_k', 'arm', 'coverage', 'joint', 'preq_joint', 'chunk_far',
         'arl_0', 'arl_1', 'n_detected_episodes', 'final_width', 'max_width',
         'efficiency_vs_oracle', 'shrink_steps', 'grow_steps', 'total_shrink',
         'net_from_peak_pct', 'latency_ms', 'latency_median_ms']]
    os.makedirs('results', exist_ok=True)
    out.to_csv('results/contraction_ablation.csv', index=False)
    print('\nwrote results/contraction_ablation.csv')

    pd.set_option('display.width', 250)
    for val in ['joint', 'efficiency_vs_oracle', 'arl_1', 'chunk_far', 'shrink_steps']:
        print(f'\n--- {val} ---')
        print(out.pivot_table(index=['dataset', 'D'], columns='arm', values=val,
                              dropna=False).round(3).to_string())
