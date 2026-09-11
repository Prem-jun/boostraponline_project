"""
Predicting the next chunk's extremes, with an oracle to score against
=====================================================================

"Where will the next chunk's extremes fall" is well posed for every distribution, unlike
"what is the population range", which has no answer when the support is unbounded. It is
also a problem with an exact solution when F is known: the maximum of k i.i.d. draws has
distribution F^k, so the bound breached with probability exactly alpha is

    R* = F^{-1}( (1 - alpha)^{1/k} )

That gives a genuine oracle, the same footing Tier 1 now has.

It also *is* an SPC control limit. A chunk breaches R* with probability alpha when the
process is in control, so a chart built on this target has chunk-level false alarm rate
alpha by construction -- the prediction problem and the control-chart problem are the same
problem, which the two framings in this project have been treating as separate.

Room to improve on the trivial baseline is real. The running max is not calibrated: its
breach rate is 1/(m+1), which starts above alpha and falls below it (0.091 at m=10, 0.010
at m=99), and it sits 8-25% wider than R* on the heavy-tailed distributions.

Four methods:

  oracle        F^{-1}((1-alpha)^{1/k}) from the known generating distribution -- the ceiling
  running_max   the trivial O(1) monotone baseline
  p2_chunk_max  P-square at level 1-alpha over the sequence of chunk maxima. O(1) state,
                distribution-free, and the natural estimator of this target: the quantity
                being predicted is the chunk maximum, so estimate its quantile directly
  rbult_armB    the chart as it stands, for reference

Every method is scored prequentially: the bound held after chunk m is scored against chunk
m+1, then updated. Reported against alpha = 0.05, so a calibrated method breaches on 5% of
chunks; lower is over-conservative, not better.
"""

import os
import sys
import io
import contextlib

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from online_bootstrap.spc_rbult import RBULTControlChart
from online_bootstrap.p2_quantile import P2Quantile
from experiments.exp_1d_noise_benchmark import generate_synthetic_1d_population

_buf = io.StringIO()

K = 100
N_CHUNKS = 500
N_REPS = 10          # independent streams, so breach rates get a usable standard error
ALPHA = 0.05
DISTS = {
    'F-Distribution': stats.f(dfn=5, dfd=10),
    'Uniform':        stats.uniform(loc=0.0, scale=100.0),
    'Wald':           stats.invgauss(mu=0.5, scale=2.0),
    'Gamma':          stats.gamma(a=2.0, scale=2.0),
    'Normal':         stats.norm(loc=0.0, scale=1.0),
}
# Skip the first chunks when scoring: every online method needs some history before its
# bound means anything, and including the warm-up would flatter the oracle alone.
BURN_IN = 10


def oracle_bounds(rv, n):
    lo = float(rv.ppf(1.0 - (1.0 - ALPHA / 2) ** (1.0 / K)))
    hi = float(rv.ppf((1.0 - ALPHA / 2) ** (1.0 / K)))
    return [(lo, hi)] * n


def running_max_bounds(chunks):
    out, lo, hi = [], np.inf, -np.inf
    for c in chunks:
        lo, hi = min(lo, c.min()), max(hi, c.max())
        out.append((lo, hi))
    return out


def p2_chunk_max_bounds(chunks):
    """Estimate the quantile of the chunk maximum directly, with O(1) state."""
    hi_est = P2Quantile(1.0 - ALPHA / 2)
    lo_est = P2Quantile(ALPHA / 2)
    out, seen_hi, seen_lo = [], [], []
    for c in chunks:
        hi_est.update(float(c.max()))
        lo_est.update(float(c.min()))
        seen_hi.append(float(c.max()))
        seen_lo.append(float(c.min()))
        # P-square needs 5 markers before it estimates anything; fall back to the running
        # extreme until then, which is the honest thing to report rather than a NaN.
        hi = hi_est.value(default=max(seen_hi))
        lo = lo_est.value(default=min(seen_lo))
        out.append((lo, hi))
    return out


def conformal_chunk_max_bounds(chunks):
    """The same target as p2_chunk_max, but with the quantile computed EXACTLY from every
    chunk maximum seen so far, at the conformal level ceil((1-a)(m+1))/m rather than the
    plug-in level.

    This is O(m) memory, so it is not a candidate method -- it is a diagnostic. If it is
    calibrated and p2_chunk_max is not, the shortfall is P-square's approximation error in
    the tail and the fix is a better quantile estimator. If it under-covers too, the
    plug-in approach itself is at fault and a different correction is needed.
    """
    import math
    out, hs, ls = [], [], []
    for c in chunks:
        hs.append(float(c.max()))
        ls.append(float(c.min()))
        m = len(hs)
        rank = min(m, int(math.ceil((1 - ALPHA / 2) * (m + 1))))
        hi = sorted(hs)[rank - 1]
        rank_lo = max(1, int(math.floor((ALPHA / 2) * (m + 1))))
        lo = sorted(ls)[rank_lo - 1]
        out.append((lo, hi))
    return out


# RBULT estimates a quantile of the POINT distribution, and the chunk-max bound
# R* = F^{-1}((1-a)^{1/k}) is also a quantile of the point distribution -- they are the same
# kind of object at different levels. Aiming RBULT at 1 - alpha therefore targets a bound
# that 5% of individual points cross, which a 100-point chunk escapes almost surely. The
# level that matches this problem is
#
#     alpha_eff = 1 - (1 - alpha)^{1/k}
#
# which for alpha = 0.05, k = 100 is 0.000513. Nothing in the chart changes -- only the
# level it is asked for. Note this also drives theta above the critical value 4, so the
# boundary stops sealing and keeps adapting, which is why the fix works at all.
ALPHA_EFF = 1.0 - (1.0 - ALPHA) ** (1.0 / K)


def rbult_bounds(chunks, seed=99, alpha=None):
    np.random.seed(seed)
    out = []
    with contextlib.redirect_stdout(_buf):
        chart = RBULTControlChart(features=['x'], minmax_flag=False, outlier_filter=True,
                                  alpha_sys=(ALPHA if alpha is None else alpha),
                                  fwer_correction='bonferroni',
                                  alpha_driven_filter=True)
        for c in chunks:
            chart.update_chunk(pd.DataFrame({'x': c}))
            out.append(chart.get_control_limits()['x'])
    return out


def score(bounds, chunks, oracle_w):
    breach = 0
    n = 0
    for m in range(BURN_IN, len(bounds) - 1):
        L, R = bounds[m]
        nxt = chunks[m + 1]
        n += 1
        if nxt.max() > R or nxt.min() < L:
            breach += 1
    widths = [b[1] - b[0] for b in bounds[BURN_IN:]]
    return {
        'breach_rate': breach / n,
        'calib_error': abs(breach / n - ALPHA),
        'final_width': bounds[-1][1] - bounds[-1][0],
        'width_vs_oracle': (bounds[-1][1] - bounds[-1][0]) / oracle_w,
        'mean_width_vs_oracle': float(np.mean(widths)) / oracle_w,
        'n_scored': n,
    }


if __name__ == '__main__':
    scored = N_REPS * (N_CHUNKS - 1 - BURN_IN)
    se = (ALPHA * (1 - ALPHA) / scored) ** 0.5
    print(f'k={K}, alpha={ALPHA}, {N_CHUNKS} chunks x {N_REPS} reps, burn-in {BURN_IN}')
    print(f'{scored} scored chunks per distribution -> se on a {ALPHA} rate = {se:.4f}')
    print(f'target breach rate = {ALPHA}\n')
    rows = []
    for name, rv in DISTS.items():
        orc_pair = oracle_bounds(rv, N_CHUNKS)
        ow = orc_pair[0][1] - orc_pair[0][0]
        for rep in range(N_REPS):
            pop = generate_synthetic_1d_population(name, n_samples=K * N_CHUNKS,
                                                   seed=1000 + rep)
            chunks = [pop[i * K:(i + 1) * K] for i in range(N_CHUNKS)]
            for meth, b in [('oracle', orc_pair),
                            ('running_max', running_max_bounds(chunks)),
                            ('p2_chunk_max', p2_chunk_max_bounds(chunks)),
                            ('conformal_exact', conformal_chunk_max_bounds(chunks)),
                            ('rbult_armB', rbult_bounds(chunks, seed=99 + rep)),
                            ('rbult_retargeted',
                             rbult_bounds(chunks, seed=99 + rep, alpha=ALPHA_EFF))]:
                r = score(b, chunks, ow)
                r.update({'dist': name, 'method': meth, 'rep': rep})
                rows.append(r)
            print(f'  {name:16} rep {rep + 1}/{N_REPS}', flush=True)

    out = pd.DataFrame(rows)[['dist', 'method', 'breach_rate', 'calib_error',
                              'width_vs_oracle', 'mean_width_vs_oracle', 'final_width']]
    os.makedirs('results', exist_ok=True)
    out.to_csv('results/chunk_extreme_prediction.csv', index=False)
    print('\nwrote results/chunk_extreme_prediction.csv')

    pd.set_option('display.width', 250)
    order = ['oracle', 'running_max', 'p2_chunk_max', 'conformal_exact',
             'rbult_armB', 'rbult_retargeted']
    for val, lab in [('breach_rate', f'breach rate (target {ALPHA}) — calibration'),
                     ('width_vs_oracle', 'final width / oracle width — 1.00 is ideal'),
                     ('mean_width_vs_oracle', 'mean width / oracle width')]:
        print(f'\n--- {lab} ---')
        print(out.pivot_table(index='method', columns='dist', values=val)
                 .reindex(order).round(4).to_string())
