"""
As a predictor of the NEXT chunk's extremes, is RBULT worth anything?
====================================================================

The original 1D goal was to estimate the data's bounds ahead of time by bootstrapping the
tails, in a form that works chunk by chunk. That is a *prediction* problem -- where will the
next chunk's extremes fall -- and it is well posed for every distribution, unlike "estimate
the population range", which has no answer at all for Normal, Gamma, F or Wald since their
support is unbounded. Only Uniform has a genuine endpoint.

Protocol. After chunk m the chart holds [L_m, R_m]. Chunk m+1 is then scored against those
limits, before it updates them:

  breach      max(chunk_{m+1}) > R_m   or   min(chunk_{m+1}) < L_m
  excess      how far past the limit the breach went, in units of the stream's sd
  slack       when not breached, how much room was left over -- the cost of being safe

Both are needed. An arbitrarily wide bound never breaches and is useless; a tight one
breaches constantly.

The benchmark that matters is the **running max/min**, the trivial O(1) monotone predictor
that any tail-bootstrap has to beat to justify itself. Its breach rate is known in closed
form: under exchangeability the probability that chunk m+1 contains a new overall maximum is
exactly 1/(m+1), so over M chunks the expected breach rate is the mean of 1/(m+1). No
parameter, no fitting -- if RBULT cannot beat this on tightness at an equal breach rate, the
tail bootstrap earns nothing in this framing.

RBULT is included at the adopted arm-B setting and at fixed theta on both sides of the
critical value 4, since above it the chart converges to the running max and should coincide
with that baseline -- a useful consistency check on the whole measurement.
"""

import os
import sys
import io
import contextlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from online_bootstrap.spc_rbult import RBULTControlChart
from experiments.exp_1d_noise_benchmark import generate_synthetic_1d_population

_buf = io.StringIO()

DISTS = ['F-Distribution', 'Uniform', 'Wald', 'Gamma', 'Normal']
K = 100
N_CHUNKS = 100


def score(bounds, chunks, sd):
    """bounds[m] = (L, R) held AFTER chunk m; score chunk m+1 against it."""
    breach, excess, slack = 0, [], []
    for m in range(len(bounds) - 1):
        L, R = bounds[m]
        nxt = chunks[m + 1]
        hi, lo = nxt.max(), nxt.min()
        over = max(hi - R, L - lo)          # >0 means breached on at least one side
        if over > 0:
            breach += 1
            excess.append(over / sd)
        else:
            slack.append(min(R - hi, lo - L) / sd)
    n = len(bounds) - 1
    return {
        'breach_rate': breach / n,
        'mean_excess_sd': float(np.mean(excess)) if excess else 0.0,
        'max_excess_sd': float(np.max(excess)) if excess else 0.0,
        'mean_slack_sd': float(np.mean(slack)) if slack else np.nan,
        'final_width_sd': (bounds[-1][1] - bounds[-1][0]) / sd,
    }


def running_extremes(chunks):
    """The trivial monotone predictor: everything seen so far."""
    out, lo, hi = [], np.inf, -np.inf
    for c in chunks:
        lo, hi = min(lo, c.min()), max(hi, c.max())
        out.append((lo, hi))
    return out


def rbult_bounds(chunks, theta=None, alpha=0.05, seed=99):
    np.random.seed(seed)
    out = []
    with contextlib.redirect_stdout(_buf):
        chart = RBULTControlChart(features=['x'], minmax_flag=False, outlier_filter=True,
                                  alpha_sys=alpha, fwer_correction='bonferroni',
                                  alpha_driven_filter=(theta is None))
        for c in chunks:
            if theta is not None:
                chart.engines['x'].outlier_threshold = theta
            chart.update_chunk(pd.DataFrame({'x': c}))
            if theta is not None:
                chart.engines['x'].outlier_threshold = theta
            out.append(chart.get_control_limits()['x'])
    return out


if __name__ == '__main__':
    # Expected breach rate of the running max under exchangeability: chunk m+1 sets a new
    # overall extreme with probability 1/(m+1) on each side.
    theo = float(np.mean([1.0 / (m + 1) for m in range(1, N_CHUNKS)]))
    print(f'running max/min, expected breach rate under exchangeability: {theo:.4f}\n')

    rows = []
    for dist in DISTS:
        pop = generate_synthetic_1d_population(dist)
        sd = float(pop.std())
        chunks = [pop[i * K:(i + 1) * K] for i in range(N_CHUNKS)]

        methods = [('running_extremes', running_extremes(chunks)),
                   ('rbult_armB', rbult_bounds(chunks)),
                   ('rbult_theta3.0', rbult_bounds(chunks, theta=3.0)),
                   ('rbult_theta5.0', rbult_bounds(chunks, theta=5.0)),
                   ('rbult_theta8.0', rbult_bounds(chunks, theta=8.0))]
        for name, b in methods:
            r = score(b, chunks, sd)
            r.update({'dist': dist, 'method': name})
            rows.append(r)
        print(f'  done {dist}', flush=True)

    out = pd.DataFrame(rows)[['dist', 'method', 'breach_rate', 'mean_excess_sd',
                              'max_excess_sd', 'mean_slack_sd', 'final_width_sd']]
    os.makedirs('results', exist_ok=True)
    out.to_csv('results/range_prediction.csv', index=False)
    print('\nwrote results/range_prediction.csv')

    pd.set_option('display.width', 250)
    for val, lab in [('breach_rate', 'breach rate — next chunk escaped the bound'),
                     ('mean_slack_sd', 'mean slack when safe (sd units) — lower is tighter'),
                     ('final_width_sd', 'final width (sd units)'),
                     ('mean_excess_sd', 'mean excess when breached (sd units)')]:
        print(f'\n--- {lab} ---')
        print(out.pivot_table(index='method', columns='dist', values=val).round(4).to_string())
