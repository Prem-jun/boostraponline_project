"""
The original 1D design: estimate the population interval from a 30% stream
==========================================================================

As specified:

  1. Simulate N = 10,000 points from a known distribution, whose interval [L_p, R_p]
     is defined as covering 95% of the data.
  2. Draw a random 30% of them and deliver that as a chunk stream.
  3. Estimate [L_p, R_p] with RBULT and compare against the traditional bootstrap.

This is better posed than anything measured so far in this project, for two reasons. The
target is a fixed finite quantity computable in closed form, so the unbounded-support
problem that makes "estimate the population range" meaningless for Normal, Gamma, F and
Wald does not arise. And the 30% subsample creates a real gap between what the estimator
sees and what it must report -- which is the only setting where extrapolating from the tail
is motivated at all. Every earlier experiment here showed the chart 100% of the stream, so
there was nothing to extrapolate towards.

Two targets are reported, because they are not the same thing and the difference matters:

  population   the closed-form quantiles of F. What the design says to estimate.
  empirical    the same quantiles of the 10,000 realised points. What any estimator seeing
               all 10,000 could at best recover.

The gap between them is the irreducible part -- no method reading a subsample can do better
than the empirical target on average, so scoring against the population target alone
conflates estimator error with sampling error.

Coverage levels are swept because the design's choice of 95% may make the task too easy to
separate methods: at 95% with n = 3,000 the empirical percentile is already accurate to
about 2.5% on a Normal. Depth is where a tail method should earn its place -- at 99.9% the
subsample holds only ~3 points beyond the threshold.

Baselines, all reading the same 30% subsample:

  empirical_pct   percentile of everything seen so far. The thing to beat.
  trad_bootstrap  resample the accumulated data B times, average the percentile. The
                  classical answer, and O(N) in both memory and time.
  rbult           the chart, asked for the same level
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

N_POP = 10_000
FRACTIONS = [0.30, 0.10, 0.05]
K = 100
N_REPS = 20
N_BOOT = 200
# 0.9999 is the point of the sweep: at a 5% subsample (n = 500) the expected number of
# points beyond that quantile is 0.025, so the empirical percentile has nothing to compute
# from and collapses onto the sample maximum. If a tail method is ever going to earn its
# place over a plain percentile, it is here.
LEVELS = [0.99, 0.999, 0.9999]

DISTS = {
    'F-Distribution': (stats.f(dfn=5, dfd=10), lambda r, n: r.f(5, 10, n)),
    'Uniform':        (stats.uniform(0, 100), lambda r, n: r.uniform(0, 100, n)),
    'Wald':           (stats.invgauss(mu=0.5, scale=2.0), lambda r, n: r.wald(1.0, 2.0, n)),
    'Gamma':          (stats.gamma(a=2.0, scale=2.0), lambda r, n: r.gamma(2.0, 2.0, n)),
    'Normal':         (stats.norm(0, 1), lambda r, n: r.normal(0, 1, n)),
}

_buf = io.StringIO()


def bounds_empirical(sub, level):
    a = (1 - level) / 2
    return np.quantile(sub, a), np.quantile(sub, 1 - a)


def bounds_trad_bootstrap(sub, level, rng):
    """Classical bootstrap of the percentile: resample with replacement, take the
    percentile each time, average. O(N) memory and O(B*N) time."""
    a = (1 - level) / 2
    n = len(sub)
    los, his = np.empty(N_BOOT), np.empty(N_BOOT)
    for b in range(N_BOOT):
        s = sub[rng.integers(0, n, n)]
        los[b], his[b] = np.quantile(s, a), np.quantile(s, 1 - a)
    return los.mean(), his.mean()


def bounds_rbult(sub, level, seed):
    """Stream the subsample in chunks. alpha_sys is the level asked for."""
    np.random.seed(seed)
    df = pd.DataFrame({'x': sub})
    with contextlib.redirect_stdout(_buf):
        chart = RBULTControlChart(features=['x'], minmax_flag=False, outlier_filter=True,
                                  alpha_sys=1 - level, fwer_correction='bonferroni',
                                  alpha_driven_filter=True)
        for i in range(int(np.ceil(len(df) / K))):
            chart.update_chunk(df.iloc[i * K:(i + 1) * K])
    return chart.get_control_limits()['x']


if __name__ == '__main__':
    print(f'N = {N_POP}, fractions {FRACTIONS}, levels {LEVELS}, {N_REPS} reps')
    for f in FRACTIONS:
        n = int(f * N_POP)
        print(f'  {f:.0%} -> n = {n:5} ({n // K} chunks of {K}); expected points beyond '
              f'the level: ' + ', '.join(f'{lv}: {n * (1 - lv) / 2:.2f}' for lv in LEVELS))
    print()
    rows = []
    for name, (rv, draw) in DISTS.items():
      for FRACTION in FRACTIONS:
        n_sub = int(FRACTION * N_POP)
        for rep in range(N_REPS):
            rng = np.random.default_rng(2000 + rep)
            pop = draw(rng, N_POP)
            idx = rng.choice(N_POP, n_sub, replace=False)
            sub = pop[np.sort(idx)]          # keep stream order, sample without replacement
            for level in LEVELS:
                a = (1 - level) / 2
                tgt_pop = (float(rv.ppf(a)), float(rv.ppf(1 - a)))
                tgt_emp = (float(np.quantile(pop, a)), float(np.quantile(pop, 1 - a)))
                w_pop = tgt_pop[1] - tgt_pop[0]
                for meth, b in [
                        ('empirical_pct', bounds_empirical(sub, level)),
                        ('trad_bootstrap', bounds_trad_bootstrap(sub, level, rng)),
                        ('rbult', bounds_rbult(sub, level, seed=99 + rep))]:
                    rows.append({
                        'dist': name, 'rep': rep, 'level': level, 'method': meth,
                        'fraction': FRACTION, 'n_sub': n_sub,
                        'width_ratio_pop': (b[1] - b[0]) / w_pop,
                        'width_ratio_emp': (b[1] - b[0]) / (tgt_emp[1] - tgt_emp[0]),
                        # signed error on each endpoint, in units of the target width
                        'err_L': (b[0] - tgt_pop[0]) / w_pop,
                        'err_R': (b[1] - tgt_pop[1]) / w_pop,
                        # what the reported interval actually covers of the FULL population
                        'realised_coverage': float(np.mean((pop >= b[0]) & (pop <= b[1]))),
                    })
        print(f'  done {name}', flush=True)

    out = pd.DataFrame(rows)
    os.makedirs('results', exist_ok=True)
    out.to_csv('results/original_design.csv', index=False)
    print('\nwrote results/original_design.csv')

    pd.set_option('display.width', 250)
    order = ['empirical_pct', 'trad_bootstrap', 'rbult']
    out['abs_err'] = (out.err_L.abs() + out.err_R.abs()) / 2
    print('\n' + '=' * 95)
    print('endpoint error (mean of |err_L|, |err_R| in units of the target width)')
    print(out.pivot_table(index=['fraction', 'level'], columns='method', values='abs_err')
             .reindex(columns=order).round(4).to_string())
    print('\n--- rbult / best classical (below 1.00 means rbult wins) ---')
    q = out.pivot_table(index=['fraction', 'level'], columns='method', values='abs_err')
    print((q['rbult'] / q[['empirical_pct', 'trad_bootstrap']].min(axis=1)).round(2).to_string())
    print('\n--- cells won by rbult, out of 5 distributions ---')
    c = out.pivot_table(index=['fraction', 'level', 'dist'], columns='method', values='abs_err')
    win = c['rbult'] < c[['empirical_pct', 'trad_bootstrap']].min(axis=1)
    print(win.groupby(level=[0, 1]).sum().to_string())
