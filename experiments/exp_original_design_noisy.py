"""
The original design, with a contaminated stream
===============================================

Every measurement in this project so far used clean data, and that is the one setting where
RBULT's spike filter can only lose: it discards genuine observations and gets nothing back.
`empirical_pct` and `trad_bootstrap` have no outlier handling at all, so contamination goes
straight into their quantiles. Contamination is therefore the axis on which the filter has
to earn its place, and it has never been tested against these baselines.

Design as before -- population of N = 10,000 from a known F, target [L_p, R_p] from the
closed-form quantiles, a random subsample streamed in chunks -- with one change: the
SUBSAMPLE is contaminated before the estimators see it.

The target stays the CLEAN distribution's interval. The contamination is measurement error,
not process signal, so an estimator that widens to accommodate it has failed. This matches
how the Tier 1 noise scenarios are scored.

Scenarios, matching Tier 1's naming:

  clean     no contamination
  gawn_0.2  additive N(0, 0.2 sigma) on every point -- a scale distortion, not outliers
  spike_1   1% of points replaced by mu +/- U(4,6) sigma
  spike_5   5% of points replaced the same way

RESULT: contamination does not rescue the filter. RBULT loses every scenario row on
average, winning 8 of 80 cells. The gap narrows as contamination rises but never closes:

  level scenario    empirical  trad_bs   rbult   rbult/emp
  0.99  clean          0.0208   0.0197  0.0519       2.50
  0.99  gawn_0.2       0.0427   0.0420  0.0879       2.06
  0.99  spike_1        0.2229   0.2263  0.2912       1.31
  0.99  spike_5        0.6516   0.6473  0.7489       1.15
  0.999 clean          0.0452   0.0462  0.0631       1.40
  0.999 spike_5        0.5213   0.5178  0.5438       1.04

The width ratios are worse than the errors suggest. Under contamination RBULT ends up
WIDER than methods carrying no filter at all -- 1.582 against empirical's 1.443 at 1%
spikes, 2.498 against 2.303 at 5%. The filter does not merely fail to help; the chart
absorbs more contamination than an unfiltered percentile does.

WHY: theta controls two things that pull in opposite directions. It sets the filter's
rejection ceiling at mu* + theta*sigma*, and it is also driven by the depth of the quantile
being requested. Measured against the 4-6 sigma spikes:

  level  scenario   theta   ceiling (sigma units)
  0.99   spike_1     4.70   3.77   <- below the spikes: the filter works
  0.99   spike_5     3.86   5.46
  0.999  spike_1     4.88   7.25   <- above the spikes: everything passes
  0.999  spike_5     5.44   8.15

Asking for a deeper level forces theta up, lifting the ceiling above the contamination. A
second effect compounds it: spikes that get through widen the interval, sigma* = (R-L)/8
grows with it, and the ceiling rises further. That runaway is what produces intervals wider
than the unfiltered baselines.

The mechanism predicts its own exception. The only row with wins (0.99/spike_1, 3 of 10) is
the only row whose ceiling sits below the spike magnitude.

So filtering spikes at m sigma wants theta small, deep quantile estimation wants theta
large, and keeping the boundary adaptive wants theta > 4 (see exp_theta_critical.py). One
parameter cannot serve all three. Decoupling the filter threshold from the requested level
is a structural change, not a tuning exercise.

One tension worth stating before looking at the numbers: the deeper the target level, the
harder contamination is to separate from legitimate extremes. At c = 0.999 on a standard
normal the target is 3.29 sigma, and the spikes sit at 4-6 sigma -- close enough that no
filter can cleanly separate them without also removing real tail mass. Expect the filter's
advantage to be largest at moderate levels and to erode with depth.
"""

import os
import sys
import io
import contextlib

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.exp_original_design import (
    DISTS, N_POP, K, N_BOOT, bounds_empirical, bounds_trad_bootstrap, bounds_rbult)

FRACTIONS = [0.30, 0.10]
LEVELS = [0.99, 0.999]
N_REPS = 20
SCENARIOS = ['clean', 'gawn_0.2', 'spike_1', 'spike_5']


def contaminate(sub, scenario, rng):
    """Applied to the SUBSAMPLE, i.e. to what the estimator actually sees."""
    if scenario == 'clean':
        return sub
    x = sub.copy()
    sd, mu = float(np.std(sub)), float(np.mean(sub))
    if scenario.startswith('gawn'):
        s = float(scenario.split('_')[1])
        return x + rng.normal(0.0, s * sd, len(x))
    if scenario.startswith('spike'):
        p = float(scenario.split('_')[1]) / 100.0
        idx = rng.choice(len(x), int(p * len(x)), replace=False)
        x[idx] = mu + rng.choice([-1.0, 1.0], len(idx)) * rng.uniform(4.0, 6.0, len(idx)) * sd
        return x
    raise ValueError(scenario)


if __name__ == '__main__':
    print(f'N={N_POP}, fractions {FRACTIONS}, levels {LEVELS}, '
          f'{N_REPS} reps, scenarios {SCENARIOS}\n')
    rows = []
    for name, (rv, draw) in DISTS.items():
        for frac in FRACTIONS:
            n_sub = int(frac * N_POP)
            for rep in range(N_REPS):
                rng = np.random.default_rng(3000 + rep)
                pop = draw(rng, N_POP)
                idx = np.sort(rng.choice(N_POP, n_sub, replace=False))
                sub_clean = pop[idx]
                for scen in SCENARIOS:
                    sub = contaminate(sub_clean, scen, rng)
                    for level in LEVELS:
                        a = (1 - level) / 2
                        Lp, Rp = float(rv.ppf(a)), float(rv.ppf(1 - a))
                        W = Rp - Lp
                        for meth, b in [
                                ('empirical_pct', bounds_empirical(sub, level)),
                                ('trad_bootstrap', bounds_trad_bootstrap(sub, level, rng)),
                                ('rbult', bounds_rbult(sub, level, seed=99 + rep))]:
                            rows.append({
                                'dist': name, 'fraction': frac, 'rep': rep,
                                'scenario': scen, 'level': level, 'method': meth,
                                'abs_err': (abs(b[0] - Lp) + abs(b[1] - Rp)) / 2 / W,
                                'width_ratio': (b[1] - b[0]) / W,
                            })
        print(f'  done {name}', flush=True)

    out = pd.DataFrame(rows)
    os.makedirs('results', exist_ok=True)
    out.to_csv('results/original_design_noisy.csv', index=False)
    print('\nwrote results/original_design_noisy.csv')

    pd.set_option('display.width', 250)
    order = ['empirical_pct', 'trad_bootstrap', 'rbult']
    print('\n' + '=' * 100)
    print('endpoint error, averaged over distributions and fractions')
    print(out.pivot_table(index=['level', 'scenario'], columns='method', values='abs_err')
             .reindex(columns=order).round(4).to_string())

    q = out.pivot_table(index=['level', 'scenario'], columns='method', values='abs_err')
    print('\n--- rbult / empirical_pct   (below 1.00 means rbult wins) ---')
    print((q['rbult'] / q['empirical_pct']).round(3).to_string())

    print('\n--- width / target width ---')
    print(out.pivot_table(index=['level', 'scenario'], columns='method', values='width_ratio')
             .reindex(columns=order).round(3).to_string())

    c = out.pivot_table(index=['level', 'scenario', 'dist', 'fraction'],
                        columns='method', values='abs_err')
    win = c['rbult'] < c['empirical_pct']
    print('\n--- cells won by rbult over empirical_pct, out of 10 per row ---')
    print(win.groupby(level=[0, 1]).sum().to_string())
