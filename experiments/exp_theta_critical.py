"""
Is theta = 4 a critical value for the spike filter?
===================================================

`update_center_range()` derives the filter's centre and spread from the BOUNDARY, not from
the data:

    mu*    = (R + L) / 2
    sigma* = (R - L) / 8

A point can only push the boundary outward if it lies beyond R, and it can only reach the
boundary if it survives the filter at mu* + theta * sigma*. So expansion remains possible
only while

    theta * (R - L) / 8  >  (R - L) / 2     <=>     theta > 4

(R - L) cancels, so the condition is independent of the data, the scale and the
distribution. It is a pure consequence of the divisor 8. Below theta = 4 the filter rejects
every point that could widen the interval, and the boundary becomes an absorbing fixed
point: the chart stops being a streaming estimator after the first few chunks.

This matters because it explains a measurement nobody had accounted for -- on clean 1D
streams the boundary moves 0-3 times in 100 chunks, and `Sigma_L_Stability` is exactly 0.0
in 79 of 210 rows of the benchmark. Under the alpha-driven filter theta comes out at
3.63-4.05, straddling the critical value, which is why movement is erratic rather than
absent.

Note the first chunk is exempt: before any boundary exists, mu* and sigma* are initialised
from the chunk's own mean and standard deviation.

There is a SECOND escape route that does not depend on theta at all. The filter fails safe:

    return cleaned if len(cleaned) > 0 else new_data_chunk

If a whole chunk lies outside the filter, the raw chunk is used and the boundary expands
regardless of theta. On i.i.d. clean data this should almost never fire; on a drifting real
stream it may be the main mechanism, which would explain why Tier 2 boundaries move 37-73
times per 300 chunks at a comparable theta. It is counted separately here.

Pre-registered predictions, so the result cannot be read to taste:

  1. A sharp step in the number of boundary moves at theta = 4, not a gradual ramp.
  2. The same location on all five distributions.
  3. Width efficiency U-shaped in theta: sealed too early and too narrow below, filter
     inert and too wide above.

Any of these failing means the account above is incomplete -- in particular, movement at
theta < 4 that is not explained by the fail-safe counter would mean a third route exists.
"""

import os
import sys
import io
import contextlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from online_bootstrap.spc_rbult import RBULTControlChart
from online_bootstrap import bootstrap_online as bo
from experiments.exp_1d_noise_benchmark import (
    generate_synthetic_1d_population, inject_noise_scenario, oracle_interval_width)

_buf = io.StringIO()

# Dense around 4, because a step and a ramp only look different close in.
THETAS = [2.0, 3.0, 3.5, 3.9, 3.99, 4.0, 4.01, 4.1, 4.5, 5.0, 6.0, 8.0]
DISTS = ['F-Distribution', 'Uniform', 'Wald', 'Gamma', 'Normal']
SCENARIOS = [('Scenario A (Clean)', 'clean'),
             ('Scenario C1 (Impulse Spikes 1%)', 'spike1')]
K = 100
ALPHA = 0.05


def instrument_failsafe():
    """Count how often the filter would have emptied a chunk and fell back to raw data --
    the theta-independent escape route."""
    counter = {'n': 0}
    orig = bo.BootstrapOnline._apply_outlier_detection

    def patched(self, new_data_chunk):
        out = orig(self, new_data_chunk)
        if out is new_data_chunk and len(new_data_chunk) > 0:
            counter['n'] += 1
        return out

    bo.BootstrapOnline._apply_outlier_detection = patched
    return counter, orig


def run(data, theta, oracle_w, seed=99):
    df = pd.DataFrame({'x': data})
    n = len(df) // K
    np.random.seed(seed)
    widths, moves, last_move = [], 0, -1
    prev = None
    with contextlib.redirect_stdout(_buf):
        chart = RBULTControlChart(features=['x'], minmax_flag=False, outlier_filter=True,
                                  alpha_sys=ALPHA, fwer_correction='bonferroni',
                                  alpha_driven_filter=False)
        chart.engines['x'].outlier_threshold = theta
        for i in range(n):
            chart.update_chunk(df.iloc[i * K:(i + 1) * K])
            # alpha_driven_filter is off, but re-assert in case anything reset it
            chart.engines['x'].outlier_threshold = theta
            b = chart.get_control_limits()['x']
            widths.append(b[1] - b[0])
            if prev is not None and b != prev:
                moves += 1
                last_move = i
            prev = b
    w = np.array(widths)
    cov = float(np.mean((data >= prev[0]) & (data <= prev[1])) * 100)
    return {
        'moves': moves,
        'last_move_chunk': last_move,
        'sealed_frac': (last_move + 1) / n,   # how early it stopped moving, 0..1
        'final_width': float(w[-1]),
        'efficiency': float(w[-1]) / oracle_w,
        'coverage': cov,
        'n_chunks': n,
    }


if __name__ == '__main__':
    counter, orig = instrument_failsafe()
    rows = []
    for scen, stag in SCENARIOS:
        for dist in DISTS:
            pop = generate_synthetic_1d_population(dist)
            data = inject_noise_scenario(pop, scen)
            ow = oracle_interval_width(dist, ALPHA)
            for th in THETAS:
                counter['n'] = 0
                r = run(data, th, ow)
                r.update({'scenario': stag, 'dist': dist, 'theta': th,
                          'failsafe_chunks': counter['n']})
                rows.append(r)
            print(f'  done {scen[:22]:24} {dist}', flush=True)

    bo.BootstrapOnline._apply_outlier_detection = orig
    out = pd.DataFrame(rows)
    os.makedirs('results', exist_ok=True)
    out.to_csv('results/theta_critical_sweep.csv', index=False)
    print('\nwrote results/theta_critical_sweep.csv')

    pd.set_option('display.width', 250)
    for stag in ['clean', 'spike1']:
        sub = out[out.scenario == stag]
        print(f'\n{"=" * 100}\nscenario: {stag}')
        for val, lab in [('moves', 'boundary moves (out of 100 chunks)'),
                         ('last_move_chunk', 'index of LAST move (-1 = never moved after chunk 0)'),
                         ('efficiency', 'width / oracle width'),
                         ('failsafe_chunks', 'chunks where the filter emptied and fell back to raw')]:
            print(f'\n--- {lab} ---')
            print(sub.pivot_table(index='theta', columns='dist', values=val).round(3).to_string())
