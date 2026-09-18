"""
Latency profile of RBULT-SPC: the distribution, not just the mean
=================================================================

Every table so far has reported `avg_latency_ms`. That single number understates the
worst case badly, because lazy boundary expansion makes the per-chunk cost heavily
right-skewed: most chunks only compare the incoming samples against the current bounds,
while a chunk that expands a boundary refits the distributions and runs the bootstrap
resampling loop. Real-time schedulability is decided by the worst case, not the mean.

This runs RBULT alone (arm B, the adopted configuration) on all eight datasets and
records median / p95 / p99 / max alongside the mean. The three baselines do not enter:
they are not the method whose feasibility is in question, and excluding them makes this
about four times cheaper than re-running the full benchmark.

Utilization follows the standard real-time formulation U = C / T (Liu & Layland, 1973),
where T is the arrival period of a chunk -- k times the sampling interval, read from the
data -- and C is the execution time. Standard analysis uses a worst-case C, so the max
column is the one that governs; the mean is kept only for continuity with earlier tables.

T is left undefined where it cannot be verified: TEP ships no timestamps, and AI4I and
Industrial Pump are not time series at all (lag-1 autocorrelation ~0.008 and ~0.001), so
there is no next chunk to keep up with.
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

# Seed for the tail bootstrap's resampling. Without it the same code on the same data
# moves between runs -- AI4I's ARL1 has been recorded at 11.40, 14.25 and 19.00.
# See results/AI4I_BENCHMARK_FINDINGS.md sec.6.
RBULT_SEED = 99
from experiments.exp_alpha_filter_ablation import DATASETS, load

_buf = io.StringIO()

# Sampling interval in seconds, verified from each dataset's own timestamp column.
# None means the arrival period is undefined for that dataset -- see the module docstring.
SAMPLING_INTERVAL_SEC = {
    'AI4I 2020': None,
    'MetroPT-3': 10.0,
    'Industrial Pump': None,
    'Water Pump': 60.0,
    'TEP Mode 1': None,
    'TEP Mode 3': None,
    'TEP Mode 4': None,
    'TEP Mode 5': None,
}


def profile(df, features, label_col, k, seed=99):
    n_chunks = int(np.ceil(len(df) / k))
    labels = [1 if df.iloc[i * k:(i + 1) * k][label_col].sum() > 0 else 0
              for i in range(n_chunks)]
    np.random.seed(seed)
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(_buf):
        chart = RBULTControlChart(features=features, minmax_flag=False, outlier_filter=True,
                                  alpha_sys=0.05, fwer_correction='bonferroni',
                                  alpha_driven_filter=True, seed=RBULT_SEED)
        for i in range(n_chunks):
            chart.update_chunk(df.iloc[i * k:(i + 1) * k])
        m = chart.compute_spc_metrics(true_labels=labels, sample_df=df)
    return m, time.perf_counter() - t0


if __name__ == '__main__':
    rows = []
    for name, key, k in DATASETS:
        print(f'\n=== {name} (k={k}) ===', flush=True)
        with contextlib.redirect_stdout(_buf):
            df, feats, label_col = load(key)
        m, elapsed = profile(df, feats, label_col, k)

        interval = SAMPLING_INTERVAL_SEC[name]
        period_sec = interval * k if interval is not None else np.nan
        row = {
            'dataset': name, 'D': len(feats), 'N': len(df), 'chunk_k': k,
            'n_chunks': m['total_chunks'],
            'latency_mean_ms': m['avg_latency_ms'],
            'latency_median_ms': m['latency_median_ms'],
            'latency_p95_ms': m['latency_p95_ms'],
            'latency_p99_ms': m['latency_p99_ms'],
            'latency_max_ms': m['latency_max_ms'],
            'skew_max_over_mean': m['latency_max_ms'] / max(1e-12, m['avg_latency_ms']),
            'sampling_interval_sec': interval if interval is not None else np.nan,
            'arrival_period_sec': period_sec,
            # U = C / T, with C the WORST case, as standard schedulability analysis requires
            'utilization_wcet_pct': (m['latency_max_ms'] / 1000.0) / period_sec * 100
                                    if interval is not None else np.nan,
            'utilization_mean_pct': (m['avg_latency_ms'] / 1000.0) / period_sec * 100
                                    if interval is not None else np.nan,
            'ram_kb': m['peak_memory_kb'],
            'total_time_sec': elapsed,
        }
        rows.append(row)
        print(f"  median {row['latency_median_ms']:8.2f} ms | mean {row['latency_mean_ms']:8.2f}"
              f" | p99 {row['latency_p99_ms']:9.2f} | max {row['latency_max_ms']:9.2f}"
              f"  ({row['skew_max_over_mean']:.1f}x mean)", flush=True)
        if interval is not None:
            print(f"  arrival period {period_sec:,.0f} s -> utilization at WCET "
                  f"{row['utilization_wcet_pct']:.6f}%", flush=True)
        del df

    out = pd.DataFrame(rows)
    os.makedirs('results', exist_ok=True)
    out.to_csv('results/latency_profile.csv', index=False)
    print('\nwrote results/latency_profile.csv')

    pd.set_option('display.width', 250)
    print('\n' + '=' * 110)
    print(out[['dataset', 'D', 'chunk_k', 'n_chunks', 'latency_median_ms', 'latency_mean_ms',
               'latency_p95_ms', 'latency_p99_ms', 'latency_max_ms',
               'skew_max_over_mean', 'utilization_wcet_pct']].round(4).to_string(index=False))
