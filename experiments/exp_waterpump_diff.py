"""Water Pump with first-order differencing, to compare against the undifferenced run.

results/STATIONARITY_CHECK.md argued against differencing this dataset: all ten channels
reject a unit root by a wide margin (Dickey-Fuller t from -5.87 to -25.25 against -2.86),
so they are mean-reverting with slow dynamics rather than random walks, and differencing a
mean-reverting series discards the level a control chart exists to monitor.

That was an analytical argument. This measures it. The undifferenced run is in
results/spc_waterpump_v2_*, produced by the same code with the same seed, so the two differ
in exactly one step.

The transform is a plain first-order difference across the whole stream. Unlike TEP, this
dataset is one continuous series -- a single pump at a strict 60-second cadence over 152
days with no gaps -- so there are no run boundaries to avoid differencing across. The first
row is lost; labels are realigned to match.

The width reference is recomputed from the differenced in-control rows, so the ratio
remains "wide relative to what this data needs", not a comparison against the other run's
units. Widths in the data's own units are NOT comparable between the two runs; the ratio,
coverage, detection, FAR, ARL and state columns are.

If the analytical argument holds, the differenced run should show lower detection and
worse coverage against a reference that no longer describes a monitorable level. If it
does not hold, that is worth knowing directly.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.exp_spc_benchmark import run_spc_benchmark
from experiments.exp_waterpump_benchmark import load_and_preprocess_waterpump_data


def run_waterpump_diff(csv_path: str = 'sensor.csv') -> dict:
    df, features = load_and_preprocess_waterpump_data(csv_path)
    features = list(features)

    d = df[features].diff().iloc[1:].reset_index(drop=True)
    d['failure_label'] = df['failure_label'].iloc[1:].values
    print(f"Applied first-order differencing: {len(df):,} -> {len(d):,} rows")

    return run_spc_benchmark(
        df=d, features=features, label_col='failure_label',
        dataset_label='Water Pump Sensor Dataset (first-order differenced)',
        csv_output='results/spc_waterpump_diff_results.csv',
        md_output='results/spc_waterpump_diff_comparison.md',
        chunk_size=500)


if __name__ == '__main__':
    run_waterpump_diff()
