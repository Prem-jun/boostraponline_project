"""Water Pump (sensor.csv) on the shared six-arm SPC benchmark.

Replaces the four-arm path in exp_waterpump_benchmark.py, which predates the metric and
protocol work of 18 Sep 2026: it reports peak memory from sys.getsizeof, a raw mean
interval width, no detection rate, and every figure scored in-sample. This runs the same
implementation AI4I does, so the two are comparable line by line.

What is specific to this dataset
--------------------------------
D = 10 sensor channels, k = 500, N = 220,320 rows at a strictly 60-second cadence over 152
days with no gaps -- the cleanest time axis in the suite. One chunk is 8.3 hours of
process time, which makes utilization U = C/T meaningful here in a way it is not on AI4I.

Differencing is not applied, and the decision is recorded. All ten channels carry lag-1
autocorrelation between 0.994 and 0.9997, which looks like a random walk, but a
Dickey-Fuller regression rejects a unit root on every one of them (t from -5.87 to
-25.25 against -2.86). They are mean-reverting with slow dynamics, and differencing would
discard the level a control chart exists to monitor. See results/STATIONARITY_CHECK.md.

sensor_13 drifts 1.94 sd across the stream, the largest in the suite. A boundary that only
widens will keep widening on a drifting channel and never come back, so if this dataset
misbehaves, look there first.

The per-dimension level no longer coincides with the baselines'. At D = 10 Bonferroni puts
alpha_dim at 0.005 while the percentile baselines stay at their hardcoded [0.5, 99.5], i.e.
0.01 -- a factor of 2. On AI4I the two happened to match at D = 5. Recorded here because it
is a difference in the comparison, not in the methods.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.exp_spc_benchmark import run_spc_benchmark
from experiments.exp_waterpump_benchmark import load_and_preprocess_waterpump_data


def run_waterpump(csv_path: str = 'sensor.csv') -> dict:
    df, features = load_and_preprocess_waterpump_data(csv_path)
    return run_spc_benchmark(
        df=df, features=list(features), label_col='failure_label',
        dataset_label='Water Pump Sensor Dataset',
        csv_output='results/spc_waterpump_v2_results.csv',
        md_output='results/spc_waterpump_v2_comparison.md',
        chunk_size=500)


if __name__ == '__main__':
    run_waterpump()
