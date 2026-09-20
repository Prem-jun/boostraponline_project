"""MetroPT-3 on the shared SPC benchmark, five arms.

Same core, metrics and protocols as AI4I -- see results/AI4I_BENCHMARK_FINDINGS.md sec.0
for the definitions. D = 7, k = 1000, N = 1,516,948, so 1,516 chunks.

WHY THE BOOTSTRAP BASELINE USES A WINDOW HERE, AND ONLY HERE
------------------------------------------------------------
A full-history bootstrap does not run at this size: resampling from 1.5M rows per chunk
needs 2.4 GB of transient matrix per dimension and upwards of fifteen hours. It takes
W = 2000 instead, matching TEP. Every other dataset keeps the full history.

That window is not free and its column should not be read as "the bootstrap". Resolving a
quantile at alpha_dim needs roughly W * alpha_dim / 2 points in each tail; at W = 2000 and
alpha_dim = 0.00714 that is seven. On AI4I, where the same substitution can be checked
against the full-history arm, the windowed version reads a width ratio of 0.823 against
1.053 and false-alarms on 50% of in-control chunks against 0.00%. Expect the same
direction here: limits too narrow, false alarms high. That is what bounded-memory
resampling costs, and it is the constraint RBULT sidesteps by accumulating the z-quantile
across chunks in a P-square estimator's five markers rather than over a window of raw data.

THE LABEL IS STRONG, AND TWO CHANNELS RUN BACKWARDS
---------------------------------------------------
Unlike Industrial Pump, whose flag carries no signal at all, MetroPT-3's failure windows
separate clearly -- but not all in the same direction:

  DV_pressure     AUC 0.989   +4.81 sd      TP3/Reservoirs  AUC 0.171   -1.11 sd
  Oil_temperature AUC 0.983   +2.03 sd      H1              AUC 0.125   -2.31 sd
  TP2             AUC 0.891   +2.12 sd
  Motor_current   AUC 0.887   +1.54 sd

An AUC below 0.5 means faults sit LOWER than normal on that channel. A two-sided interval
should catch either direction, but this is the dataset whose per-feature violation
statistic was recorded at AUC 0.154 -- inverted -- and that is worth revisiting once the
numbers are in.

TIMESTAMP GAPS: MEASURED, NOT CORRECTED
---------------------------------------
The stream is nominally 10-second, but 331 gaps exceed 60 seconds and the longest is 48
hours. 213 of 1,516 chunks (14.1%) straddle one, and 206 of those are in-control chunks.

Nothing is done about this, deliberately. Without differencing the estimator sees a set of
values rather than an ordered series, so a gap changes nothing in how limits are computed;
new_sequence= exists only for the differencing path and would have no effect here. What the
gaps do affect is INTERPRETATION: for those 14% of chunks, ARL is not a fixed 2.8 hours of
process time, and utilization U = C/T has no single T. Read the ARL rows and any
feasibility claim with that exclusion in mind.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.exp_spc_benchmark import run_spc_benchmark
from experiments.exp_metropt3_benchmark import load_and_label_metropt3

METROPT3_FEATURES = ['TP2', 'TP3', 'H1', 'DV_pressure',
                     'Reservoirs', 'Oil_temperature', 'Motor_current']


def run_metropt3(csv_path: str = 'MetroPT3/MetroPT3_AirCompressor.csv') -> dict:
    df = load_and_label_metropt3(csv_path)
    return run_spc_benchmark(
        df=df, features=METROPT3_FEATURES, label_col='failure_label',
        dataset_label='MetroPT-3 Air Compressor Dataset',
        csv_output='results/spc_metropt3_v2_results.csv',
        md_output='results/spc_metropt3_v2_comparison.md',
        chunk_size=1000,
        boot_window=2000,
        run_ablation=False)


if __name__ == '__main__':
    run_metropt3()
