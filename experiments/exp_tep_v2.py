"""TEP on the shared SPC benchmark, four arms, Modes 1 / 3 / 5.

Same core, metrics and protocols as the other Tier 2 datasets -- definitions in
results/AI4I_BENCHMARK_FINDINGS.md sec.0. D = 34, the dimensionality the method was
designed for and the only place in the suite where alpha_dim gets small enough to matter.

CHUNKS ARE ALIGNED TO SIMULATION RUNS
-------------------------------------
TEP is 2,900 independent 600-step simulation runs concatenated. Within-run differencing
leaves 599 samples per run, so k = 599 makes one chunk exactly one run. Cutting at 600
instead lets chunk boundaries drift against run boundaries and accumulate, and since only
100 of ~2,900 runs are normal, nearly every chunk then picks up a fault: in-control chunks
collapse from 100 to between 1 and 5. That bug cost a round of wrong conclusions once
already (fixed in ca715be); the rule is k = run_length - 1 whenever differencing is on.

Differencing is applied WITHIN runs only. Subtracting the first sample of one simulation
from the last sample of an unrelated one is the error that made AI4I's differenced Tool
wear an artefact. Each run loses its first sample.

NO BOOTSTRAP ARM, AND THAT IS THE POINT
---------------------------------------
At D = 34 Bonferroni puts alpha_dim at 0.00147. A bootstrap over a window of W rows has
about W * alpha_dim / 2 observations in each tail -- 1.47 at W = 2000, so its "quantile" is
just the window's extreme value. Fifty would need W near 68,000, at which point the
baseline holds 2.3M values and is not bounded-memory in any useful sense.

The window has to grow as c / alpha_dim, so it grows with D. That is a structural limit on
resampling under a memory bound, and it is exactly what RBULT avoids: a P-square estimator
accumulates the z-quantile across every chunk seen so far in five markers, independent of
how deep the quantile is. Reporting the limit is worth more than reporting a broken arm.

THE PERCENTILE ARM USES W = 2000
--------------------------------
Matching what the original TEP script did -- a deque(maxlen=2000) the file called a
"Sliding-Window Bootstrap" although it never resampled -- so these numbers stay comparable
with the ones already published for these modes. Note this differs from AI4I, MetroPT-3,
Industrial Pump and Water Pump, whose percentile arm keeps the full history.

MODES
-----
  Mode 1  50/50 G:H, base rate      the nominal operating point, the reference
  Mode 3  90/10 G:H, base rate      extreme composition skew; 23 of 34 channels differ
                                    from Mode 1 by over 5%, and it is the mode whose
                                    per-feature violation AUC is 0.448 while the summed
                                    statistic reaches 0.859 -- its signal is spread across
                                    dimensions rather than concentrated in one
  Mode 5  10/90 G:H, max rate       skew and maximum load together, the hardest point

Mode 4 is skipped: maximum load at Mode 1's composition, which Mode 5 already covers in
combination with skew.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.exp_spc_benchmark import run_spc_benchmark
from experiments.exp_tep_benchmark import load_and_preprocess_tep_data

RUN_LENGTH = 600
MODES = [
    ('1', 'Mode 1 (50/50 G:H, base rate)'),
    ('3', 'Mode 3 (90/10 G:H, base rate)'),
    ('5', 'Mode 5 (10/90 G:H, max rate)'),
]


def difference_within_runs(df, features, label_col='failure_label'):
    """First-order difference inside each simulation run, never across a boundary."""
    n_runs = len(df) // RUN_LENGTH
    blocks = []
    for i in range(n_runs):
        blk = df.iloc[i * RUN_LENGTH:(i + 1) * RUN_LENGTH]
        d = blk[features].diff().iloc[1:]
        d[label_col] = blk[label_col].iloc[1:].values
        blocks.append(d)
    out = pd.concat(blocks, ignore_index=True)
    print(f"Differenced within runs: {n_runs} x {RUN_LENGTH - 1} = {len(out):,} rows")
    return out


def run_mode(mode: str, label: str) -> dict:
    df, features = load_and_preprocess_tep_data(
        f'TEPDataset_M1_M5/TEPDataset_Mode{mode}.pickle')
    d = difference_within_runs(df, list(features))
    return run_spc_benchmark(
        df=d, features=list(features), label_col='failure_label',
        dataset_label=f'Tennessee Eastman Process -- {label}',
        csv_output=f'results/spc_tep_mode{mode}_v2_results.csv',
        md_output=f'results/spc_tep_mode{mode}_v2_comparison.md',
        chunk_size=RUN_LENGTH - 1,
        percentile_window=2000,
        run_bootstrap=False,
        run_ablation=False)


if __name__ == '__main__':
    wanted = sys.argv[1:] or [m for m, _ in MODES]
    for mode, label in MODES:
        if mode in wanted:
            print(f"\n{'#' * 100}\n# TEP {label}\n{'#' * 100}")
            run_mode(mode, label)
