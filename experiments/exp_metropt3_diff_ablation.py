"""Does differencing help RBULT on MetroPT-3? A paired run, proposed method only.

Same question and same design as experiments/exp_waterpump_diff_ablation.py, which found
differencing cost detection (41.67% -> 27.78%) and delay (ARL1 1.40 -> 2.40) while the
apparent gains in coverage and false alarms were side effects of an interval that went from
1.40x the reference to 2.55x. results/STATIONARITY_CHECK.md argued against differencing
both datasets on the same grounds: all seven channels here reject a unit root by a wide
margin (Dickey-Fuller t from -36.8 to -335.5), so they are mean-reverting rather than random
walks, and differencing discards the level a control chart exists to monitor.

Only RBULT is run. The baselines answer a different question; this one is whether one
preprocessing step helps one method, so the comparison that matters is RBULT against itself.
Everything else is held fixed: same loader, same seed, same k, same alarm rule.

GAPS ARE NOT DIFFERENCED ACROSS
-------------------------------
Unlike Water Pump, which is a strict 60-second stream with no gaps, MetroPT-3 has 331 gaps
over 60 seconds and the longest is 48 hours. A plain diff across one of those subtracts
readings taken two days apart and calls the result a one-step change -- the same error that
made AI4I's differenced Tool wear an artefact, and the reason TEP differences within runs
only. Differences spanning a gap are dropped here, which costs 331 rows out of 1.5M.

The width reference is recomputed from each version's own in-control rows, so the ratio
keeps meaning "wide relative to what this data needs". Raw widths are NOT comparable between
the two runs; the ratio, coverage, detection, FAR, ARL and state columns are.

Pre-registered expectation: differencing should cost detection, as it did on Water Pump.
RBULT's detection here is already 11.43%, the lowest in the suite, so if differencing helps
anywhere it would be visible.
"""
import os
import sys
import io
import contextlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from online_bootstrap.spc_rbult import RBULTControlChart
from experiments.exp_spc_benchmark import (
    _reference_widths, _bound_metrics, _detection_rate, _preq_rates, _preq_arls,
    _width_ratio, RBULT_SEED,
)
from experiments.exp_metropt3_benchmark import load_and_label_metropt3
from experiments.exp_metropt3_v2 import METROPT3_FEATURES as F

K = 1000
LABEL = 'failure_label'
GAP_SECONDS = 60.0
_buf = io.StringIO()


def run_one(df, tag):
    n_chunks = int(np.ceil(len(df) / K))
    C = max(1, int(np.ceil(0.05 * K)))
    labels = [1 if df[LABEL].iloc[i * K:(i + 1) * K].sum() > 0 else 0 for i in range(n_chunks)]
    ref = _reference_widths(df, F, LABEL, 0.05 / len(F))

    with contextlib.redirect_stdout(_buf):
        ch = RBULTControlChart(features=F, minmax_flag=False, outlier_filter=True,
                               alpha_sys=0.05, fwer_correction='bonferroni', seed=RBULT_SEED)
        for i in range(n_chunks):
            ch.update_chunk(df.iloc[i * K:(i + 1) * K], ooc_threshold_count=C)
        m = ch.compute_spc_metrics(true_labels=labels, sample_df=df)

    b = ch.get_control_limits()
    m.update(_bound_metrics({f: df[f].values for f in F}, F,
                            {f: tuple(b[f]) for f in F}, ref))
    m['detection_pct'] = _detection_rate(ch.history, labels)
    m.update(_preq_rates(ch.history, labels))
    m.update(_preq_arls(ch.history, labels))
    m['preq_coverage_pct'] = m.get('prequential_coverage_pct')
    m['preq_joint_coverage_pct'] = m.get('prequential_joint_coverage_pct')
    pw = m.get('prequential_width_per_feature', {})
    m['preq_width_ratio'] = _width_ratio(pw, ref, F)
    m['state_values'] = ch.state_cardinality()
    m['state_kb_c'] = ch.state_bytes_kb()
    m['variant'] = tag
    m['_per_feature_ratio'] = {f: (pw[f] / ref[f] if ref.get(f, 0) > 0 else np.nan) for f in F}
    m['_chunk_far_pct'] = m['false_alarm_rate'] * 100
    return m


if __name__ == '__main__':
    with contextlib.redirect_stdout(_buf):
        df = load_and_label_metropt3('MetroPT3/MetroPT3_AirCompressor.csv')

    dt = pd.to_datetime(df['timestamp'])
    gap = dt.diff().dt.total_seconds().values > GAP_SECONDS
    d = df[F].diff()
    d.loc[gap, :] = np.nan                      # never difference across a gap
    d = d.iloc[1:].copy()
    d[LABEL] = df[LABEL].iloc[1:].values
    dropped = int(d[F].isna().any(axis=1).sum())
    d = d.dropna(subset=F).reset_index(drop=True)

    print(f'MetroPT-3: {len(df):,} rows, D = {len(F)}, k = {K}')
    print(f'differenced: {len(d):,} rows  (dropped {dropped:,} spanning gaps > {GAP_SECONDS:.0f}s)\n')

    a = run_one(df, 'raw (no diff)')
    b = run_one(d, 'first-order diff')

    ROWS = [('Coverage 1-step (%)', 'preq_coverage_pct', '{:.2f}'),
            ('Joint Cov. 1-step (%)', 'preq_joint_coverage_pct', '{:.2f}'),
            ('Width ratio 1-step', 'preq_width_ratio', '{:.3f}'),
            ('Detection 1-step (%)', 'preq_detection_pct', '{:.2f}'),
            ('Chunk FAR 1-step (%)', 'preq_chunk_far_pct', '{:.2f}'),
            ('ARL0 1-step', 'preq_arl_0', '{:.2f}'),
            ('ARL1 1-step', 'preq_arl_1', '{:.2f}'),
            ('State values', 'state_values', '{:.0f}')]
    print(f'{"metric":<26}{"raw":>14}{"differenced":>16}')
    print('-' * 56)
    for lab, k, fmt in ROWS:
        print(f'{lab:<26}{fmt.format(a[k]):>14}{fmt.format(b[k]):>16}')

    print(f'\nper-feature width ratio (1-step-ahead)')
    print(f'{"channel":<18}{"raw":>10}{"differenced":>14}')
    for f in F:
        print(f'{f:<18}{a["_per_feature_ratio"][f]:>10.3f}{b["_per_feature_ratio"][f]:>14.3f}')

    out = pd.DataFrame([{k: v for k, v in r.items()
                         if not k.startswith('_') and not isinstance(v, dict)} for r in (a, b)])
    out.to_csv('results/metropt3_diff_ablation.csv', index=False)
    print('\nwrote results/metropt3_diff_ablation.csv')
