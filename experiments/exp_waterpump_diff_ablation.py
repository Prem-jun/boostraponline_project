"""Does differencing help RBULT on Water Pump? A paired run, proposed method only.

results/STATIONARITY_CHECK.md argued against differencing this dataset: all ten channels
reject a unit root by a wide margin (Dickey-Fuller t from -5.87 to -25.25 against -2.86),
so they are mean-reverting with slow dynamics rather than random walks, and differencing a
mean-reverting series discards the level a control chart exists to monitor. This measures
that argument instead of resting on it.

Only RBULT is run. The baselines cost about an hour on this dataset, almost all of it the
bootstrap arm, and they answer a different question -- this one is about whether one
preprocessing step helps one method, so the comparison that matters is RBULT against
itself.

Everything is held fixed but the transform: same loader, same seed, same k, same alarm
rule. The stream is one continuous series (a single pump at a strict 60-second cadence over
152 days with no gaps), so a plain first-order difference is correct here; unlike TEP there
are no run boundaries to avoid differencing across. The first row is lost and labels are
realigned.

The width reference is recomputed from each version's own in-control rows, so the ratio
keeps meaning "wide relative to what this data needs". Widths in raw units are NOT
comparable between the two; the ratio, coverage, detection, FAR, ARL and state columns are.

Pre-registered expectation, written before the run: if the analytical argument holds,
differencing should cost detection and coverage, because the level it removes is the
quantity being monitored. Per-feature width ratios are reported as well, to settle whether
sensor_13 -- which drifts 1.94 sd, the largest in the suite -- is what drives the
undifferenced run's width ratio of 1.396.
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
from experiments.exp_waterpump_benchmark import load_and_preprocess_waterpump_data

K = 500
LABEL = 'failure_label'
_buf = io.StringIO()


def run_one(df, features, tag):
    n_chunks = int(np.ceil(len(df) / K))
    C = max(1, int(np.ceil(0.05 * K)))
    labels = [1 if df[LABEL].iloc[i * K:(i + 1) * K].sum() > 0 else 0 for i in range(n_chunks)]
    alpha_dim = 0.05 / len(features)
    ref = _reference_widths(df, features, LABEL, alpha_dim)

    with contextlib.redirect_stdout(_buf):
        ch = RBULTControlChart(features=features, minmax_flag=False, outlier_filter=True,
                               alpha_sys=0.05, fwer_correction='bonferroni', seed=RBULT_SEED)
        for i in range(n_chunks):
            ch.update_chunk(df.iloc[i * K:(i + 1) * K], ooc_threshold_count=C)
        m = ch.compute_spc_metrics(true_labels=labels, sample_df=df)

    raw = {f: df[f].values for f in features}
    b = ch.get_control_limits()
    m.update(_bound_metrics(raw, features, {f: tuple(b[f]) for f in features}, ref))
    m['detection_pct'] = _detection_rate(ch.history, labels)
    m.update(_preq_rates(ch.history, labels))
    m.update(_preq_arls(ch.history, labels))
    m['preq_coverage_pct'] = m.get('prequential_coverage_pct')
    m['preq_joint_coverage_pct'] = m.get('prequential_joint_coverage_pct')
    pw = m.get('prequential_width_per_feature', {})
    m['preq_width_ratio'] = _width_ratio(pw, ref, features)
    m['state_values'] = ch.state_cardinality()
    m['state_kb_c'] = ch.state_bytes_kb()
    m['variant'] = tag
    m['_per_feature_ratio'] = {f: (pw[f] / ref[f] if ref.get(f, 0) > 0 else np.nan)
                               for f in features}
    m['_chunk_far_pct'] = m['false_alarm_rate'] * 100
    return m


if __name__ == '__main__':
    with contextlib.redirect_stdout(_buf):
        df, features = load_and_preprocess_waterpump_data('sensor.csv')
    features = list(features)

    d = df[features].diff().iloc[1:].reset_index(drop=True)
    d[LABEL] = df[LABEL].iloc[1:].values

    print(f'Water Pump: {len(df):,} rows, D = {len(features)}, k = {K}')
    print(f'differenced: {len(d):,} rows\n')

    a = run_one(df, features, 'raw (no diff)')
    b = run_one(d, features, 'first-order diff')

    ROWS = [('Coverage 1-step (%)', 'preq_coverage_pct', '{:.2f}'),
            ('Joint Cov. 1-step (%)', 'preq_joint_coverage_pct', '{:.2f}'),
            ('Width ratio 1-step', 'preq_width_ratio', '{:.3f}'),
            ('Detection 1-step (%)', 'preq_detection_pct', '{:.2f}'),
            ('Chunk FAR 1-step (%)', 'preq_chunk_far_pct', '{:.2f}'),
            ('ARL0 1-step', 'preq_arl_0', '{:.2f}'),
            ('ARL1 1-step', 'preq_arl_1', '{:.2f}'),
            ('State values', 'state_values', '{:.0f}'),
            ('State KB', 'state_kb_c', '{:.2f}')]
    print(f'{"metric":<26}{"raw":>14}{"differenced":>16}')
    print('-' * 56)
    for lab, k, fmt in ROWS:
        print(f'{lab:<26}{fmt.format(a[k]):>14}{fmt.format(b[k]):>16}')

    print(f'\nper-feature width ratio (1-step-ahead)')
    print(f'{"channel":<12}{"raw":>10}{"differenced":>14}{"drift/sd":>11}')
    DRIFT = {'sensor_00': 0.25, 'sensor_01': 0.20, 'sensor_02': -0.09, 'sensor_03': 0.66,
             'sensor_04': 0.24, 'sensor_06': 0.80, 'sensor_10': 0.62, 'sensor_11': 0.73,
             'sensor_12': 0.58, 'sensor_13': 1.94}
    for f in features:
        print(f'{f:<12}{a["_per_feature_ratio"][f]:>10.3f}{b["_per_feature_ratio"][f]:>14.3f}'
              f'{DRIFT.get(f, float("nan")):>+11.2f}')

    out = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('_')
                         and not isinstance(v, dict)} for r in (a, b)])
    out.to_csv('results/waterpump_diff_ablation.csv', index=False)
    print('\nwrote results/waterpump_diff_ablation.csv')
