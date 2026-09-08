"""
Ablation: does binding the Bonferroni correction to the spike filter matter?
============================================================================

Varies exactly one thing in RBULT-SPC and holds everything else fixed:

  A (baseline)  Algorithm 4 uses a hardcoded z threshold of 3.0
  B (proposed)  the threshold is the (1 - alpha_dim) quantile of |x - mu*| / sigma*,
                accumulated across chunks by a P-square estimator

Motivation: alpha_dim was computed and reported but never reached the estimator, so limits
were identical for D = 2 and D = 34 and joint coverage decayed as (marginal)^D. Arm B is
the smallest change that makes the correction actually bind.

Only RBULT is varied; the three baselines do not consume alpha_dim and are unaffected.

`efficiency` is the key column: the interval width divided by an ORACLE width, the
empirical (alpha_dim/2, 1 - alpha_dim/2) quantile span of the data itself. 1.0 means
correctly calibrated for the target level. It is not 1.0 for a well-behaved chart at
width_ratio_global = 1.0, because a 1 - alpha_dim interval is legitimately wider than the
0.5-99.5 percentile span that ratio uses as its reference.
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

_buf = io.StringIO()

DATASETS = [
    ('AI4I 2020', 'ai4i', 100),
    ('MetroPT-3', 'metropt3', 1000),
    ('Industrial Pump', 'pump', 200),
    ('Water Pump', 'waterpump', 500),
    ('TEP Mode 1', 'tep1', 600),
    ('TEP Mode 3', 'tep3', 600),
    ('TEP Mode 4', 'tep4', 600),
    ('TEP Mode 5', 'tep5', 600),
]


def load(key):
    """Return (df, features, label_col). Mirrors each benchmark script's loader."""
    if key == 'ai4i':
        df = pd.read_csv('ai4i2020_Predictive Maintenance Dataset.csv')
        return df, ['Air temperature [K]', 'Process temperature [K]',
                    'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'], 'Machine failure'
    if key == 'metropt3':
        from experiments.exp_metropt3_benchmark import load_and_label_metropt3
        df = load_and_label_metropt3('MetroPT3/MetroPT3_AirCompressor.csv')
        return df, ['TP2', 'TP3', 'H1', 'DV_pressure', 'Reservoirs',
                    'Oil_temperature', 'Motor_current'], 'failure_label'
    if key == 'pump':
        from experiments.exp_pump_benchmark import load_and_preprocess_pump_data
        df = load_and_preprocess_pump_data('Large_Industrial_Pump_Maintenance_Dataset.csv')
        return df, ['Temperature', 'Vibration', 'Pressure', 'Flow_Rate', 'RPM'], 'Maintenance_Flag'
    if key == 'waterpump':
        from experiments.exp_waterpump_benchmark import load_and_preprocess_waterpump_data
        df, feats = load_and_preprocess_waterpump_data('sensor.csv')
        return df, list(feats), 'failure_label'
    if key.startswith('tep'):
        from experiments.exp_tep_benchmark import load_and_preprocess_tep_data
        df, feats = load_and_preprocess_tep_data(
            f"TEPDataset_M1_M5/TEPDataset_Mode{key.replace('tep', '')}.pickle")
        return df, list(feats), 'failure_label'
    raise ValueError(key)


def oracle_widths(df, features, alpha_dim):
    """Empirical (alpha_dim/2, 1 - alpha_dim/2) span per feature — the correctly
    calibrated interval for this target level, used as the efficiency denominator."""
    out = {}
    for f in features:
        v = df[f].dropna().values
        if len(v) < 2 or v.std() == 0:
            continue
        lo, hi = np.quantile(v, [alpha_dim / 2, 1 - alpha_dim / 2])
        if hi > lo:
            out[f] = hi - lo
    return out


def run_arm(df, features, label_col, k, alpha_driven, seed=99):
    n_chunks = int(np.ceil(len(df) / k))
    labels = [1 if df.iloc[i * k:(i + 1) * k][label_col].sum() > 0 else 0
              for i in range(n_chunks)]
    np.random.seed(seed)
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(_buf):
        chart = RBULTControlChart(features=features, minmax_flag=False, outlier_filter=True,
                                  alpha_sys=0.05, fwer_correction='bonferroni',
                                  alpha_driven_filter=alpha_driven)
        for i in range(n_chunks):
            chart.update_chunk(df.iloc[i * k:(i + 1) * k])
        m = chart.compute_spc_metrics(true_labels=labels, sample_df=df)
    elapsed = time.perf_counter() - t0

    orc = oracle_widths(df, features, chart.alpha_dim)
    bounds = chart.get_control_limits()
    eff = np.mean([(bounds[f][1] - bounds[f][0]) / orc[f] for f in orc]) if orc else np.nan
    theta = np.mean([chart.engines[f].outlier_threshold for f in features])

    return {
        'alpha_dim': chart.alpha_dim, 'theta_mean': theta,
        'coverage': m['overall_coverage_pct'], 'joint': m.get('joint_coverage_pct'),
        'preq_coverage': m.get('prequential_coverage_pct'),
        'preq_joint': m.get('prequential_joint_coverage_pct'),
        'chunk_far': m.get('false_alarm_rate', np.nan) * 100,
        'arl_0': m.get('arl_0'), 'arl_1': m.get('arl_1'),
        'mean_width': m.get('mean_interval_width'),
        'width_ratio_local': m.get('width_ratio_local'),
        'width_ratio_global': m.get('width_ratio_global'),
        'efficiency_vs_oracle': eff,
        'ram_kb': m['peak_memory_kb'], 'latency_ms': m['avg_latency_ms'],
        'total_time_sec': elapsed,
    }


if __name__ == '__main__':
    rows = []
    for name, key, k in DATASETS:
        print(f'\n=== {name} (k={k}) ===', flush=True)
        with contextlib.redirect_stdout(_buf):
            df, feats, label_col = load(key)
        for arm, adf in [('A_fixed_3.0', False), ('B_alpha_driven', True)]:
            r = run_arm(df, feats, label_col, k, adf)
            r.update({'dataset': name, 'D': len(feats), 'N': len(df),
                      'chunk_k': k, 'arm': arm})
            rows.append(r)
            print(f"  {arm:<16} joint {r['joint']:6.2f}%  efficiency {r['efficiency_vs_oracle']:5.2f}"
                  f"  theta {r['theta_mean']:.2f}  ({r['total_time_sec']:.0f}s)", flush=True)
        del df

    cols = ['dataset', 'D', 'N', 'chunk_k', 'arm', 'alpha_dim', 'theta_mean',
            'coverage', 'joint', 'preq_coverage', 'preq_joint',
            'chunk_far', 'arl_0', 'arl_1', 'mean_width', 'width_ratio_local',
            'width_ratio_global', 'efficiency_vs_oracle', 'ram_kb', 'latency_ms']
    out = pd.DataFrame(rows)[cols]
    os.makedirs('results', exist_ok=True)
    out.to_csv('results/alpha_filter_ablation.csv', index=False)
    print('\nwrote results/alpha_filter_ablation.csv')

    pd.set_option('display.width', 220)
    print('\n' + '=' * 100)
    piv = out.pivot_table(index=['dataset', 'D'], columns='arm',
                          values=['joint', 'efficiency_vs_oracle'])
    print(piv.round(2).to_string())
