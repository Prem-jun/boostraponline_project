"""
AI4I detection, broken out by failure mode
==========================================

The four-method benchmark reports one pooled detection figure per chart, and that pools
five failure modes whose detectability differs completely. From the dataset's own
construction rules:

  HDF  air-process temperature gap < 8.6 K and speed < 1380 rpm   -> a condition on two
  PWF  torque x angular speed outside 3,500-9,000 W                  monitored variables
  OSF  tool wear x torque above a Type-dependent threshold           directly
  TWF  tool wear reaches a random point in 200-240 min             -> a cumulative count
  RNF  0.1% chance regardless of any parameter                     -> NO SIGNAL AT ALL

RNF is undetectable by construction: nothing in the data distinguishes those rows. Pooling
it into a single detection rate charges every method for failures that carry no information,
and hides whether the remaining modes are being found.

ATTRIBUTION MUST BE PER SAMPLE, NOT PER CHUNK. A first version of this script scored a
chunk as a hit for mode m if it alarmed and contained any row with m set. That cannot
attribute anything: 66 of the 94 failing chunks carry two or more modes, and only 1 chunk
in the whole file carries RNF alone. The tell was that a percentile baseline "detected"
86.7% of RNF-bearing chunks -- impossible, since RNF is random by construction, and in fact
produced by the other modes sharing those chunks.

So the unit here is the SAMPLE. Each row carries its own mode flags, so asking whether that
row falls outside the final limits attributes cleanly. The limits come from streaming the
data once per chart; scoring is then per row against those limits.

This measures a different thing from the chunk-level benchmark and does not replace it --
a chart alarms on chunks, not rows. It answers only "does this failure mode leave a visible
mark in the monitored variables", which is the question the pooled figure obscures.

Caveats that apply to every number here:

  - Only 6 of 100 chunks are in-control, so any chunk-level false alarm figure is 0/6 at
    best. A Clopper-Pearson interval on 0/6 runs 0-46%.
  - A percentile baseline must be calibrated against the alarm threshold, not chosen
    independently. A 95% interval with C = 5 out of k = 100 alarms with probability 0.564
    on in-control data -- a coin flip, not a chart. The baselines here are scored per
    sample, where that interaction does not arise.
"""

import os
import sys
import io
import contextlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from online_bootstrap.spc_rbult import RBULTControlChart

CSV = 'ai4i2020_Predictive Maintenance Dataset.csv'
FEATURES = ['Air temperature [K]', 'Process temperature [K]',
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
MODES = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
K = 100
C = 5                       # ceil(0.05 * k), the rule used throughout
ALPHA = 0.05

_buf = io.StringIO()


def alarms_rbult(df, seed=99):
    np.random.seed(seed)
    out = []
    with contextlib.redirect_stdout(_buf):
        chart = RBULTControlChart(features=FEATURES, minmax_flag=False, outlier_filter=True,
                                  alpha_sys=ALPHA, fwer_correction='bonferroni',
                                  alpha_driven_filter=True)
        for i in range(int(np.ceil(len(df) / K))):
            r = chart.update_chunk(df.iloc[i * K:(i + 1) * K])
            out.append(bool(r['any_ooc']))
    return np.array(out)


def outside_rate_by_mode(df, lo, hi, present_rows, in_ctrl_rows):
    """Per-sample attribution: fraction of rows carrying each mode that fall outside the
    limits on at least one monitored feature."""
    out = np.zeros(len(df), bool)
    for f in FEATURES:
        v = df[f].values
        out |= (v < lo[f]) | (v > hi[f])
    rec = {'sample_far': float(out[in_ctrl_rows].mean() * 100)}
    for m, mask in present_rows.items():
        rec[m] = float(out[mask].mean() * 100) if mask.sum() else np.nan
    return rec


def alarms_static(df, lo, hi):
    """Any chart with fixed per-feature limits: alarm when >= C points of any one feature
    fall outside. Same aggregation rule the benchmark applies to every method."""
    out = []
    for i in range(int(np.ceil(len(df) / K))):
        ch = df.iloc[i * K:(i + 1) * K]
        hit = False
        for f in FEATURES:
            v = ch[f].values
            if int(np.sum((v < lo[f]) | (v > hi[f]))) >= C:
                hit = True
                break
        out.append(hit)
    return np.array(out)


def shewhart_limits(df, L=3.0):
    return ({f: df[f].mean() - L * df[f].std() for f in FEATURES},
            {f: df[f].mean() + L * df[f].std() for f in FEATURES})


def percentile_limits(df, alpha=ALPHA):
    a = alpha / 2
    return ({f: df[f].quantile(a) for f in FEATURES},
            {f: df[f].quantile(1 - a) for f in FEATURES})


if __name__ == '__main__':
    df = pd.read_csv(CSV)
    n_chunks = int(np.ceil(len(df) / K))
    chunk_of = np.repeat(np.arange(n_chunks), K)[:len(df)]

    # which chunks contain which modes, and which are in-control
    present = {m: np.zeros(n_chunks, bool) for m in MODES}
    for m in MODES:
        for c in np.unique(chunk_of[df[m].values == 1]):
            present[m][c] = True
    any_fail = np.zeros(n_chunks, bool)
    for c in np.unique(chunk_of[df['Machine failure'].values == 1]):
        any_fail[c] = True
    in_control = ~any_fail

    print(f'{n_chunks} chunks of {K}: {int(in_control.sum())} in-control, '
          f'{int(any_fail.sum())} with a failure')
    print('chunks containing each mode: '
          + ', '.join(f'{m} {int(present[m].sum())}' for m in MODES) + '\n')

    lo_s, hi_s = shewhart_limits(df)
    lo_p, hi_p = percentile_limits(df)
    methods = {
        'Shewhart 3-sigma': alarms_static(df, lo_s, hi_s),
        'Percentile 95%': alarms_static(df, lo_p, hi_p),
        'RBULT-SPC': alarms_rbult(df),
    }

    # ---- per-sample attribution ---------------------------------------------------------
    present_rows = {m: (df[m].values == 1) for m in MODES}
    in_ctrl_rows = (df[MODES].sum(axis=1).values == 0) & (df['Machine failure'].values == 0)
    print(f'rows: {int(in_ctrl_rows.sum())} carrying no failure mode; '
          + ', '.join(f'{m} {int(v.sum())}' for m, v in present_rows.items()) + '\n')

    np.random.seed(99)
    with contextlib.redirect_stdout(_buf):
        ch = RBULTControlChart(features=FEATURES, minmax_flag=False, outlier_filter=True,
                               alpha_sys=ALPHA, fwer_correction='bonferroni',
                               alpha_driven_filter=True)
        for i in range(n_chunks):
            ch.update_chunk(df.iloc[i * K:(i + 1) * K])
    b = ch.get_control_limits()
    lo_r = {f: b[f][0] for f in FEATURES}
    hi_r = {f: b[f][1] for f in FEATURES}

    samp = []
    for nm, (lo, hi) in [('Shewhart 3-sigma', (lo_s, hi_s)),
                         ('Percentile 95%', (lo_p, hi_p)),
                         ('RBULT-SPC', (lo_r, hi_r))]:
        r = outside_rate_by_mode(df, lo, hi, present_rows, in_ctrl_rows)
        r['method'] = nm
        samp.append(r)
    sdf = pd.DataFrame(samp).set_index('method')[['sample_far'] + MODES]
    sdf.to_csv('results/ai4i_failure_modes_persample.csv')
    print('PER-SAMPLE: % of rows carrying each mode that fall outside the limits')
    print('(sample_far is the same measure on rows carrying no mode -- the reference)')
    print(sdf.round(1).to_string())
    print('\nlift over the false alarm rate -- 1.0 means the mode leaves no visible mark')
    print(sdf[MODES].div(sdf.sample_far, axis=0).round(2).to_string())
    print()

    rows = []
    for name, al in methods.items():
        rec = {'method': name,
               'alarmed_chunks': int(al.sum()),
               'false_alarms': int((al & in_control).sum()),
               'in_control_n': int(in_control.sum()),
               'pooled_detect': float((al & any_fail).sum() / any_fail.sum() * 100)}
        for m in MODES:
            d = int(present[m].sum())
            rec[m] = float((al & present[m]).sum() / d * 100) if d else np.nan
            rec[f'{m}_n'] = d
        rows.append(rec)

    out = pd.DataFrame(rows)
    os.makedirs('results', exist_ok=True)
    out.to_csv('results/ai4i_failure_modes.csv', index=False)
    print('wrote results/ai4i_failure_modes.csv\n')

    pd.set_option('display.width', 250)
    print('detection rate (%) of chunks containing each mode')
    print(out.set_index('method')[['pooled_detect'] + MODES].round(1).to_string())
    print('\nchunks alarmed / false alarms (out of '
          f'{int(in_control.sum())} in-control)')
    print(out.set_index('method')[['alarmed_chunks', 'false_alarms']].to_string())
