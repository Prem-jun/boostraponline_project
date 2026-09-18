"""Is differencing warranted? A stationarity check per channel
=============================================================

Three Tier 2 benchmarks -- Water Pump, MetroPT-3 and Industrial Pump -- apply no
differencing and carry no recorded decision about it, not even a comment. Only AI4I
(removed it, with reasons) and TEP (applies it within runs, behind a flag) do.

That gap sits exactly where it matters most: Water Pump and MetroPT-3 are the two
genuine time series in the suite, at lag-1 autocorrelation 0.998 and 0.970.

Reported per channel, because AI4I taught this the hard way -- a single pooled
autocorrelation of 0.008 turned out to be one channel's value while three others
exceeded 0.93.

Columns:
  lag-1      autocorrelation at lag 1
  ADF t      Dickey-Fuller t on dv_t = a + b*v_{t-1} + e. Below -2.86 rejects a unit
             root at 5%. NOT augmented: with serially correlated residuals the
             magnitude is overstated, so read the sign and the margin, not the value.
  drift/sd   total movement of the fitted line across the series, in standard deviations
  monotone%  share of non-decreasing steps; near 100% marks a cumulative counter, the
             shape that made AI4I's differenced Tool wear an artefact

Original check for the three Tier 2 datasets that carry no recorded decision
about differencing. Reports per channel, because AI4I showed a single pooled figure
can be the value of one channel and mislead."""
import sys, io, contextlib, numpy as np, pandas as pd
sys.path.insert(0, '.')
from experiments.exp_alpha_filter_ablation import load

def adf_like(v):
    """Dickey-Fuller regression without statsmodels: dv_t = a + b*v_{t-1} + e.
    b near 0 means a unit root (random walk); strongly negative means mean-reverting."""
    v = np.asarray(v, float); dv = np.diff(v); x = v[:-1]
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, dv, rcond=None)
    resid = dv - X @ beta
    se = np.sqrt((resid @ resid) / (len(dv) - 2) * np.linalg.inv(X.T @ X)[1, 1])
    return beta[1] / se if se > 0 else np.nan   # ADF t-statistic; < -2.86 rejects unit root at 5%

def report(key, label):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df, feats, lab = load(key)
    print(f'\n{"="*104}\n{label}   N={len(df):,}  D={len(feats)}\n{"="*104}')
    print(f'{"channel":<22}{"lag-1":>9}{"ADF t":>10}{"drift/sd":>10}{"mean 1st/2nd half":>20}{"monotone%":>11}   สรุป')
    for f in feats:
        v = df[f].values.astype(float)
        v = v[~np.isnan(v)]
        if v.size < 100 or np.std(v) == 0:
            print(f'{f[:21]:<22}{"คงที่หรือสั้นเกินไป":>50}'); continue
        ac = np.corrcoef(v[:-1], v[1:])[0, 1]
        t = adf_like(v)
        slope = np.polyfit(np.arange(v.size), v, 1)[0]
        drift = slope * v.size / np.std(v)            # การเลื่อนรวมทั้งอนุกรม เป็นหน่วย sd
        h = v.size // 2
        mean_shift = (v[h:].mean() - v[:h].mean()) / np.std(v)
        mono = float(np.mean(np.diff(v) >= 0))         # สัดส่วนก้าวที่ไม่ลดลง -> จับตัวนับสะสม
        verdict = []
        if abs(ac) > 0.9: verdict.append('autocorr สูง')
        if t > -2.86: verdict.append('unit root')
        if abs(drift) > 1.0: verdict.append('มี trend')
        if mono > 0.97: verdict.append('ตัวนับสะสม')
        print(f'{f[:21]:<22}{ac:>+9.4f}{t:>10.2f}{drift:>+10.2f}{mean_shift:>+20.2f}{mono*100:>10.1f}%   {", ".join(verdict) or "นิ่ง"}')

for k, l in [('waterpump', 'Water Pump (sensor.csv)'),
             ('metropt3', 'MetroPT-3'),
             ('pump', 'Industrial Pump')]:
    try: report(k, l)
    except Exception as e: print(f'\n{l}: ERROR {type(e).__name__}: {e}')
