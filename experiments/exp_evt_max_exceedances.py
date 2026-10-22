"""
Sweep max_exceedances for the EVT-GPD chart.

Why
---
max_exceedances is the circular-buffer size per tail per feature, and it is
the whole of EVT's state:

    state = 2 * max_exceedances * D + ~10 * D

At the default of 500 and D = 34 that is 33,399 values against RBULT's
2,066, so EVT trades away the bounded-memory claim that is the only thing
Paper 1 can currently defend. The default has never been varied -- every
EVT number in this project so far used 500 because that is what the module
shipped with.

This sweep asks where accuracy starts to degrade, and whether EVT can reach
RBULT's state scale while still fitting a GPD at all.

Note the floor: min_fit_n = 30, so a buffer smaller than 30 can never reach
the GPD path and falls back to the empirical quantile every time. M = 30 is
therefore the smallest setting at which EVT is still EVT, giving
2 * 30 * 34 + 340 = 2,380 values at D = 34 -- within 15% of RBULT.

Design
------
Same generator, seed and protocol as exp_evt_synthetic.py so the M = 500
column reproduces that run's EVT rows exactly. Only max_exceedances varies.

Output
------
results/evt_max_exceedances_results.csv
results/evt_max_exceedances_comparison.md
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'spc_evt_gpd',
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 'online_bootstrap', 'spc_evt_gpd.py'),
)
_evt = importlib.util.module_from_spec(_spec)
sys.modules['spc_evt_gpd'] = _evt
_spec.loader.exec_module(_evt)
EVTControlChart = _evt.EVTControlChart

SEED = 99
ALPHA_SYS = 0.05
CHUNK_SIZE = 100
N_CHUNKS = 100
WARMUP_CHUNKS = 20
MIN_FIT_N = 30                      # the module default; the floor on M

DIMENSIONS = [1, 5, 10, 34]
MAX_EXC_GRID = [30, 50, 100, 200, 500, 1000]   # 500 = current default

# RBULT's measured state at each D, averaged over the five distributions in
# results/evt_gpd_synthetic_results.csv. Used only to annotate the report.
RBULT_STATE = {1: 56, 5: 284, 10: 571, 34: 2066}

OUT_CSV = 'results/evt_max_exceedances_results.csv'
OUT_MD = 'results/evt_max_exceedances_comparison.md'

DISTRIBUTIONS = {
    'Normal(0,1)':      stats.norm(0, 1),
    't(4)':             stats.t(4),
    'Gamma(2,1)':       stats.gamma(2, scale=1),
    'Uniform(0,1)':     stats.uniform(0, 1),
    'Lognormal(0,0.5)': stats.lognorm(0.5),
}


def run_cell(dist, D: int, max_exc: int) -> dict:
    feats = [f'f{i}' for i in range(D)]
    alpha_dim = ALPHA_SYS / D
    o_width = float(dist.ppf(1 - alpha_dim / 2) - dist.ppf(alpha_dim / 2))

    # Same stream as exp_evt_synthetic.py for this (distribution, D).
    rng = np.random.default_rng(SEED + D)
    stream = [pd.DataFrame(dist.rvs(size=(CHUNK_SIZE, D), random_state=rng),
                           columns=feats)
              for _ in range(N_CHUNKS)]

    quiet = io.StringIO()
    t0 = time.perf_counter()
    chart = EVTControlChart(
        features=feats, alpha_sys=ALPHA_SYS, warmup_chunks=WARMUP_CHUNKS,
        chunk_size=CHUNK_SIZE, max_exceedances=max_exc, min_fit_n=MIN_FIT_N,
        seed=SEED,
    )

    n = cov = left = right = 0
    w_sum = 0.0
    w_n = 0
    joint_n = joint_cov = 0
    for i, chunk in enumerate(stream):
        with contextlib.redirect_stdout(quiet):
            rec = chart.update_chunk(chunk)
        if i < WARMUP_CHUNKS:
            continue
        inside = np.ones(len(chunk), dtype=bool)
        for f in feats:
            lcl, ucl = rec['bounds'].get(f, (np.nan, np.nan))
            v = chunk[f].to_numpy()
            if not np.isfinite(lcl) or not np.isfinite(ucl):
                inside[:] = False
                continue
            n += len(v)
            cov += int(np.sum((v >= lcl) & (v <= ucl)))
            left += int(np.sum(v < lcl))
            right += int(np.sum(v > ucl))
            w_sum += ucl - lcl
            w_n += 1
            inside &= (v >= lcl) & (v <= ucl)
        joint_n += len(chunk)
        joint_cov += int(inside.sum())

    elapsed = time.perf_counter() - t0
    p = chart.get_gpd_params()
    state = sum(len(s.exc_hi) + len(s.exc_lo) + 10 for s in chart._states.values())
    n_tails = 2 * D
    mw = w_sum / w_n if w_n else np.nan

    return dict(
        D=D, alpha_dim=alpha_dim, max_exceedances=max_exc,
        oracle_width=round(o_width, 4), mean_width=round(mw, 4),
        width_efficiency=round(mw / o_width, 4),
        abs_width_error=round(abs(mw / o_width - 1.0), 4),
        target_coverage_pct=round(100 * (1 - alpha_dim), 4),
        coverage_pct=round(100 * cov / n, 4) if n else np.nan,
        coverage_error=round(100 * cov / n - 100 * (1 - alpha_dim), 4) if n else np.nan,
        left_far_pct=round(100 * left / n, 4) if n else np.nan,
        right_far_pct=round(100 * right / n, 4) if n else np.nan,
        joint_coverage_pct=round(100 * joint_cov / joint_n, 4) if joint_n else np.nan,
        state_values=state,
        state_vs_rbult=round(state / RBULT_STATE[D], 2),
        fallback_rate_pct=round(100.0 * sum(p[f]['fallback_hi'] + p[f]['fallback_lo']
                                            for f in feats) / n_tails, 2),
        xi_mean=round(float(np.mean([p[f]['xi_hi'] for f in feats])), 4),
        time_sec=round(elapsed, 3),
    )


def main() -> None:
    rows = []
    total = len(DISTRIBUTIONS) * len(DIMENSIONS) * len(MAX_EXC_GRID)
    done = 0
    for dname, dist in DISTRIBUTIONS.items():
        for D in DIMENSIONS:
            for M in MAX_EXC_GRID:
                r = run_cell(dist, D, M)
                r['distribution'] = dname
                rows.append(r)
                done += 1
                print(f'[{done:3d}/{total}] {dname:17s} D={D:<3d} M={M:<5d} '
                      f'W={r["width_efficiency"]:6.3f}  state={r["state_values"]:6d}  '
                      f'fb={r["fallback_rate_pct"]:5.1f}%  ({r["time_sec"]:.1f}s)',
                      flush=True)

    df = pd.DataFrame(rows)
    cols = ['distribution'] + [c for c in df.columns if c != 'distribution']
    df = df[cols]
    os.makedirs('results', exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f'\nwrote {OUT_CSV}  ({len(df)} rows)')
    write_markdown(df)


def write_markdown(df: pd.DataFrame) -> None:
    L = ['# max_exceedances sweep for the EVT-GPD chart\n']
    L.append(f'{len(DISTRIBUTIONS)} distributions x {len(DIMENSIONS)} dimensionalities '
             f'x {len(MAX_EXC_GRID)} buffer sizes. alpha_sys = {ALPHA_SYS}, Bonferroni, '
             f'k = {CHUNK_SIZE}, {N_CHUNKS} chunks, first {WARMUP_CHUNKS} excluded from '
             f'scoring. Seed {SEED}. min_fit_n = {MIN_FIT_N}.\n')
    L.append('M = 500 is the module default and reproduces the EVT rows of '
             '`evt_gpd_synthetic_results.csv`.\n')
    L.append('State is `2 * M * D + ~10 * D`. The `state_vs_rbult` column divides it '
             "by RBULT's measured state at the same D.\n")

    L.append('\n## Mean |width efficiency - 1| by buffer size (lower is better)\n')
    p = df.pivot_table(index='distribution', columns='max_exceedances',
                       values='abs_width_error', sort=False)
    L.append('| Distribution | ' + ' | '.join(f'M={c}' for c in p.columns) + ' |')
    L.append('|---|' + '---:|' * len(p.columns))
    for dist, r in p.iterrows():
        L.append(f'| {dist} | ' + ' | '.join(f'{v:.4f}' for v in r) + ' |')
    overall = df.groupby('max_exceedances').abs_width_error.mean()
    L.append('| **all** | ' + ' | '.join(f'**{overall[c]:.4f}**' for c in p.columns) + ' |')

    L.append('\n## State values, and the ratio to RBULT at the same D\n')
    for D in DIMENSIONS:
        s = df[df.D == D].groupby('max_exceedances').agg(
            state=('state_values', 'mean'), ratio=('state_vs_rbult', 'mean'))
        L.append(f'\n**D = {D}** (RBULT holds {RBULT_STATE[D]})\n')
        L.append('| M | ' + ' | '.join(str(m) for m in MAX_EXC_GRID) + ' |')
        L.append('|---|' + '---:|' * len(MAX_EXC_GRID))
        L.append('| state | ' + ' | '.join(f'{s.state[m]:,.0f}' for m in MAX_EXC_GRID) + ' |')
        L.append('| vs RBULT | ' + ' | '.join(f'{s.ratio[m]:.2f}x' for m in MAX_EXC_GRID) + ' |')

    L.append('\n## Fallback rate (%) -- share of the 2D tails not fitted by the GPD\n')
    p = df.pivot_table(index='distribution', columns='max_exceedances',
                       values='fallback_rate_pct', sort=False)
    L.append('| Distribution | ' + ' | '.join(f'M={c}' for c in p.columns) + ' |')
    L.append('|---|' + '---:|' * len(p.columns))
    for dist, r in p.iterrows():
        L.append(f'| {dist} | ' + ' | '.join(f'{v:.1f}' for v in r) + ' |')

    with open(OUT_MD, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print(f'wrote {OUT_MD}')


if __name__ == '__main__':
    main()
