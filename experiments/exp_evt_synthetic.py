"""
Synthetic benchmark: EVT-GPD vs RBULT-SPC vs full-history percentile.

Why synthetic
-------------
Every real dataset in Tier 2 scores interval width against an empirical
reference built from rows labelled in-control, which is contaminated and is
recorded as an open issue. Synthetic data has a CLOSED-FORM oracle: the
(1 - alpha_dim) central interval of the generating distribution is known
exactly, so width can be scored against the right answer rather than against
another estimate. This is the Tier 1 design extended to multiple dimensions
and to the EVT arm.

Design
------
5 distributions x 4 dimensionalities x 3 methods.

    Distribution   Tail            Closed-form quantile
    Normal(0,1)    light           scipy norm.ppf
    t(4)           heavy, xi > 0   scipy t.ppf          <- where EVT should win
    Gamma(2,1)     right-skewed    scipy gamma.ppf
    Uniform(0,1)   bounded, xi < 0 scipy uniform.ppf    <- where GPD is irregular
    Lognormal(0,.5) right-skewed   scipy lognorm.ppf

    D in {1, 5, 10, 34} spans Tier 2, from AI4I's 5 to TEP's 34. Dimensions
    are i.i.d., so every dimension shares one oracle and joint coverage is
    the product of marginals when the limits are correct.

Protocol
--------
One-step-ahead for all three arms: each chunk is scored against the limits
in force BEFORE it arrives, then the arm is updated. EVT needs a warm-up
before it has limits at all, so the first WARMUP_CHUNKS chunks are excluded
from scoring for every arm, not just for EVT.

alpha_sys = 0.05 with Bonferroni, so alpha_dim = 0.05 / D, split as
alpha_dim / 2 per tail by all three arms.

Output
------
results/evt_gpd_synthetic_results.csv  (one row per distribution x D x method)
results/evt_gpd_synthetic_comparison.md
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

from online_bootstrap.spc_rbult import RBULTControlChart  # noqa: E402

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

# ---------------------------------------------------------------------------

SEED = 99
ALPHA_SYS = 0.05
CHUNK_SIZE = 100
N_CHUNKS = 100
WARMUP_CHUNKS = 20          # excluded from scoring for every arm
DIMENSIONS = [1, 5, 10, 34]

OUT_CSV = 'results/evt_gpd_synthetic_results.csv'
OUT_MD = 'results/evt_gpd_synthetic_comparison.md'

# name -> (frozen scipy distribution, short tail description)
DISTRIBUTIONS = {
    'Normal(0,1)':     (stats.norm(0, 1),            'light'),
    't(4)':            (stats.t(4),                  'heavy (xi > 0)'),
    'Gamma(2,1)':      (stats.gamma(2, scale=1),     'right-skewed'),
    'Uniform(0,1)':    (stats.uniform(0, 1),         'bounded (xi < 0)'),
    'Lognormal(0,0.5)': (stats.lognorm(0.5),         'right-skewed'),
}

METHODS = ['EVT-GPD', 'RBULT-SPC', 'Full-History Percentile']


def oracle_bounds(dist, alpha_dim: float):
    """Closed-form (1 - alpha_dim) central interval of the generating law."""
    return float(dist.ppf(alpha_dim / 2.0)), float(dist.ppf(1.0 - alpha_dim / 2.0))


def make_stream(dist, D: int, rng) -> list:
    """N_CHUNKS chunks of CHUNK_SIZE x D i.i.d. draws."""
    feats = [f'f{i}' for i in range(D)]
    return [
        pd.DataFrame(dist.rvs(size=(CHUNK_SIZE, D), random_state=rng), columns=feats)
        for _ in range(N_CHUNKS)
    ]


def _score(chunk: pd.DataFrame, bounds: dict, feats: list, acc: dict) -> None:
    """Accumulate one-step-ahead coverage / tail FAR / joint coverage."""
    inside_all = np.ones(len(chunk), dtype=bool)
    for f in feats:
        lcl, ucl = bounds.get(f, (np.nan, np.nan))
        v = chunk[f].to_numpy()
        if not np.isfinite(lcl) or not np.isfinite(ucl):
            inside_all[:] = False
            continue
        acc['n'] += len(v)
        acc['covered'] += int(np.sum((v >= lcl) & (v <= ucl)))
        acc['left'] += int(np.sum(v < lcl))
        acc['right'] += int(np.sum(v > ucl))
        acc['width_sum'] += (ucl - lcl)
        acc['width_n'] += 1
        acc['ucl_sum'] += ucl
        acc['lcl_sum'] += lcl
        inside_all &= (v >= lcl) & (v <= ucl)
    acc['joint_n'] += len(chunk)
    acc['joint_covered'] += int(inside_all.sum())


def _blank_acc() -> dict:
    return dict(n=0, covered=0, left=0, right=0, width_sum=0.0, width_n=0,
                ucl_sum=0.0, lcl_sum=0.0, joint_n=0, joint_covered=0)


def run_one(method: str, stream: list, feats: list, alpha_dim: float) -> dict:
    """Stream the chunks through one arm, scoring one-step-ahead."""
    D = len(feats)
    acc = _blank_acc()
    quiet = io.StringIO()
    t0 = time.perf_counter()
    extra = {}

    if method == 'EVT-GPD':
        chart = EVTControlChart(
            features=feats, alpha_sys=ALPHA_SYS, warmup_chunks=WARMUP_CHUNKS,
            chunk_size=CHUNK_SIZE, seed=SEED,
        )
        for i, chunk in enumerate(stream):
            # update_chunk scores against pre-ingest limits internally; take
            # the bounds it reports so scoring here uses the same ones.
            with contextlib.redirect_stdout(quiet):
                rec = chart.update_chunk(chunk)
            if i >= WARMUP_CHUNKS:
                _score(chunk, rec['bounds'], feats, acc)
        p = chart.get_gpd_params()
        n_tails = 2 * D
        extra = dict(
            state_values=sum(len(s.exc_hi) + len(s.exc_lo) + 10
                             for s in chart._states.values()),
            fallback_rate=100.0 * sum(p[f]['fallback_hi'] + p[f]['fallback_lo']
                                      for f in feats) / n_tails,
            xi_mean=float(np.mean([p[f]['xi_hi'] for f in feats])),
            zeta_u_mean=float(np.mean([p[f]['zeta_u_hi'] for f in feats])),
            u_quantile=chart.u_quantile,
        )

    elif method == 'RBULT-SPC':
        chart = RBULTControlChart(features=feats, alpha_sys=ALPHA_SYS, seed=SEED)
        for i, chunk in enumerate(stream):
            # Capture limits BEFORE the update: one-step-ahead.
            with contextlib.redirect_stdout(quiet):
                pre = dict(chart.get_control_limits())
            if i >= WARMUP_CHUNKS:
                _score(chunk, pre, feats, acc)
            with contextlib.redirect_stdout(quiet):
                chart.update_chunk(chunk)
        extra = dict(state_values=chart.state_cardinality(),
                     fallback_rate=np.nan, xi_mean=np.nan,
                     zeta_u_mean=np.nan, u_quantile=np.nan)

    else:  # Full-History Percentile
        hist = {f: [] for f in feats}
        n_seen = 0
        for i, chunk in enumerate(stream):
            if i >= WARMUP_CHUNKS:
                pre = {}
                for f in feats:
                    a = np.asarray(hist[f])
                    pre[f] = (float(np.quantile(a, alpha_dim / 2.0)),
                              float(np.quantile(a, 1.0 - alpha_dim / 2.0)))
                _score(chunk, pre, feats, acc)
            for f in feats:
                hist[f].extend(chunk[f].tolist())
            n_seen += len(chunk) * D
        extra = dict(state_values=n_seen, fallback_rate=np.nan, xi_mean=np.nan,
                     zeta_u_mean=np.nan, u_quantile=np.nan)

    extra['time_sec'] = time.perf_counter() - t0
    return acc, extra


def main() -> None:
    rows = []
    total = len(DISTRIBUTIONS) * len(DIMENSIONS) * len(METHODS)
    done = 0

    for dname, (dist, tail) in DISTRIBUTIONS.items():
        for D in DIMENSIONS:
            alpha_dim = ALPHA_SYS / D
            o_lcl, o_ucl = oracle_bounds(dist, alpha_dim)
            o_width = o_ucl - o_lcl
            feats = [f'f{i}' for i in range(D)]

            # Same stream for all three arms at this cell.
            rng = np.random.default_rng(SEED + D)
            stream = make_stream(dist, D, rng)

            for method in METHODS:
                acc, extra = run_one(method, stream, feats, alpha_dim)
                done += 1

                cov = 100.0 * acc['covered'] / acc['n'] if acc['n'] else np.nan
                lf = 100.0 * acc['left'] / acc['n'] if acc['n'] else np.nan
                rf = 100.0 * acc['right'] / acc['n'] if acc['n'] else np.nan
                jc = (100.0 * acc['joint_covered'] / acc['joint_n']
                      if acc['joint_n'] else np.nan)
                mw = acc['width_sum'] / acc['width_n'] if acc['width_n'] else np.nan
                mu = acc['ucl_sum'] / acc['width_n'] if acc['width_n'] else np.nan
                ml = acc['lcl_sum'] / acc['width_n'] if acc['width_n'] else np.nan

                rows.append(dict(
                    distribution=dname, tail=tail, D=D, alpha_dim=alpha_dim,
                    method=method,
                    oracle_lcl=round(o_lcl, 4), oracle_ucl=round(o_ucl, 4),
                    oracle_width=round(o_width, 4),
                    mean_lcl=round(ml, 4), mean_ucl=round(mu, 4),
                    mean_width=round(mw, 4),
                    # 1.0 = exactly the closed-form interval
                    width_efficiency=round(mw / o_width, 4),
                    ucl_ratio=round(mu / o_ucl, 4) if o_ucl else np.nan,
                    target_coverage_pct=round(100.0 * (1.0 - alpha_dim), 4),
                    coverage_pct=round(cov, 4),
                    coverage_error=round(cov - 100.0 * (1.0 - alpha_dim), 4),
                    target_tail_far_pct=round(100.0 * alpha_dim / 2.0, 4),
                    left_far_pct=round(lf, 4), right_far_pct=round(rf, 4),
                    target_joint_coverage_pct=round(
                        100.0 * (1.0 - alpha_dim) ** D, 4),
                    joint_coverage_pct=round(jc, 4),
                    state_values=extra['state_values'],
                    fallback_rate_pct=extra['fallback_rate'],
                    xi_mean=extra['xi_mean'], zeta_u_mean=extra['zeta_u_mean'],
                    u_quantile=extra['u_quantile'],
                    time_sec=round(extra['time_sec'], 3),
                    n_scored_samples=acc['n'],
                ))
                print(f'[{done:3d}/{total}] {dname:17s} D={D:<3d} {method:24s} '
                      f'W={mw / o_width:6.3f}  cov={cov:6.2f}% '
                      f'({extra["time_sec"]:.1f}s)', flush=True)

    df = pd.DataFrame(rows)
    os.makedirs('results', exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f'\nwrote {OUT_CSV}  ({len(df)} rows)')
    write_markdown(df)


def write_markdown(df: pd.DataFrame) -> None:
    L = []
    L.append('# EVT-GPD vs RBULT-SPC on synthetic data with a closed-form oracle\n')
    L.append(f'{len(DISTRIBUTIONS)} distributions x {len(DIMENSIONS)} dimensionalities '
             f'x {len(METHODS)} methods. alpha_sys = {ALPHA_SYS}, Bonferroni, '
             f'k = {CHUNK_SIZE}, {N_CHUNKS} chunks, first {WARMUP_CHUNKS} excluded '
             f'from scoring for every arm. Seed {SEED}.\n')
    L.append('One-step-ahead throughout: each chunk is scored against the limits in '
             'force before it arrived.\n')
    L.append('**Width efficiency** is the mean interval width over the closed-form '
             '(1 - alpha_dim) central interval of the generating distribution. '
             '**1.0 is exactly right**; above is over-wide, below cannot attain '
             'nominal coverage. Unlike Tier 2 this denominator is the true value, '
             'not another estimate.\n')

    for metric, title, fmt in [
        ('width_efficiency', 'Width efficiency (1.0 = exactly the oracle interval)', '{:.3f}'),
        ('coverage_error', 'Coverage error (percentage points from nominal)', '{:+.3f}'),
        ('joint_coverage_pct', 'Joint coverage (%)', '{:.2f}'),
        ('state_values', 'State values retained', '{:,.0f}'),
    ]:
        L.append(f'\n## {title}\n')
        p = df.pivot_table(index=['distribution', 'D'], columns='method',
                           values=metric, sort=False)
        p = p[[m for m in METHODS if m in p.columns]]
        L.append('| Distribution | D | ' + ' | '.join(p.columns) + ' |')
        L.append('|---|---:|' + '---:|' * len(p.columns))
        for (dist, D), r in p.iterrows():
            cells = [fmt.format(v) if pd.notna(v) else '—' for v in r]
            L.append(f'| {dist} | {D} | ' + ' | '.join(cells) + ' |')

    L.append('\n## EVT diagnostics\n')
    e = df[df.method == 'EVT-GPD']
    L.append('| Distribution | D | u_quantile | zeta_u | xi (upper) | fallback % |')
    L.append('|---|---:|---:|---:|---:|---:|')
    for _, r in e.iterrows():
        L.append(f'| {r.distribution} | {r.D} | {r.u_quantile:.3f} | '
                 f'{r.zeta_u_mean:.4f} | {r.xi_mean:+.3f} | {r.fallback_rate_pct:.1f} |')
    L.append('\nfallback % is the share of the 2D tails whose limit came from the '
             'empirical quantile rather than the GPD, either because exceedances '
             'were below min_fit_n or because the fit was irregular (xi <= -0.5).\n')

    with open(OUT_MD, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print(f'wrote {OUT_MD}')


if __name__ == '__main__':
    main()
