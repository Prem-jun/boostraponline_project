"""
Per-chunk, bin-based EVT variant -- the concept -- against the pooled POT in use.

The concept under test
----------------------
    "Each chunk is split into bins. The data falling in the leftmost and
     rightmost bins is fitted with EVT to estimate min/max."

The shipped chart (online_bootstrap/spc_evt_gpd.py) differs on three axes, so
this script varies them one at a time instead of testing the bundle:

    axis            concept              shipped
    ------------------------------------------------------------------
    threshold       edge of extreme bin  quantile of the data
    fit scope       one chunk            pooled across all chunks
    target          min / max            return level at p = alpha_dim/2

Variants
--------
    V1-bin-chunk    bin edge   + per-chunk fit   <- the concept
    V2-quant-chunk  quantile u + per-chunk fit   <- isolates the bin effect
    V3-quant-pooled quantile u + pooled fit      <- what ships today

V1 vs V2 isolates binning. V2 vs V3 isolates per-chunk vs pooled.

Aggregating per-chunk estimates
-------------------------------
A chart carries ONE bound at a time, but V1 and V2 produce a fresh estimate
every chunk, so they need an aggregator. Three are measured, since the choice
matters more than it looks:

    last    use the newest chunk's estimate
    max     running max, never contracts (RBULT's monotone expansion)
    median  median of the last MEDIAN_WINDOW chunk estimates

Both targets are reported
-------------------------
    quantile  the (1 - alpha_dim/2) return level, against a closed-form oracle.
              This is what the shipped chart computes, so all three variants
              are comparable on it.
    endpoint  u + sigma/|xi| when xi < 0, the GPD's finite upper endpoint --
              the actual "max" the concept asks for. It is NaN when xi >= 0,
              because an unbounded tail has no maximum. Reported as a
              diagnostic: on Normal data xi hat is usually negative from
              finite-sample bias, so a finite "max" comes back for a
              distribution that has none.

Output
------
results/evt_perchunk_variant_results.csv
results/evt_perchunk_variant_comparison.md
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import genpareto

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEED = 99
ALPHA_SYS = 0.05
CHUNK_SIZE = 100
N_CHUNKS = 100
WARMUP_CHUNKS = 20
MIN_FIT_N = 5            # deliberately permissive: the concept cannot reach 30
N_BINS = 10
MEDIAN_WINDOW = 20
POOLED_U_QUANTILE = 0.95

DIMENSIONS = [1, 5, 34]
AGGREGATORS = ['last', 'max', 'median']
VARIANTS = ['V1-bin-chunk', 'V2-quant-chunk', 'V3-quant-pooled']

OUT_CSV = 'results/evt_perchunk_variant_results.csv'
OUT_MD = 'results/evt_perchunk_variant_comparison.md'

DISTRIBUTIONS = {
    'Normal(0,1)':      stats.norm(0, 1),
    't(4)':             stats.t(4),
    'Gamma(2,1)':       stats.gamma(2, scale=1),
    'Uniform(0,1)':     stats.uniform(0, 1),
    'Lognormal(0,0.5)': stats.lognorm(0.5),
}


def fit_gpd_tail(exc: np.ndarray, u: float, zeta_u: float, p_tail: float):
    """Return (return_level, endpoint, xi) for one tail, in mirrored space.

    return_level is NaN when the fit is unusable; endpoint is NaN whenever
    xi >= 0, since the tail is then unbounded and has no maximum.
    """
    if len(exc) < MIN_FIT_N or not (0.0 < p_tail < zeta_u):
        return np.nan, np.nan, np.nan
    try:
        xi, _, sigma = genpareto.fit(exc, floc=0)
    except Exception:
        return np.nan, np.nan, np.nan
    if not np.isfinite(xi) or not np.isfinite(sigma) or sigma <= 0:
        return np.nan, np.nan, np.nan

    ratio = p_tail / zeta_u
    if abs(xi) < 1e-10:
        level = u + sigma * (-np.log(ratio))
    else:
        level = u + (sigma / xi) * (ratio ** (-xi) - 1.0)
    endpoint = u + sigma / abs(xi) if xi < 0 else np.nan
    if not np.isfinite(level) or level < u:
        level = np.nan
    return level, endpoint, xi


def tail_from_chunk(v: np.ndarray, variant: str, p_tail: float):
    """One chunk -> (upper, lower) results, each (level, endpoint, xi)."""
    k = len(v)
    if variant == 'V1-bin-chunk':
        # Threshold is the inner edge of the extreme bin. Bin width depends on
        # the chunk's own min and max, so the exceedance count is not
        # controllable -- that is the property under test.
        edges = np.histogram_bin_edges(v, bins=N_BINS)
        u_hi, u_lo = edges[-2], edges[1]
    else:
        u_hi = float(np.quantile(v, POOLED_U_QUANTILE))
        u_lo = float(np.quantile(v, 1.0 - POOLED_U_QUANTILE))

    exc_hi = v[v > u_hi] - u_hi
    exc_lo = (-v[v < u_lo]) - (-u_lo)
    hi = fit_gpd_tail(exc_hi, u_hi, len(exc_hi) / k, p_tail)
    lo = fit_gpd_tail(exc_lo, -u_lo, len(exc_lo) / k, p_tail)
    return hi, lo


def aggregate(hist: list, how: str) -> float:
    """Collapse the per-chunk estimates seen so far into one bound."""
    vals = [h for h in hist if np.isfinite(h)]
    if not vals:
        return np.nan
    if how == 'last':
        return vals[-1]
    if how == 'max':
        return max(vals)
    return float(np.median(vals[-MEDIAN_WINDOW:]))


def run_cell(dist, D: int, variant: str) -> list:
    feats = [f'f{i}' for i in range(D)]
    alpha_dim = ALPHA_SYS / D
    p_tail = alpha_dim / 2.0
    o_lcl = float(dist.ppf(p_tail))
    o_ucl = float(dist.ppf(1.0 - p_tail))
    o_width = o_ucl - o_lcl

    rng = np.random.default_rng(SEED + D)
    stream = [dist.rvs(size=(CHUNK_SIZE, D), random_state=rng) for _ in range(N_CHUNKS)]

    # Per-feature history of per-chunk estimates (V1/V2), or pooled buffers (V3).
    hist_hi = {f: [] for f in feats}
    hist_lo = {f: [] for f in feats}
    endpoints_hi, xis_hi = [], []
    pooled = {f: [] for f in feats}

    acc = {a: dict(n=0, cov=0, w=0.0, wn=0, undef=0) for a in AGGREGATORS}
    n_fit_attempts = n_fit_fail = 0

    for i, block in enumerate(stream):
        # --- score chunk i against bounds built from chunks < i ---
        if i >= WARMUP_CHUNKS:
            for a in AGGREGATORS:
                for j, f in enumerate(feats):
                    if variant == 'V3-quant-pooled':
                        P = np.asarray(pooled[f])
                        u_hi = float(np.quantile(P, POOLED_U_QUANTILE))
                        u_lo = float(np.quantile(P, 1.0 - POOLED_U_QUANTILE))
                        e_hi = P[P > u_hi] - u_hi
                        e_lo = (-P[P < u_lo]) - (-u_lo)
                        hi = fit_gpd_tail(e_hi, u_hi, len(e_hi) / len(P), p_tail)[0]
                        lo = fit_gpd_tail(e_lo, -u_lo, len(e_lo) / len(P), p_tail)[0]
                        ucl, lcl = hi, (-lo if np.isfinite(lo) else np.nan)
                    else:
                        ucl = aggregate(hist_hi[f], a)
                        lo = aggregate(hist_lo[f], a)
                        lcl = -lo if np.isfinite(lo) else np.nan
                    v = block[:, j]
                    if not (np.isfinite(ucl) and np.isfinite(lcl)):
                        acc[a]['undef'] += len(v)
                        continue
                    acc[a]['n'] += len(v)
                    acc[a]['cov'] += int(np.sum((v >= lcl) & (v <= ucl)))
                    acc[a]['w'] += ucl - lcl
                    acc[a]['wn'] += 1

        # --- update state with chunk i ---
        for j, f in enumerate(feats):
            v = block[:, j]
            if variant == 'V3-quant-pooled':
                pooled[f].extend(v.tolist())
                continue
            hi, lo = tail_from_chunk(v, variant, p_tail)
            n_fit_attempts += 2
            n_fit_fail += int(not np.isfinite(hi[0])) + int(not np.isfinite(lo[0]))
            hist_hi[f].append(hi[0])
            hist_lo[f].append(lo[0])
            if j == 0:
                endpoints_hi.append(hi[1])
                xis_hi.append(hi[2])

    rows = []
    ep = np.asarray(endpoints_hi, dtype=float)
    xs = np.asarray(xis_hi, dtype=float)
    for a in AGGREGATORS:
        A = acc[a]
        mw = A['w'] / A['wn'] if A['wn'] else np.nan
        rows.append(dict(
            D=D, alpha_dim=alpha_dim, variant=variant, aggregator=a,
            oracle_width=round(o_width, 4),
            mean_width=round(mw, 4) if np.isfinite(mw) else np.nan,
            width_efficiency=round(mw / o_width, 4) if np.isfinite(mw) else np.nan,
            abs_width_error=round(abs(mw / o_width - 1), 4) if np.isfinite(mw) else np.nan,
            target_coverage_pct=round(100 * (1 - alpha_dim), 4),
            coverage_pct=round(100 * A['cov'] / A['n'], 4) if A['n'] else np.nan,
            undefined_pct=round(100 * A['undef'] / max(1, A['undef'] + A['n']), 2),
            fit_fail_pct=round(100 * n_fit_fail / n_fit_attempts, 2) if n_fit_attempts else 0.0,
            xi_mean=round(float(np.nanmean(xs)), 4) if xs.size and np.isfinite(xs).any() else np.nan,
            xi_sd=round(float(np.nanstd(xs)), 4) if xs.size and np.isfinite(xs).any() else np.nan,
            xi_neg_pct=round(100 * float(np.nanmean(xs < 0)), 1) if xs.size and np.isfinite(xs).any() else np.nan,
            endpoint_finite_pct=round(100 * float(np.mean(np.isfinite(ep))), 1) if ep.size else np.nan,
            endpoint_median=round(float(np.nanmedian(ep)), 4) if ep.size and np.isfinite(ep).any() else np.nan,
            true_max=float(dist.ppf(1.0)),
        ))
    return rows


def main() -> None:
    rows, done = [], 0
    total = len(DISTRIBUTIONS) * len(DIMENSIONS) * len(VARIANTS)
    for dname, dist in DISTRIBUTIONS.items():
        for D in DIMENSIONS:
            for variant in VARIANTS:
                out = run_cell(dist, D, variant)
                for r in out:
                    r['distribution'] = dname
                rows.extend(out)
                done += 1
                best = [r for r in out if r['aggregator'] == 'median'][0]
                print(f'[{done:2d}/{total}] {dname:17s} D={D:<3d} {variant:16s} '
                      f'W(median)={best["width_efficiency"]}  '
                      f'fit_fail={best["fit_fail_pct"]}%', flush=True)

    df = pd.DataFrame(rows)
    cols = ['distribution'] + [c for c in df.columns if c != 'distribution']
    df[cols].to_csv(OUT_CSV, index=False)
    print(f'\nwrote {OUT_CSV}  ({len(df)} rows)')
    write_md(df)


def write_md(df: pd.DataFrame) -> None:
    L = ['# Per-chunk bin-based EVT against the pooled POT in use\n']
    L.append(f'{len(DISTRIBUTIONS)} distributions x {len(DIMENSIONS)} dimensionalities '
             f'x {len(VARIANTS)} variants x {len(AGGREGATORS)} aggregators. '
             f'k = {CHUNK_SIZE}, {N_CHUNKS} chunks, first {WARMUP_CHUNKS} excluded, '
             f'{N_BINS} bins, min_fit_n = {MIN_FIT_N} (lowered from the module default '
             f'of 30, which the concept can never reach). Seed {SEED}.\n')
    L.append('One-step-ahead: chunk i is scored against bounds built from chunks < i.\n')
    L.append('**Width efficiency** is the mean width over the closed-form '
             '(1 - alpha_dim) interval. 1.0 is exactly right.\n')

    L.append('\n## Width efficiency by variant and aggregator\n')
    p = df.pivot_table(index=['distribution', 'D'], columns=['variant', 'aggregator'],
                       values='width_efficiency', sort=False)
    L.append('| Distribution | D | ' + ' | '.join(f'{v}<br>{a}' for v, a in p.columns) + ' |')
    L.append('|---|---:|' + '---:|' * len(p.columns))
    for (dist, D), r in p.iterrows():
        L.append(f'| {dist} | {D} | ' +
                 ' | '.join('—' if pd.isna(x) else f'{x:.3f}' for x in r) + ' |')

    L.append('\n## Fit failure rate (%) -- tails where the GPD could not be fitted\n')
    q = df[df.aggregator == 'median'].pivot_table(
        index=['distribution', 'D'], columns='variant', values='fit_fail_pct', sort=False)
    L.append('| Distribution | D | ' + ' | '.join(q.columns) + ' |')
    L.append('|---|---:|' + '---:|' * len(q.columns))
    for (dist, D), r in q.iterrows():
        L.append(f'| {dist} | {D} | ' + ' | '.join(f'{x:.1f}' for x in r) + ' |')

    L.append('\n## The endpoint question: can EVT return a max?\n')
    L.append('`xi_neg_pct` is the share of per-chunk fits with xi < 0, which is when '
             'the GPD has a finite upper endpoint at all. `endpoint_median` is that '
             'endpoint. Compare it with the true maximum: where the true maximum is '
             'infinite, any finite endpoint is an artefact of finite-sample bias.\n')
    e = df[(df.aggregator == 'median') & (df.variant != 'V3-quant-pooled')]
    L.append('| Distribution | D | variant | xi mean | xi sd | xi<0 % | endpoint median | true max |')
    L.append('|---|---:|---|---:|---:|---:|---:|---:|')
    for _, r in e.iterrows():
        tm = '∞' if not np.isfinite(r.true_max) else f'{r.true_max:.3f}'
        em = '—' if pd.isna(r.endpoint_median) else f'{r.endpoint_median:.3f}'
        xm = '—' if pd.isna(r.xi_mean) else f'{r.xi_mean:+.3f}'
        xs = '—' if pd.isna(r.xi_sd) else f'{r.xi_sd:.3f}'
        xn = '—' if pd.isna(r.xi_neg_pct) else f'{r.xi_neg_pct:.0f}'
        L.append(f'| {r.distribution} | {r.D} | {r.variant} | {xm} | {xs} | {xn} | {em} | {tm} |')

    with open(OUT_MD, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print(f'wrote {OUT_MD}')


if __name__ == '__main__':
    main()
