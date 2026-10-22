"""
Six-arm streaming SPC benchmark, shared by every Tier 2 dataset
==============================================================

Dataset-agnostic: a caller loads and labels, this runs the comparison and writes both
protocol tables. AI4I has its entry point at the bottom; the other datasets have their own
thin modules.

Arms:
  1. Shewhart X-bar, limits mu +/- 3 sigma fitted on Phase I
  2. EWMA, lambda = 0.2, L = 3, scored on its own smoothed statistic
  3. Full-History Percentile -- accumulates the whole stream, np.percentile once per chunk
  4. Bootstrap, B = 200 genuine resamples, over a sliding window by default
  5. Proposed RBULT-SPC
  (optional) RBULT with the Z-filter disabled, behind run_ablation

Baselines 3 and 4 differ in one step: 3 takes a percentile of the retained data, 4
resamples with replacement first and averages the per-resample percentile. Earlier
revisions had only 3 and called it "Full-History Bootstrap", which it never was -- there
was no resampling anywhere in the file.

The bootstrap keeps the full history by default. MetroPT-3 is the exception: at 1.5M rows
a full-history resample needs 2.4 GB of transient matrix per dimension and upwards of
fifteen hours, so it uses W = 2000 as TEP does. A window is not free -- resolving a
quantile at alpha_dim needs about W * alpha_dim / 2 points per tail, and W = 2000 leaves
7 to 10, which measurably narrows the limits.

The Z-filter ablation is off by default. It established on AI4I that the filter sets the
interval width in full -- with it off, coverage is exactly 100% and the chart can never
alarm -- and repeating that per dataset costs a run without adding to the finding.

Metrics: coverage, joint coverage, width ratio against an in-control reference, detection,
chunk FAR, ARL0, ARL1, state cardinality and its byte equivalent. Each is reported under
both scoring protocols, in separate tables. Definitions are in
results/AI4I_BENCHMARK_FINDINGS.md sec.0.
"""

import os
import sys
import time
import copy
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from online_bootstrap.spc_rbult import RBULTControlChart
from online_bootstrap.state_size import state_cardinality, state_bytes_kb

# Seed for the tail bootstrap's resampling. Without it the same code on the same data
# moves between runs -- AI4I's ARL1 has been recorded at 11.40, 14.25 and 19.00.
# See results/AI4I_BENCHMARK_FINDINGS.md sec.6.
RBULT_SEED = 99

# Default chunk alarm threshold as a fraction of chunk size: C = ceil(q * k)
CHUNK_ALARM_RATE = 0.05

# Conventional bootstrap baseline: number of resamples, and its own seed. The RNG is a
# local Generator so seeding it does not change the global numpy state the RBULT run uses.
BOOT_B = 200
BOOT_SEED = 99




def _reference_widths(df, features: list, label_col: str, alpha_dim: float) -> dict:
    """Per-feature width of the interval that covers 1 - alpha_dim of IN-CONTROL data.

    The denominator for the width ratio. Restricted to rows the label marks as in control,
    which is the correction PROJECT_STATUS.md sec.4.1 asks for: oracle_widths() in
    exp_alpha_filter_ablation.py is handed the whole dataframe, so the reference is
    inflated by the very anomalies the chart is supposed to flag and every efficiency
    figure computed against it flatters the method.

    The filter is per ROW, not per chunk. AI4I has 9,661 in-control rows against only 6
    in-control chunks, so a row-level reference rests on roughly 48 observations per tail
    at alpha_dim = 0.01, where a chunk-level one would rest on three.

    Naming: this is an empirical quantile of the observed sample, not an oracle. Only
    Tier 1, whose generating distribution is known in closed form, has a real one.
    """
    ic = df[label_col].values == 0
    q_lo, q_hi = 100.0 * alpha_dim / 2.0, 100.0 * (1.0 - alpha_dim / 2.0)
    out = {}
    for feat in features:
        lo, hi = np.percentile(df[feat].values[ic], [q_lo, q_hi])
        out[feat] = float(hi - lo)
    return out


def _bound_metrics(series: dict, features: list, bounds: dict,
                   ref_widths: dict = None) -> dict:
    """Marginal coverage, joint coverage and mean interval width against one set of bounds.

    Applied identically to every method so the three are like-for-like. The pass is
    in-sample against the FINAL limits, which is how the proposed method and Shewhart
    already computed marginal coverage; the two history-keeping baselines previously
    accumulated theirs chunk by chunk against the limits of the moment, so their coverage
    figure moves slightly with this change. The protocols now match, which they did not
    before -- see results/AI4I_BENCHMARK_FINDINGS.md sec.3.

    `series` carries the quantity each chart actually monitors: raw values for Shewhart,
    the percentile baselines and RBULT, and the smoothed statistic for EWMA, which is what
    its limits are drawn for. That asymmetry is a property of EWMA, not of this function,
    and is why its coverage is not comparable with the others.

    Joint coverage is the fraction of observations inside the limits on ALL D dimensions
    at once. It is the quantity Bonferroni claims to control, and it decays as
    (marginal)^D when the limits do not tighten with D, which marginal coverage hides.
    """
    inb = np.stack([(series[f] >= bounds[f][0]) & (series[f] <= bounds[f][1])
                    for f in features])
    widths = {f: bounds[f][1] - bounds[f][0] for f in features}
    out = {
        'overall_coverage_pct': float(inb.mean() * 100.0),
        'sample_far_pct': float(100.0 - inb.mean() * 100.0),
        'joint_coverage_pct': float(inb.all(axis=0).mean() * 100.0),
        'joint_far_pct': float(100.0 - inb.all(axis=0).mean() * 100.0),
        'interval_width_per_feature': {f: float(widths[f]) for f in features},
    }
    if ref_widths is not None:
        # Normalise per feature BEFORE averaging. A raw mean of the widths is not a
        # meaningful quantity: the monitored channels are in kelvin, rpm, newton-metres and
        # minutes, so rotational speed alone carries 73-80% of it, and the ordering it
        # produces reverses once the units are removed -- Shewhart looks widest on the raw
        # mean (337.3) and is in fact the narrowest relative to the data (0.68).
        ratios = [widths[f] / ref_widths[f] for f in features if ref_widths[f] > 0]
        out['width_ratio'] = float(np.mean(ratios)) if ratios else float('nan')
    return out


def _state_stats(traj: list) -> dict:
    """Summarise a per-chunk state-size trajectory.

    `state_values` is the PEAK, not the final snapshot. Peak is what a memory
    claim has to quote: provisioning for the average and then hitting the peak
    is an out-of-memory error. It also makes every arm comparable -- the
    unbounded baselines were already reporting a running max while the charts
    reported whatever they happened to hold at the last chunk.

    The mean and sd come with it because the peak alone cannot tell a bounded
    method from an unbounded one. On AI4I, RBULT reads 377 +/- ... against a
    peak of 438 -- 16% apart -- while the percentile baseline reads 25,250
    against 50,000, a factor of two, which is the signature of a quantity
    growing linearly with the stream. The mean must never be quoted on its
    own: for an unbounded method it is roughly half the peak and it keeps
    changing with stream length, so it describes where measurement stopped
    rather than the method.
    """
    if not traj:
        return {'state_values': 0, 'state_values_mean': float('nan'),
                'state_values_sd': float('nan'), 'state_kb_c': 0.0}
    a = np.asarray(traj, dtype=float)
    peak = int(a.max())
    return {
        'state_values': peak,
        'state_values_mean': float(a.mean()),
        'state_values_sd': float(a.std()),
        'state_kb_c': peak * 8 / 1024.0,
    }


def _preq_rates(history: list, labels: list) -> dict:
    """Detection and chunk false-alarm rate under the one-step-ahead protocol.

    Each chunk is judged by the limits in force before it arrived, which is what a
    deployed chart does. The in-sample figures let a chunk widen the limits and then be
    measured against the widened ones, so an anomaly can erase its own evidence -- RBULT's
    limits only ever widen, which makes that failure mode structural rather than
    incidental. Chunks with no limits yet (the first) are excluded from both denominators.
    """
    det_n = det_hit = fa_n = fa_hit = 0
    for h, lab in zip(history, labels):
        a = h.get('preq_any_ooc')
        if a is None:
            continue
        if lab == 1:
            det_n += 1
            det_hit += int(a)
        else:
            fa_n += 1
            fa_hit += int(a)
    return {
        'preq_detection_pct': (det_hit / det_n * 100.0) if det_n else float('nan'),
        'preq_chunk_far_pct': (fa_hit / fa_n * 100.0) if fa_n else float('nan'),
        'preq_n_fault_chunks': det_n,
        'preq_n_incontrol_chunks': fa_n,
    }


def _width_ratio(mean_widths: dict, ref_widths: dict, features: list) -> float:
    """Mean over features of (width / in-control reference width).

    Same normalisation as the in-sample figure; only the numerator differs, being the
    width held at each decision rather than the final one.
    """
    r = [mean_widths[f] / ref_widths[f] for f in features
         if ref_widths.get(f, 0) > 0 and mean_widths.get(f) == mean_widths.get(f)]
    return float(np.mean(r)) if r else float('nan')


def _fixed_limit_preq(series: dict, features: list, bounds: dict, skip_n: int) -> dict:
    """Prequential coverage for a chart whose limits never move after Phase I.

    Its limits do not depend on the chunk being judged, so the two protocols coincide --
    except on the chunk that fitted them, which is dropped here so the denominator matches
    the adaptive methods', which also exclude their first chunk.
    """
    inb = np.stack([(series[f][skip_n:] >= bounds[f][0]) & (series[f][skip_n:] <= bounds[f][1])
                    for f in features])
    return {
        'preq_coverage_pct': float(inb.mean() * 100.0),
        'preq_joint_coverage_pct': float(inb.all(axis=0).mean() * 100.0),
        # Limits never move, so the width held at each decision is the only width there is.
        '_preq_widths': {f: bounds[f][1] - bounds[f][0] for f in features},
    }


def _preq_arls(history: list, labels: list) -> dict:
    """ARL0 and ARL1 under the one-step-ahead protocol.

    Reuses _compute_arl0 / _compute_arl1 on a view of the history where each chunk's
    alarm is the decision taken BEFORE it updated the limits. Chunks with no limits yet
    carry preq_any_ooc = None and are dropped, together with their labels, so run lengths
    are measured only over chunks the chart could actually have judged.
    """
    view, lab = [], []
    for h, l in zip(history, labels):
        a = h.get('preq_any_ooc')
        if a is None:
            continue
        view.append({'any_ooc': bool(a)})
        lab.append(l)
    if not view:
        return {'preq_arl_0': float('nan'), 'preq_arl_1': float('nan')}
    n_ic = sum(1 for l in lab if l == 0)
    return {
        'preq_arl_0': _compute_arl0(view, lab, n_ic),
        'preq_arl_1': _compute_arl1(view, lab),
    }


def _detection_rate(history: list, labels: list) -> float:
    """Percentage of fault chunks that raised an alarm.

    ARL1 cannot stand alone: it averages the delay over the chunks a method caught, so a
    chart that fires on two faults quickly and misses the rest scores better than one that
    catches everything a little later. results/spc_total_vs_perfeature_report.md records
    the case that made this concrete -- a baseline with 0.00% chunk FAR, ARL0 of 38 and
    ARL1 of 1.00 on TEP that had in fact never alarmed at all.
    """
    n_fault = sum(1 for l in labels if l == 1)
    if n_fault == 0:
        return float('nan')
    hit = sum(1 for h, l in zip(history, labels) if l == 1 and h['any_ooc'])
    return float(hit / n_fault * 100.0)

def run_spc_benchmark(df: pd.DataFrame,
                      features: list,
                      label_col: str,
                      dataset_label: str,
                      csv_output: str,
                      md_output: str,
                      chunk_size: int = 100,
                      outlier_filter: bool = True,
                      ooc_threshold_count: Optional[int] = None,
                      boot_window: Optional[int] = None,
                      percentile_window: Optional[int] = None,
                      run_bootstrap: bool = True,
                      run_ablation: bool = False) -> dict:
    """Run the six-arm streaming SPC benchmark on one dataset.

    Dataset-agnostic: the caller loads and labels, this runs the comparison. Written for
    AI4I and generalised so the remaining Tier 2 datasets reuse one implementation rather
    than a sixth copy of it -- the metric and protocol work of 18 Sep 2026 had to be
    applied once, not per script.

    Args:
        df: Loaded frame, already labelled and with any preprocessing applied.
        features: Monitored columns.
        label_col: Column holding the ground-truth per-row label (0 = in control).
        dataset_label: Name for the report heading.
        csv_output / md_output: Where to write results.
        chunk_size: Streaming chunk size k.
        outlier_filter: Whether Z-score spike filtering is enabled for the proposed arm.
        ooc_threshold_count: Chunk alarm threshold C; defaults to the rate rule.
        boot_window: Sliding-window size W for the bootstrap baseline. None (default)
            keeps the full history, which is what every dataset uses except MetroPT-3.
            There a full-history bootstrap does not run at all -- 1.5M rows resampled per
            chunk needs 2.4 GB of transient matrix per dimension and upwards of fifteen
            hours -- so it takes W = 2000, matching TEP.

            Note what a window costs the baseline. Resolving a quantile at alpha_dim needs
            roughly W * alpha_dim / 2 observations in each tail, so W = 2000 leaves 7 to 10
            of them, and the limits come out too narrow: on AI4I the windowed arm reads a
            width ratio of 0.823 and false-alarms on 50% of in-control chunks, against
            1.053 and 0.00% for the full history. That is a property of bounded-memory
            resampling rather than a tuning mistake, and it is the constraint RBULT avoids
            by accumulating the z-quantile across chunks in a P-square estimator's five
            markers. Read the MetroPT-3 bootstrap column with that in mind.
        percentile_window: Sliding window for the percentile baseline, or None for the
            full history. TEP passes 2000, which is what its original script used -- a
            deque(maxlen=2000) the file called a "Sliding-Window Bootstrap" though it never
            resampled -- so the new numbers stay comparable with what was published for
            those modes.
        run_bootstrap: Include the genuine-resampling bootstrap arm. Off for TEP: at
            D = 34, alpha_dim is 0.00147, so a window leaves W * alpha_dim / 2 points per
            tail -- 1.47 at W = 2000, where the "quantile" is just the window's extreme.
            Reaching fifty would need W near 68,000, which is not a bounded-memory
            baseline any more. That a window cannot be both small and usable once D is
            large is a result worth reporting, not a gap to fill with a broken arm.
        run_ablation: Include the RBULT arm with the Z-filter disabled. Off by default:
            it established on AI4I that the filter sets the interval width entirely
            (coverage becomes exactly 100% and the chart cannot alarm), and repeating it
            per dataset costs a run without adding to that.

    Returns:
        Dict of metrics for the proposed method.
    """
    num_chunks = int(np.ceil(len(df) / chunk_size))

    # Chunk alarm threshold: scale-free rate rule C = ceil(CHUNK_ALARM_RATE * k).
    # An absolute count is not scale-free -- the number of violations an in-control
    # chunk carries grows with k. Applied to every method for a fair comparison.
    if ooc_threshold_count is None:
        ooc_threshold_count = max(1, int(np.ceil(CHUNK_ALARM_RATE * chunk_size)))

    print(f"Total samples: {len(df)}")
    print(f"Monitored features ({len(features)}): {features}")
    print(f"Chunk size: {chunk_size}")
    print(f"Chunk Alarm Threshold: >= {ooc_threshold_count} sample violations per chunk")

    # The monitored values, reused by every method's bound pass.
    raw_series = {feat: df[feat].values for feat in features}

    # Width denominator: the interval covering 1 - alpha_dim of in-control rows, at the
    # study's nominal per-dimension level. One yardstick for every method.
    alpha_dim_ref = 0.05 / len(features)
    ref_widths = _reference_widths(df, features, label_col, alpha_dim_ref)

    chunk_labels = []
    for i in range(num_chunks):
        chunk_df = df.iloc[i * chunk_size : (i + 1) * chunk_size]
        true_ooc = 1 if (label_col in chunk_df.columns and chunk_df[label_col].sum() > 0) else 0
        chunk_labels.append(true_ooc)

    # ================================================================== #
    # 1. Proposed Method: RBULT-SPC Framework                            #
    # ================================================================== #
    print("\n--- [1/5] Running Proposed RBULT-SPC Framework ---")
    rbult_chart = RBULTControlChart(
        features=features,
        minmax_flag=False,
        outlier_filter=outlier_filter,
        alpha_sys=0.05,
        fwer_correction='bonferroni',
        seed=RBULT_SEED
    )

    rbult_traj = []
    rbult_instr = 0.0
    start_time = time.perf_counter()
    for i in range(num_chunks):
        chunk_df = df.iloc[i * chunk_size : (i + 1) * chunk_size]
        rbult_chart.update_chunk(chunk_df, ooc_threshold_count=ooc_threshold_count)
        # Instrumentation: state_cardinality walks the engine, which is our
        # measurement cost rather than the method's work, so its time is
        # accumulated and subtracted from the total below.
        _t = time.perf_counter()
        rbult_traj.append(rbult_chart.state_cardinality())
        rbult_instr += time.perf_counter() - _t

    rbult_total_time = time.perf_counter() - start_time - rbult_instr
    rbult_metrics = rbult_chart.compute_spc_metrics(true_labels=chunk_labels, sample_df=df)
    rbult_metrics['total_time_sec'] = rbult_total_time
    _rb = rbult_chart.get_control_limits()
    rbult_metrics.update(_bound_metrics(raw_series, features,
                                        {f: tuple(_rb[f]) for f in features}, ref_widths))
    rbult_metrics['detection_pct'] = _detection_rate(rbult_chart.history, chunk_labels)
    rbult_metrics.update(_preq_rates(rbult_chart.history, chunk_labels))
    rbult_metrics.update(_preq_arls(rbult_chart.history, chunk_labels))
    rbult_metrics['preq_coverage_pct'] = rbult_metrics.get('prequential_coverage_pct')
    rbult_metrics['preq_joint_coverage_pct'] = rbult_metrics.get('prequential_joint_coverage_pct')
    rbult_metrics['preq_width_ratio'] = _width_ratio(
        rbult_metrics.get('prequential_width_per_feature', {}), ref_widths, features)
    rbult_metrics.update(_state_stats(rbult_traj))
    rbult_metrics['method'] = 'Proposed RBULT-SPC'

    if run_ablation:
        # ================================================================== #
        # 1b. Ablation: RBULT with the Z-score spike filter disabled          #
        # ================================================================== #
        #
        # The one ablation that isolates where the interval width comes from. With the filter
        # off the boundary expands to cover every retained point and the tail bootstrap only
        # ever pushes it further out, so no observation can fall outside and the chart cannot
        # alarm. Everything else is held fixed, including the seed.
        print("\n--- [1b] Ablation: RBULT-SPC, Z-filter disabled ---")
        nofilt_chart = RBULTControlChart(
            features=features,
            minmax_flag=False,
            outlier_filter=False,
            alpha_sys=0.05,
            fwer_correction='bonferroni',
            seed=RBULT_SEED
        )
        nofilt_traj = []
        nofilt_instr = 0.0
        start_time = time.perf_counter()
        for i in range(num_chunks):
            nofilt_chart.update_chunk(df.iloc[i * chunk_size : (i + 1) * chunk_size],
                                      ooc_threshold_count=ooc_threshold_count)
            _t = time.perf_counter()
            nofilt_traj.append(nofilt_chart.state_cardinality())
            nofilt_instr += time.perf_counter() - _t
        nofilt_total_time = time.perf_counter() - start_time - nofilt_instr
        nofilt_metrics = nofilt_chart.compute_spc_metrics(true_labels=chunk_labels, sample_df=df)
        _nf = nofilt_chart.get_control_limits()
        nofilt_metrics.update(_bound_metrics(raw_series, features,
                                             {f: tuple(_nf[f]) for f in features}, ref_widths))
        nofilt_metrics['detection_pct'] = _detection_rate(nofilt_chart.history, chunk_labels)
        nofilt_metrics.update(_preq_rates(nofilt_chart.history, chunk_labels))
        nofilt_metrics.update(_preq_arls(nofilt_chart.history, chunk_labels))
        nofilt_metrics['preq_coverage_pct'] = nofilt_metrics.get('prequential_coverage_pct')
        nofilt_metrics['preq_joint_coverage_pct'] = nofilt_metrics.get('prequential_joint_coverage_pct')
        nofilt_metrics['preq_width_ratio'] = _width_ratio(
            nofilt_metrics.get('prequential_width_per_feature', {}), ref_widths, features)
        nofilt_metrics.update(_state_stats(nofilt_traj))
        nofilt_metrics['total_time_sec'] = nofilt_total_time
        nofilt_metrics['method'] = 'Ablation RBULT (no Z-filter)'

    # ================================================================== #
    # 2. Baseline Method: Classical Shewhart X-Bar Chart                 #
    # ================================================================== #
    print("\n--- [2/5] Running Baseline 1: Classical Shewhart Chart ---")
    start_time = time.perf_counter()
    shewhart_bounds = {}
    phase1_df = df.iloc[0:chunk_size]
    for feat in features:
        mu = phase1_df[feat].mean()
        sd = phase1_df[feat].std()
        shewhart_bounds[feat] = (mu - 3 * sd, mu + 3 * sd)

    shewhart_history = []
    for i in range(num_chunks):
        chunk_df = df.iloc[i * chunk_size : (i + 1) * chunk_size]
        t_start = time.perf_counter()
        
        any_ooc = False
        for feat in features:
            vals = chunk_df[feat].values
            lcl, ucl = shewhart_bounds[feat]
            if np.sum((vals < lcl) | (vals > ucl)) >= ooc_threshold_count:
                any_ooc = True
                break

        t_latency = (time.perf_counter() - t_start) * 1000.0
        shewhart_history.append({'any_ooc': any_ooc, 'latency_ms': t_latency})

    shewhart_total_time = time.perf_counter() - start_time
    shewhart_fa = sum(1 for h, label in zip(shewhart_history, chunk_labels) if h['any_ooc'] and label == 0)
    in_control_chunks = sum(1 for label in chunk_labels if label == 0)

    shewhart_metrics = {
        'method': 'Baseline Shewhart Chart',
        'total_chunks': num_chunks,
        'total_samples': len(df),
        **_bound_metrics(raw_series, features, shewhart_bounds, ref_widths),
        'detection_pct': _detection_rate(shewhart_history, chunk_labels),
        # Limits are fixed from Phase I and do not depend on the chunk being judged,
        # so the in-sample and one-step-ahead decisions coincide -- except on chunk 0,
        # which fitted them and is not excluded here.
        **_preq_rates([dict(h, preq_any_ooc=h['any_ooc']) for h in shewhart_history], chunk_labels),
        **_preq_arls([dict(h, preq_any_ooc=h['any_ooc']) for h in shewhart_history], chunk_labels),
        **_fixed_limit_preq(raw_series, features, shewhart_bounds, chunk_size),
        # Limits are fitted once in Phase I and never change, so the trajectory
        # is constant and peak = mean. Expressed through the same helper so
        # every arm reports the same three columns.
        **_state_stats([state_cardinality(shewhart_bounds)] * num_chunks),
        'total_ooc_chunks': sum(1 for h in shewhart_history if h['any_ooc']),
        'ooc_chunk_rate': sum(1 for h in shewhart_history if h['any_ooc']) / num_chunks,
        'false_alarm_rate': (shewhart_fa / in_control_chunks
                             if in_control_chunks > 0 else float('nan')),
        'arl_0': _compute_arl0(shewhart_history, chunk_labels, in_control_chunks),
        'arl_1': _compute_arl1(shewhart_history, chunk_labels),
        'total_time_sec': shewhart_total_time
    }

    # ================================================================== #
    # 3. Baseline Method: EWMA Control Chart (lambda=0.2, L=3)           #
    # ================================================================== #
    print("\n--- [3/5] Running Baseline 2: EWMA Control Chart ---")
    start_time = time.perf_counter()
    lam = 0.2
    L_ewma = 3.0
    ewma_stats = {feat: phase1_df[feat].mean() for feat in features}
    ewma_bounds = {}
    for feat in features:
        mu = phase1_df[feat].mean()
        sd = phase1_df[feat].std()
        margin = L_ewma * sd * np.sqrt(lam / (2.0 - lam))
        ewma_bounds[feat] = (mu - margin, mu + margin)

    ewma_history = []
    # The EWMA statistic per sample, kept so coverage, joint coverage and width are
    # evaluated on the quantity this chart's limits are actually drawn for.
    ewma_series = {feat: np.empty(len(df), dtype=float) for feat in features}
    ewma_pos = 0

    for i in range(num_chunks):
        chunk_df = df.iloc[i * chunk_size : (i + 1) * chunk_size]
        t_start = time.perf_counter()
        any_ooc = False

        for feat in features:
            vals = chunk_df[feat].values
            lcl, ucl = ewma_bounds[feat]
            ooc_cnt = 0
            for j, v in enumerate(vals):
                ewma_stats[feat] = lam * v + (1.0 - lam) * ewma_stats[feat]
                ewma_series[feat][ewma_pos + j] = ewma_stats[feat]
                if ewma_stats[feat] < lcl or ewma_stats[feat] > ucl:
                    ooc_cnt += 1

            if ooc_cnt >= ooc_threshold_count:
                any_ooc = True
        ewma_pos += len(chunk_df)

        t_latency = (time.perf_counter() - t_start) * 1000.0
        ewma_history.append({'any_ooc': any_ooc, 'latency_ms': t_latency})

    ewma_total_time = time.perf_counter() - start_time
    ewma_fa = sum(1 for h, label in zip(ewma_history, chunk_labels) if h['any_ooc'] and label == 0)

    ewma_metrics = {
        'method': 'Baseline EWMA Chart',
        'total_chunks': num_chunks,
        'total_samples': len(df),
        **_bound_metrics(ewma_series, features, ewma_bounds, ref_widths),
        'detection_pct': _detection_rate(ewma_history, chunk_labels),
        # Limits are fixed from Phase I and do not depend on the chunk being judged,
        # so the in-sample and one-step-ahead decisions coincide -- except on chunk 0,
        # which fitted them and is not excluded here.
        **_preq_rates([dict(h, preq_any_ooc=h['any_ooc']) for h in ewma_history], chunk_labels),
        **_preq_arls([dict(h, preq_any_ooc=h['any_ooc']) for h in ewma_history], chunk_labels),
        **_fixed_limit_preq(ewma_series, features, ewma_bounds, chunk_size),
        # Fixed Phase I limits plus the running EWMA statistic: constant size.
        **_state_stats([state_cardinality(ewma_bounds)
                        + state_cardinality(ewma_stats)] * num_chunks),
        'total_ooc_chunks': sum(1 for h in ewma_history if h['any_ooc']),
        'ooc_chunk_rate': sum(1 for h in ewma_history if h['any_ooc']) / num_chunks,
        'false_alarm_rate': (ewma_fa / in_control_chunks
                             if in_control_chunks > 0 else float('nan')),
        'arl_0': _compute_arl0(ewma_history, chunk_labels, in_control_chunks),
        'arl_1': _compute_arl1(ewma_history, chunk_labels),
        'total_time_sec': ewma_total_time
    }

    # ================================================================== #
    # 4. Baseline Method: Conventional Full-History Percentile Chart      #
    # ================================================================== #
    print("\n--- [4/5] Running Baseline 3: Conventional Full-History Percentile ---")
    start_time = time.perf_counter()
    conv_history = []
    history_buffer = {feat: [] for feat in features}
    conv_traj = []
    conv_instr = 0.0
    conv_preq = {'covered': 0, 'total': 0, 'joint_covered': 0, 'joint_total': 0, 'w': {}, 'wn': 0}

    # Process chunks with full accumulated history
    for i in range(num_chunks):
        chunk_df = df.iloc[i * chunk_size : (i + 1) * chunk_size]
        t_start = time.perf_counter()
        any_ooc = False

        # Accumulate stream history
        # One-step-ahead first: judge this chunk against the limits from chunks 1..i-1,
        # before it is allowed to contribute to them.
        preq_ooc = None
        if history_buffer[features[0]]:
            preq_ooc = False
            joint_inb = None
            for feat in features:
                hv = np.asarray(history_buffer[feat])
                plo, phi = np.percentile(hv, [0.5, 99.5])
                v = chunk_df[feat].values
                inb = (v >= plo) & (v <= phi)
                conv_preq['w'][feat] = conv_preq['w'].get(feat, 0.0) + (phi - plo)
                conv_preq['wn'] = conv_preq.get('wn', 0)
                conv_preq['covered'] += int(inb.sum())
                conv_preq['total'] += inb.size
                joint_inb = inb if joint_inb is None else (joint_inb & inb)
                if int(np.sum(~inb)) >= ooc_threshold_count:
                    preq_ooc = True
            conv_preq['joint_covered'] += int(joint_inb.sum())
            conv_preq['joint_total'] += joint_inb.size
            conv_preq['wn'] += 1

        for feat in features:
            history_buffer[feat].extend(chunk_df[feat].tolist())
            if percentile_window is not None and len(history_buffer[feat]) > percentile_window:
                del history_buffer[feat][:-percentile_window]

        # Percentile bounds per feature, over whatever history is retained
        for feat in features:
            hist_vals = np.array(history_buffer[feat])
            lcl, ucl = np.percentile(hist_vals, [0.5, 99.5])
            vals = chunk_df[feat].values
            ooc_cnt = np.sum((vals < lcl) | (vals > ucl))
            if ooc_cnt >= ooc_threshold_count:
                any_ooc = True

        t_latency = (time.perf_counter() - t_start) * 1000.0
        conv_history.append({'any_ooc': any_ooc, 'latency_ms': t_latency,
                             'preq_any_ooc': preq_ooc})

        # Instrumentation. state_cardinality on a list of floats returns its
        # length, so the count is taken analytically in O(D) instead of walking
        # millions of elements every chunk -- the walk made this arm's reported
        # runtime mostly measurement (1,279 s on MetroPT-3). Its own cost is
        # still timed and subtracted below.
        _t = time.perf_counter()
        conv_traj.append(sum(len(history_buffer[f]) for f in features))
        conv_instr += time.perf_counter() - _t

    conv_total_time = time.perf_counter() - start_time - conv_instr
    conv_fa = sum(1 for h, label in zip(conv_history, chunk_labels) if h['any_ooc'] and label == 0)
    # Final limits, i.e. those fitted on the whole accumulated history, so the pass matches
    # the one applied to every other method.
    conv_bounds = {feat: tuple(np.percentile(np.asarray(history_buffer[feat]), [0.5, 99.5]))
                   for feat in features}

    conv_metrics = {
        'method': ('Baseline Full-History Percentile' if percentile_window is None
                   else f'Baseline Sliding-Window Percentile (W={percentile_window})'),
        'total_chunks': num_chunks,
        'total_samples': len(df),
        **_bound_metrics(raw_series, features, conv_bounds, ref_widths),
        'detection_pct': _detection_rate(conv_history, chunk_labels),
        **_preq_rates(conv_history, chunk_labels),
        **_preq_arls(conv_history, chunk_labels),
        'preq_coverage_pct': conv_preq['covered'] / max(1, conv_preq['total']) * 100.0,
        'preq_joint_coverage_pct': conv_preq['joint_covered'] / max(1, conv_preq['joint_total']) * 100.0,
        'preq_width_ratio': _width_ratio(
            {f: conv_preq['w'][f] / max(1, conv_preq['wn']) for f in conv_preq['w']},
            ref_widths, features),
        **_state_stats(conv_traj),
        'total_ooc_chunks': sum(1 for h in conv_history if h['any_ooc']),
        'ooc_chunk_rate': sum(1 for h in conv_history if h['any_ooc']) / num_chunks,
        'false_alarm_rate': (conv_fa / in_control_chunks
                             if in_control_chunks > 0 else float('nan')),
        'arl_0': _compute_arl0(conv_history, chunk_labels, in_control_chunks),
        'arl_1': _compute_arl1(conv_history, chunk_labels),
        'total_time_sec': conv_total_time
    }

    if run_bootstrap:
        # ================================================================== #
        # 5. Baseline Method: Conventional Bootstrap Percentile              #
        #    (genuine resampling -- the method the paper's motivation names)  #
        # ================================================================== #
        #
        # Baseline 3 above accumulates the full history and calls np.percentile once. That is
        # a plain empirical percentile, not a bootstrap, even though every earlier revision of
        # this script called it one. This method is the thing the name promised: B resamples
        # drawn with replacement from the accumulated history, a percentile per resample, and
        # the mean across resamples as the limit.
        #
        # It exists to make the comparison the paper's own motivation calls for -- "quality
        # engineers rely on conventional bootstrap to estimate LCL/UCL non-parametrically" --
        # and to show what that costs. Its RNG is a local Generator, so it does not disturb
        # the global numpy state the RBULT run above depends on.
        print(f"\n--- Running Baseline 4: Bootstrap (B={BOOT_B}, window={boot_window}) ---")
        boot_rng = np.random.default_rng(BOOT_SEED)
        # Separate stream for the one-step-ahead pre-pass, so drawing for it does not shift
        # the sequence the main path consumes and silently change this baseline's results.
        boot_rng_preq = np.random.default_rng(BOOT_SEED + 1)
        start_time = time.perf_counter()
        boot_history = []
        boot_buffer = {feat: [] for feat in features}
        boot_traj = []
        boot_instr = 0.0
        boot_preq = {'covered': 0, 'total': 0, 'joint_covered': 0, 'joint_total': 0, 'w': {}, 'wn': 0}

        for i in range(num_chunks):
            chunk_df = df.iloc[i * chunk_size : (i + 1) * chunk_size]
            t_start = time.perf_counter()
            any_ooc = False

            preq_ooc = None
            if boot_buffer[features[0]]:
                preq_ooc = False
                joint_inb = None
                for feat in features:
                    hv = np.asarray(boot_buffer[feat], dtype=float)
                    bidx = boot_rng_preq.integers(0, hv.size, size=(BOOT_B, hv.size))
                    blo, bhi = np.percentile(hv[bidx], [0.5, 99.5], axis=1)
                    v = chunk_df[feat].values
                    inb = (v >= blo.mean()) & (v <= bhi.mean())
                    boot_preq['w'][feat] = boot_preq['w'].get(feat, 0.0) + float(bhi.mean() - blo.mean())
                    boot_preq['covered'] += int(inb.sum())
                    boot_preq['total'] += inb.size
                    joint_inb = inb if joint_inb is None else (joint_inb & inb)
                    if int(np.sum(~inb)) >= ooc_threshold_count:
                        preq_ooc = True
                boot_preq['joint_covered'] += int(joint_inb.sum())
                boot_preq['joint_total'] += joint_inb.size
                boot_preq['wn'] += 1

            for feat in features:
                boot_buffer[feat].extend(chunk_df[feat].tolist())
                if boot_window is not None and len(boot_buffer[feat]) > boot_window:
                    del boot_buffer[feat][:-boot_window]

            for feat in features:
                hist_vals = np.asarray(boot_buffer[feat], dtype=float)
                n = hist_vals.size
                # B resamples of size n, drawn with replacement -- the definition of the
                # bootstrap, and the step baseline 3 skips entirely.
                idx = boot_rng.integers(0, n, size=(BOOT_B, n))
                lo_b, hi_b = np.percentile(hist_vals[idx], [0.5, 99.5], axis=1)
                lcl, ucl = float(lo_b.mean()), float(hi_b.mean())

                vals = chunk_df[feat].values
                ooc_cnt = np.sum((vals < lcl) | (vals > ucl))
                if ooc_cnt >= ooc_threshold_count:
                    any_ooc = True

            t_latency = (time.perf_counter() - t_start) * 1000.0
            boot_history.append({'any_ooc': any_ooc, 'latency_ms': t_latency,
                                 'preq_any_ooc': preq_ooc})

            # Instrumentation -- see the note in baseline 3. The transient B x n
            # resample matrix is counted because it must be live at once, which
            # is the cost the percentile baseline never pays.
            _t = time.perf_counter()
            boot_traj.append(sum(len(boot_buffer[f]) for f in features)
                             + BOOT_B * len(boot_buffer[features[0]]))
            boot_instr += time.perf_counter() - _t

        boot_total_time = time.perf_counter() - start_time - boot_instr
        boot_fa = sum(1 for h, label in zip(boot_history, chunk_labels) if h['any_ooc'] and label == 0)
        # Final limits from B resamples of the whole accumulated history, same pass as above.
        boot_bounds = {}
        for feat in features:
            hv = np.asarray(boot_buffer[feat], dtype=float)
            idx = boot_rng.integers(0, hv.size, size=(BOOT_B, hv.size))
            lo_b, hi_b = np.percentile(hv[idx], [0.5, 99.5], axis=1)
            boot_bounds[feat] = (float(lo_b.mean()), float(hi_b.mean()))

        boot_metrics = {
            'method': (f'Baseline Sliding-Window Bootstrap (W={boot_window}, B={BOOT_B})'
                       if boot_window is not None else
                       f'Baseline Full-History Bootstrap (B={BOOT_B})'),
            'total_chunks': num_chunks,
            'total_samples': len(df),
            **_bound_metrics(raw_series, features, boot_bounds, ref_widths),
            'detection_pct': _detection_rate(boot_history, chunk_labels),
            **_preq_rates(boot_history, chunk_labels),
            **_preq_arls(boot_history, chunk_labels),
            'preq_coverage_pct': boot_preq['covered'] / max(1, boot_preq['total']) * 100.0,
            'preq_joint_coverage_pct': boot_preq['joint_covered'] / max(1, boot_preq['joint_total']) * 100.0,
            'preq_width_ratio': _width_ratio(
                {f: boot_preq['w'][f] / max(1, boot_preq['wn']) for f in boot_preq['w']},
                ref_widths, features),
            **_state_stats(boot_traj),
            'total_ooc_chunks': sum(1 for h in boot_history if h['any_ooc']),
            'ooc_chunk_rate': sum(1 for h in boot_history if h['any_ooc']) / num_chunks,
            'false_alarm_rate': (boot_fa / in_control_chunks
                                 if in_control_chunks > 0 else float('nan')),
            'arl_0': _compute_arl0(boot_history, chunk_labels, in_control_chunks),
            'arl_1': _compute_arl1(boot_history, chunk_labels),
            'total_time_sec': boot_total_time
        }

    # ================================================================== #
    # 5. Benchmark Summary Display & Export                              #
    # ================================================================== #
    # Fixed-limit charts: their only width is the one they always held.
    for m in (shewhart_metrics, ewma_metrics):
        m['preq_width_ratio'] = _width_ratio(m.pop('_preq_widths'), ref_widths, features)

    all_metrics = [shewhart_metrics, ewma_metrics, conv_metrics]
    if run_bootstrap:
        all_metrics.append(boot_metrics)
    if run_ablation:
        all_metrics.append(nofilt_metrics)
    all_metrics.append(rbult_metrics)

    # Display string for the mean +/- sd row, built once so both the console
    # table and the markdown file can read it like any other metric.
    for _m in all_metrics:
        _mu, _sd = _m.get('state_values_mean'), _m.get('state_values_sd')
        _m['_state_mean_sd'] = ('--' if _mu is None or _mu != _mu
                                else f"{_mu:,.0f} +/- {_sd:,.0f}")

    # Rows are (label, key, format). Built by iterating over all_metrics rather than
    # naming each method, so adding or removing a baseline needs no edit here.
    # Two tables, not one interleaved block. Each protocol is internally consistent and a
    # reader can hold to one of them; an interleaved table invites picking whichever row
    # reads better, and in-sample does not flatter uniformly -- it favours the proposed
    # method on coverage and width and penalises it on detection and ARL1.
    PREQ_ROWS = [
        ('Coverage (%)',                 'preq_coverage_pct',       '{:.2f}'),
        ('Joint Coverage (%)',           'preq_joint_coverage_pct', '{:.2f}'),
        ('Width ratio vs in-control',    'preq_width_ratio',        '{:.3f}'),
        ('Detection Rate (%)',           'preq_detection_pct',      '{:.2f}'),
        ('Chunk-level FAR (%)',          'preq_chunk_far_pct',      '{:.2f}'),
        ('ARL0',                         'preq_arl_0',              '{:.2f}'),
        ('ARL1',                         'preq_arl_1',              '{:.2f}'),
    ]
    STATE_ROWS = [
        ('State values retained (peak)', 'state_values',            '{:.0f}'),
        ('State values mean +/- sd',     '_state_mean_sd',          '{}'),
        ('State KB (peak x 8 B)',        'state_kb_c',              '{:.2f}'),
    ]
    INSAMPLE_ROWS = [
        ('Coverage (%)',                 'overall_coverage_pct',    '{:.2f}'),
        ('Joint Coverage (%)',           'joint_coverage_pct',      '{:.2f}'),
        ('Width ratio vs in-control',    'width_ratio',             '{:.3f}'),
        ('Detection Rate (%)',           'detection_pct',           '{:.2f}'),
        ('Chunk-level FAR (%)',          '_chunk_far_pct',          '{:.2f}'),
        ('ARL0',                         'arl_0',                   '{:.2f}'),
        ('ARL1',                         'arl_1',                   '{:.2f}'),
    ]
    for m in all_metrics:
        m['_chunk_far_pct'] = m['false_alarm_rate'] * 100

    short = {
        'Baseline Shewhart Chart': 'Shewhart',
        'Baseline EWMA Chart': 'EWMA',
        'Baseline Full-History Percentile': 'Full-Hist Pctile',
        f'Baseline Sliding-Window Percentile (W={percentile_window})': f'Pctile W={percentile_window}',
        f'Baseline Sliding-Window Bootstrap (W={boot_window}, B={BOOT_B})': f'Boot W={boot_window}',
        f'Baseline Full-History Bootstrap (B={BOOT_B})': f'Boot full-hist',
        'Ablation RBULT (no Z-filter)': 'RBULT no-filter',
        'Proposed RBULT-SPC': 'RBULT-SPC',
    }
    names = [short.get(m['method'], m['method']) for m in all_metrics]

    width = 34 + len(all_metrics) * 21

    def _print_table(title, rows):
        print("\n" + "=" * width)
        print("  " + title)
        print("=" * width)
        print(f"{'Evaluation Metric':<32} | " + " | ".join(f"{n:<18}" for n in names))
        print("-" * width)
        for label, key, fmt in rows:
            cells = " | ".join(f"{fmt.format(m[key]):<18}" for m in all_metrics)
            print(f"{label:<32} | {cells}")
        print("=" * width)

    _print_table("TABLE 1 -- ONE-STEP-AHEAD (the deployed protocol; quote these)",
                 PREQ_ROWS + STATE_ROWS)
    _print_table("TABLE 2 -- IN-SAMPLE (retrospective; for reconciling older reports)",
                 INSAMPLE_ROWS)

    # Save CSV and Markdown report
    os.makedirs('results', exist_ok=True)
    # peak_memory_kb is dropped: sys.getsizeof does not recurse, so it sized a different
    # thing for every method and was never a measurement of the same quantity. The state
    # columns replace it. compute_spc_metrics() still returns it for older scripts.
    # Dropped alongside peak_memory_kb: a wall-clock figure measured in CPython on a laptop
    # cannot be compared across methods whose constant factors live in different libraries
    # (numpy's C sort against scipy's Python-level fitting), and AI4I has no time column, so
    # there is no arrival period to turn it into a feasibility statement. Where a stream does
    # carry time, utilization U = C/T against the worst case is the right framing --
    # PROJECT_STATUS.md sec.3. total_time_sec is kept as a run-level diagnostic only.
    _DROP = ['_chunk_far_pct', 'peak_memory_kb', 'avg_latency_ms', 'latency_median_ms',
             'latency_p95_ms', 'latency_p99_ms', 'latency_max_ms']
    comparison_df = pd.DataFrame(all_metrics).drop(columns=_DROP, errors='ignore')
    comparison_df.to_csv(csv_output, index=False)

    # The trailing column states what the row measures. It deliberately carries no verdict:
    # earlier revisions hardcoded claims there ("Controlled at 1.60% (~1% target)",
    # "Real-time Streaming (< 70 ms)") that were neither recomputed nor true of the numbers
    # printed beside them.
    NOTES = {
        'Coverage (%)': 'Marginal, averaged over dimensions. EWMA scores its own smoothed statistic, not raw values, so its column is not comparable with the others.',
        'Joint Coverage (%)': 'Inside the limits on ALL D dimensions at once -- the quantity Bonferroni claims to control. Decays as (marginal)^D when limits do not tighten with D, which marginal coverage hides.',
        'Width ratio vs in-control': 'Width over the interval covering 1-alpha_dim of IN-CONTROL rows, per feature then averaged. 1.0 is correct, above is over-wide. The companion to coverage, since unbounded limits cover everything.',
        'Detection Rate (%)': 'Share of fault chunks alarmed. Meaningless for a chart that alarms on nearly every chunk -- read beside the FAR row.',
        'Chunk-level FAR (%)': f'Over {in_control_chunks} in-control chunks only, so it carries little weight on this dataset.',
        'ARL0': 'Right-censored at the observation window when no false alarm occurs.',
        'ARL1': 'NaN when nothing was ever detected. Not ARL0-matched across methods, so it does not support a speed claim on its own.',
        'State values retained (peak)': 'Largest number of numeric values held at any point in the stream, excluding config constants and evaluation bookkeeping. Peak rather than final, because provisioning memory for anything less than the peak is an out-of-memory error. Implementation-independent, and identical under both protocols.',
        'State values mean +/- sd': 'The same count averaged over chunks. Read it BESIDE the peak, never instead of it: a bounded method sits close to its peak, while a method whose state grows with the stream averages about half of it and keeps changing with stream length. Not a memory figure on its own.',
        'State KB (peak x 8 B)': 'The peak at float64 width -- what a C implementation would hold, without CPython overhead. Derived, not measured.',
    }

    hdr = " | ".join(m['method'] for m in all_metrics)
    sep = "|---" * (len(all_metrics) + 2) + "|"

    def _md_table(title, note, rows):
        out = [f"## {title}", "", note, "",
               f"| Evaluation Metric | {hdr} | Note |", sep]
        for label, key, fmt in rows:
            cells = " | ".join(fmt.format(m[key]) for m in all_metrics)
            out.append(f"| **{label}** | {cells} | {NOTES.get(label, '')} |")
        out.append("")
        return out

    lines = [f"# Full SPC Benchmark Results: {dataset_label}", "",
             f"Chunk size {chunk_size}, chunk alarm threshold C = {ooc_threshold_count}, "
             f"{in_control_chunks} in-control of {num_chunks} chunks. Seed {RBULT_SEED}.", "",
             "Every metric is reported under both scoring protocols, in separate tables. A "
             "reader should hold to one of them: in-sample does not flatter uniformly -- it "
             "favours the proposed method on coverage and width and penalises it on detection "
             "and ARL1, so mixing rows produces a table that is wrong in its favour on every "
             "line. See results/AI4I_BENCHMARK_FINDINGS.md sec.0 for the definitions.", ""]
    lines += _md_table(
        "Table 1 -- one-step-ahead",
        "Each chunk judged against the limits in force **before it arrived**, which is what a "
        "deployed chart does. Excludes the first chunk. **These are the figures to quote.**",
        PREQ_ROWS + STATE_ROWS)
    lines += ["---", ""]
    lines += _md_table(
        "Table 2 -- in-sample",
        "Each chunk judged against the **final** limits, applied retrospectively to the whole "
        "stream. The loosest reading available, and the protocol every earlier report in this "
        "project used. Kept so those reports can be reconciled.",
        INSAMPLE_ROWS)
    with open(md_output, 'w') as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nSaved benchmark summary to: {csv_output}")
    print(f"Saved comparison table to:  {md_output}")

    return rbult_metrics


def _compute_arl0(history: list, labels: list, in_control_chunks: int) -> float:
    runs = []
    curr = 0
    for h, label in zip(history, labels):
        if label == 0:
            if h['any_ooc']:
                runs.append(curr)
                curr = 0
            else:
                curr += 1
    if curr > 0:
        runs.append(curr)
    # NaN when there is no in-control data; otherwise, with no false alarm the
    # value is right-censored at the observation window and returned as a bound.
    if in_control_chunks == 0:
        return float('nan')
    return float(np.mean(runs)) if runs else float(in_control_chunks)


def _compute_arl1(history: list, labels: list) -> float:
    delays = []
    delay = 0
    for h, label in zip(history, labels):
        if label == 1:
            delay += 1
            if h['any_ooc']:
                delays.append(delay)
                delay = 0
        else:
            delay = 0
    # NaN, not 1.0, when nothing was ever detected -- the old fallback was
    # indistinguishable from instant detection.
    return float(np.mean(delays)) if delays else float('nan')


AI4I_FEATURES = [
    'Air temperature [K]', 'Process temperature [K]',
    'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]',
]


def run_ai4i(csv_path: str = 'ai4i2020_Predictive Maintenance Dataset.csv') -> dict:
    """AI4I 2020, monitored as recorded.

    'Tool wear [min]' is NOT differenced. Earlier revisions applied .diff() as "stationary
    preprocessing", which is wrong here: AI4I rows are independent manufactured products
    rather than time steps (UDI is a product index, and there is no time column at all), so
    there is no temporal trend to remove. Worse, Tool wear is a cumulative counter that
    resets 119 times as tools are replaced, and diff() turns each reset into a -198..-253
    spike. Normal wear increments span 2..5, so 98.8% of the derived feature's range came
    from those 119 artefacts, and every boundary violation RBULT recorded on that channel
    was a tool change rather than a process anomaly.
    """
    print(f"Loading dataset: {csv_path}...")
    df = pd.read_csv(csv_path)
    return run_spc_benchmark(
        df=df, features=AI4I_FEATURES, label_col='Machine failure',
        dataset_label='AI4I 2020 Dataset',
        csv_output='results/spc_ai4i_benchmark_results.csv',
        md_output='results/spc_ai4i_benchmark_comparison.md',
        chunk_size=100, run_ablation=True)


if __name__ == '__main__':
    run_ai4i()
