"""
EVT-GPD Streaming Control Chart
================================

Drop-in alternative to RBULTControlChart that estimates UCL/LCL via
Generalized Pareto Distribution (GPD) fitting instead of bootstrap resampling.

Design goals
------------
* Same public interface as RBULTControlChart (update_chunk, compute_spc_metrics,
  get_bounds) so it plugs straight into existing benchmark scripts.
* O(D) algorithmic state: only GPD parameters + running exceedance buffer per
  feature, bounded by `max_exceedances`.
* Bonferroni FWER correction across D dimensions, same as RBULT.
* Graceful fallback to empirical quantile when exceedances < min_fit_n (GPD MLE
  is unstable on tiny samples).

Key differences from RBULT
---------------------------
* UCL/LCL come from a closed-form GPD formula, not bootstrap resampling.
* Can extrapolate beyond the largest observed exceedance (heavy-tail regime).
* Threshold u is set per dimension as the `u_quantile` quantile of the
  in-control warm-up data (Peaks-over-Threshold approach).
* State per dimension: u, xi_hat, sigma_hat, n_exc, and a circular buffer of
  the last `max_exceedances` exceedances for periodic refit.

Why `u_quantile` is a free parameter and not `1 - alpha_dim`
------------------------------------------------------------
POT only buys anything when the threshold sits BELOW the quantile being
estimated, so the GPD has a tail to extrapolate across. Setting u at the
target quantile makes zeta_u = alpha_dim, hence p / zeta_u = 1, hence the
GPD term in eq 4.13 multiplies out to zero and the return level collapses
to u itself -- an MLE per dimension per refit that reproduces the empirical
quantile used to set its own threshold. The default of 0.95 keeps the
exceedance count proportional to the warm-up size rather than to alpha_dim,
which also stops the GPD path from going dark as D grows.

Reference
---------
Coles, S. (2001). An Introduction to Statistical Modeling of Extreme Values.
Springer. Chapter 4 (GPD / POT), eq 4.13:

    x_p = u + (sigma / xi) * [ (p / zeta_u) ** (-xi) - 1 ]

where zeta_u = P(X > u) is the exceedance probability. The division by
zeta_u converts the GPD's conditional tail probability back to an
unconditional one and must not be dropped.
"""

from __future__ import annotations

import math
import time
import warnings
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import genpareto


# ---------------------------------------------------------------------------
# Per-dimension GPD state
# ---------------------------------------------------------------------------

class _GPDState:
    """Streaming GPD estimator for one feature dimension.

    State kept (O(1) bounded by max_exceedances):
        u_lower, u_upper : POT thresholds for lower / upper tail
        xi_lo, sigma_lo  : GPD shape/scale for lower tail  (exceedances of -x)
        xi_hi, sigma_hi  : GPD shape/scale for upper tail
        exc_lo, exc_hi   : circular buffers of exceedances (bounded length)
        n_lo, n_hi       : cumulative counts of exceedances seen
        n_total          : cumulative count of all samples seen
        lcl, ucl         : current control limits (nan until fitted)
    """

    def __init__(self, alpha_dim: float, coverage: float,
                 warmup_n: int, max_exceedances: int, min_fit_n: int,
                 u_quantile: float = 0.95):
        """
        Args:
            alpha_dim    : per-dimension false alarm rate (after FWER correction)
            coverage     : 1 - alpha_dim, the target coverage (NOT the threshold)
            warmup_n     : minimum number of in-control samples before first fit
            max_exceedances: circular buffer size for exceedance storage
            min_fit_n    : minimum exceedances required for GPD MLE
            u_quantile   : quantile at which the POT threshold u is placed. Must
                           be below `coverage`, or the GPD has nothing to
                           extrapolate across and the return level collapses to
                           u (see module docstring).
        """
        self.alpha_dim = alpha_dim
        self.coverage = coverage          # 1 - alpha_dim, the TARGET
        self.u_quantile = u_quantile      # where the THRESHOLD sits
        self.warmup_n = warmup_n
        self.max_exceedances = max_exceedances
        self.min_fit_n = min_fit_n

        # Thresholds (set after warm-up)
        self.u_lower: Optional[float] = None   # lower tail threshold (in -x space)
        self.u_upper: Optional[float] = None   # upper tail threshold

        # GPD parameters
        self.xi_lo: float = 0.0
        self.sigma_lo: float = 1.0
        self.xi_hi: float = 0.0
        self.sigma_hi: float = 1.0

        # Exceedance buffers (bounded O(1))
        self.exc_lo: deque = deque(maxlen=max_exceedances)
        self.exc_hi: deque = deque(maxlen=max_exceedances)
        self.n_lo: int = 0
        self.n_hi: int = 0
        self.n_total: int = 0

        # Control limits
        self.lcl: float = float('nan')
        self.ucl: float = float('nan')

        # True when the last refit of that tail used the empirical fallback
        # rather than the GPD. Surfaced via EVTControlChart.get_gpd_params()
        # so a run that never reaches the GPD path cannot pass as EVT.
        self.fallback_hi: bool = False
        self.fallback_lo: bool = False

        # Warm-up buffer (dropped after threshold is set)
        self._warmup_buf: List[float] = []
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Warm-up phase: collect data to set threshold u
    # ------------------------------------------------------------------

    def _finish_warmup(self) -> None:
        """Set POT threshold from warm-up data and seed exceedance buffers."""
        arr = np.asarray(self._warmup_buf)

        # Upper tail: u = quantile(data, u_quantile)
        self.u_upper = float(np.quantile(arr, self.u_quantile))
        # Lower tail: u = quantile(-data, u_quantile)  (mirror trick)
        self.u_lower = float(np.quantile(-arr, self.u_quantile))

        # Seed exceedance buffers from warm-up data
        for x in arr:
            exc_hi = x - self.u_upper
            if exc_hi > 0:
                self.exc_hi.append(exc_hi)
                self.n_hi += 1
            exc_lo = (-x) - self.u_lower
            if exc_lo > 0:
                self.exc_lo.append(exc_lo)
                self.n_lo += 1

        self._warmup_buf = []   # release memory
        self._refit()

    def _refit(self) -> None:
        """Refit GPD to current exceedance buffers and update limits."""
        self.fallback_hi = False
        self.fallback_lo = False
        self.ucl = self._fit_tail(
            np.asarray(self.exc_hi), self.u_upper,
            tail='upper', attr='hi'
        )
        lcl_neg = self._fit_tail(
            np.asarray(self.exc_lo), self.u_lower,
            tail='lower', attr='lo'
        )
        self.lcl = -lcl_neg if not math.isnan(lcl_neg) else float('nan')
        self._fitted = True

    def _fit_tail(self, exc: np.ndarray, u: float,
                  tail: str, attr: str) -> float:
        """Fit GPD to exceedances and return the control limit.

        Falls back to empirical max + small buffer when sample is too small.

        Returns the UCL in the ORIGINAL (not mirrored) scale for the upper
        tail, or the mirrored-scale limit (positive) for the lower tail.
        """
        # Unconditional probability mass in ONE tail. alpha_dim is the
        # two-sided per-dimension budget, so each tail gets half of it --
        # the same split RBULTControlChart uses for its P-square estimators
        # (alpha_dim / 2 and 1 - alpha_dim / 2). Spending alpha_dim in each
        # tail would put 2 * alpha_dim outside the limits and break the
        # Bonferroni guarantee the correction exists to provide.
        p_tail = self.alpha_dim / 2.0

        # zeta_u = P(X > u), estimated from the CUMULATIVE exceedance count.
        # Must not be len(exc): exc is a circular buffer capped at
        # max_exceedances, so once it saturates len(exc) stops tracking the
        # true exceedance rate and zeta_u silently decays.
        n_exc_total = self.n_hi if attr == 'hi' else self.n_lo
        zeta_u = n_exc_total / max(1, self.n_total)

        # p_tail / zeta_u >= 1 means u already sits at or above the target
        # quantile, so there is no tail left to extrapolate and eq 4.13 would
        # return a limit at or below u. Caller set u_quantile too high.
        usable = len(exc) >= self.min_fit_n and 0.0 < p_tail < zeta_u

        if usable:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    # scipy genpareto: shape=xi, loc=0, scale=sigma
                    xi, _, sigma = genpareto.fit(exc, floc=0)

                # Store parameters
                setattr(self, f'xi_{attr}', xi)
                setattr(self, f'sigma_{attr}', sigma)

                # Smith (1985): the GPD MLE is regular only for xi > -0.5;
                # below that it is not asymptotically normal, and at xi <= -1
                # not even consistent. Heavily tied data (sensor readings
                # quantised to 0.1 units, say) drives xi far negative because
                # the exceedances take very few distinct values, and the
                # resulting bounded endpoint sits just above u. Treat such a
                # fit as a failure rather than reporting its limit.
                if not (xi > -0.5) or not (sigma > 0.0):
                    raise ValueError(
                        f"irregular GPD fit: xi={xi:.3f}, sigma={sigma:.3g}"
                    )

                # GPD return level (Coles 2001, eq 4.13).
                # The p_tail / zeta_u ratio converts the GPD's CONDITIONAL
                # tail probability (given X > u) back to an unconditional one.
                ratio = p_tail / zeta_u
                if abs(xi) < 1e-10:
                    # Exponential limit: xi -> 0
                    limit = u + sigma * (-math.log(ratio))
                else:
                    limit = u + (sigma / xi) * (ratio ** (-xi) - 1.0)

                # A bounded upper endpoint (xi < 0) can place the return level
                # below u; that is a degenerate fit, not an estimate.
                if math.isfinite(limit) and limit >= u:
                    return float(limit)

            except Exception:
                pass  # fall through to empirical fallback

        # Empirical fallback. Takes the conditional quantile of the
        # exceedances rather than `max(exc) * 1.1`, whose 1.1 was arbitrary
        # and whose max is a high-variance estimator: on 25 exceedances of a
        # symmetric normal stream it produced bounds of (-3.41, +2.64) where
        # +/-1.645 was wanted, asymmetric purely from sampling noise.
        setattr(self, f'fallback_{attr}', True)
        if len(exc) == 0:
            return float(u)

        if 0.0 < p_tail < zeta_u:
            # Empirical POT quantile: the level exceeded with conditional
            # probability p_tail / zeta_u, given that u was exceeded.
            q = 1.0 - (p_tail / zeta_u)
            return float(u + np.quantile(exc, q))

        # u sits at or above the target quantile, so the target is not
        # identifiable from these exceedances. The largest one is a censored
        # lower bound on the limit; report it without inflating it.
        return float(u + np.max(exc))

    # ------------------------------------------------------------------
    # Public: ingest a chunk of values for this feature
    # ------------------------------------------------------------------

    def ingest(self, values: np.ndarray, refit_every: int = 50) -> None:
        """Process one chunk of values.

        Args:
            values      : 1-D array of raw sensor readings for this feature
            refit_every : refit GPD every this many new exceedances
        """
        self.n_total += len(values)

        if self.u_upper is None:
            # Still in warm-up
            self._warmup_buf.extend(values.tolist())
            if self.n_total >= self.warmup_n:
                self._finish_warmup()
            return

        # Process new exceedances
        new_exc_hi = 0
        new_exc_lo = 0
        for x in values:
            if x > self.u_upper:
                self.exc_hi.append(x - self.u_upper)
                self.n_hi += 1
                new_exc_hi += 1
            if (-x) > self.u_lower:
                self.exc_lo.append((-x) - self.u_lower)
                self.n_lo += 1
                new_exc_lo += 1

        # Periodic refit
        if (new_exc_hi + new_exc_lo > 0 and
                (self.n_hi + self.n_lo) % refit_every < (new_exc_hi + new_exc_lo)):
            self._refit()

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    @property
    def ready(self) -> bool:
        """True once limits are available."""
        return self._fitted and not (math.isnan(self.lcl) or math.isnan(self.ucl))

    def get_bounds(self) -> Tuple[float, float]:
        """Return (LCL, UCL)."""
        return self.lcl, self.ucl


# ---------------------------------------------------------------------------
# Main chart class
# ---------------------------------------------------------------------------

class EVTControlChart:
    """Streaming SPC chart using EVT/GPD tail estimation.

    Mirrors the public interface of RBULTControlChart so it can replace it
    directly in benchmark scripts.

    Memory: O(D * max_exceedances)  — bounded regardless of stream length.
    """

    def __init__(
        self,
        features: List[str],
        alpha_sys: float = 0.05,
        fwer_correction: str = 'bonferroni',
        warmup_chunks: int = 50,
        chunk_size: int = 100,
        max_exceedances: int = 500,
        min_fit_n: int = 30,
        refit_every: int = 50,
        chunk_alarm_rate: float = 0.05,
        u_quantile: Optional[float] = None,
        update_on_ooc: bool = False,
        seed: Optional[int] = None,
    ):
        """
        Args:
            features        : feature (column) names to monitor.
            alpha_sys       : system-level false alarm rate (default 0.05).
            fwer_correction : 'bonferroni' | 'sidak' | 'none'.
            warmup_chunks   : number of in-control chunks for warm-up before
                              the first GPD fit.  Threshold u is set from this
                              data; it is never used for alarm evaluation.
            chunk_size      : expected samples per chunk (used to compute
                              warmup_n = warmup_chunks * chunk_size).
            max_exceedances : circular buffer size per tail per feature.
                              Larger → slower drift, better stability.
            min_fit_n       : minimum exceedances for GPD MLE; uses empirical
                              fallback below this.
            refit_every     : refit GPD after this many new exceedances.
            chunk_alarm_rate: fraction of a chunk that must be OOC to raise
                              an alarm (mirrors RBULTControlChart behaviour).
            u_quantile      : quantile at which the POT threshold u is placed.
                              Must be below 1 - alpha_dim. Lower means more
                              exceedances and a more stable GPD fit, at the
                              cost of extrapolating further. None (default)
                              uses min(0.95, 1 - 5 * alpha_dim), which holds
                              p / zeta_u at or below 0.2 at every D and stays
                              valid at D = 1, where a fixed 0.95 would equal
                              the target coverage and be rejected.
            update_on_ooc   : if False (default) a chunk that raised an alarm
                              is not ingested, so the chart keeps learning
                              from in-control data only. If True every chunk
                              is ingested, which lets a sustained fault widen
                              the limits until it stops being detected.
            seed            : random seed (currently unused — GPD fit is
                              deterministic; reserved for future bootstrap
                              fallback).
        """
        if u_quantile is not None and not 0.0 < u_quantile < 1.0:
            raise ValueError(f"u_quantile must be in (0, 1), got {u_quantile}")
        if seed is not None:
            np.random.seed(seed)

        self.features = features
        self.alpha_sys = alpha_sys
        self.fwer_correction = fwer_correction
        self.warmup_chunks = warmup_chunks
        self.chunk_size = chunk_size
        self.max_exceedances = max_exceedances
        self.min_fit_n = min_fit_n
        self.refit_every = refit_every
        self.chunk_alarm_rate = chunk_alarm_rate
        self.update_on_ooc = update_on_ooc
        self.seed = seed

        D = len(features)

        # Per-dimension alpha after FWER correction
        if fwer_correction == 'bonferroni':
            self._alpha_dim = alpha_sys / D
        elif fwer_correction == 'sidak':
            self._alpha_dim = 1.0 - (1.0 - alpha_sys) ** (1.0 / D)
        else:
            self._alpha_dim = alpha_sys

        coverage = 1.0 - self._alpha_dim
        warmup_n = warmup_chunks * chunk_size

        if u_quantile is None:
            # Keep p / zeta_u <= 0.2 so the GPD always has a real tail to
            # extrapolate, while never placing u above 0.95 (beyond that the
            # exceedance count falls away and the fit destabilises).
            u_quantile = min(0.95, 1.0 - 5.0 * self._alpha_dim)
        self.u_quantile = u_quantile

        if u_quantile >= coverage:
            raise ValueError(
                f"u_quantile ({u_quantile}) must be below the target coverage "
                f"1 - alpha_dim ({coverage:.5f}). At or above it the GPD has "
                f"no tail to extrapolate across and the return level collapses "
                f"to the threshold itself."
            )

        # One GPD state object per feature
        self._states: Dict[str, _GPDState] = {
            feat: _GPDState(
                alpha_dim=self._alpha_dim,
                coverage=coverage,
                warmup_n=warmup_n,
                max_exceedances=max_exceedances,
                min_fit_n=min_fit_n,
                u_quantile=u_quantile,
            )
            for feat in features
        }

        # Chunk counter and history (mirrors RBULT)
        self._chunk_idx: int = 0
        self.history: List[dict] = []

        # Prequential counters (one-step-ahead scoring)
        self._preq: Dict[str, dict] = {
            feat: {'covered': 0, 'total': 0} for feat in features
        }
        self._preq_joint: dict = {'covered': 0, 'total': 0}

    # ------------------------------------------------------------------
    # Core update
    # ------------------------------------------------------------------

    def update_chunk(
        self,
        chunk_df: pd.DataFrame,
        ooc_threshold_count: Optional[int] = None,
        new_sequence: bool = False,
    ) -> dict:
        """Process one data chunk.

        Alarm evaluation uses PRE-ingest limits (the limits in force before
        this chunk is processed). This matches how a deployed control chart
        operates: you judge the chunk against current knowledge, then update
        the model.  Using post-ingest limits would allow the chart to silently
        widen its bounds to accommodate OOC samples and never alarm.

        Args:
            chunk_df            : DataFrame with one row per sample.
            ooc_threshold_count : override default alarm threshold C.
            new_sequence        : ignored (kept for API compatibility with RBULT).

        Returns:
            dict with keys: chunk_idx, is_ooc, ooc_features, n_samples,
                            bounds (per feature), latency_ms.
        """
        t0 = time.perf_counter()
        self._chunk_idx += 1
        k = len(chunk_df)

        # Default alarm count threshold C
        C = (ooc_threshold_count if ooc_threshold_count is not None
             else math.ceil(self.chunk_alarm_rate * k))

        ooc_features: List[str] = []
        bounds: Dict[str, Tuple[float, float]] = {}

        for feat in self.features:
            if feat not in chunk_df.columns:
                continue

            values = chunk_df[feat].to_numpy(dtype=float)
            state = self._states[feat]

            # --- Step 1: capture PRE-ingest limits ---
            pre_ready = state.ready
            if pre_ready:
                lcl_pre, ucl_pre = state.get_bounds()
            else:
                lcl_pre, ucl_pre = float('nan'), float('nan')

            # --- Step 2: prequential scoring with pre-ingest limits ---
            if pre_ready:
                n_in = int(np.sum((values >= lcl_pre) & (values <= ucl_pre)))
                self._preq[feat]['covered'] += n_in
                self._preq[feat]['total'] += len(values)

            # --- Step 3: alarm evaluation with PRE-ingest limits ---
            feat_ooc = False
            if pre_ready:
                bounds[feat] = (lcl_pre, ucl_pre)
                n_ooc = int(np.sum((values < lcl_pre) | (values > ucl_pre)))
                if n_ooc >= C:
                    ooc_features.append(feat)
                    feat_ooc = True

            # --- Step 4: ingest (may refit GPD and update limits) ---
            # Ingest runs AFTER the alarm so this chunk can never widen the
            # limits it is about to be judged against. Chunks that raised an
            # alarm are skipped unless update_on_ooc, which keeps the estimate
            # anchored to in-control data while still letting the chart track
            # a drifting in-control process -- the point of the exceedance
            # buffer and the periodic refit, both of which were unreachable
            # while ingest stopped at the end of warm-up.
            if (not pre_ready) or self.update_on_ooc or (not feat_ooc):
                state.ingest(values, refit_every=self.refit_every)

        # Joint prequential coverage (all dims simultaneously)
        if all(self._states[f].ready for f in self.features
               if f in chunk_df.columns):
            joint_in = np.ones(k, dtype=bool)
            for feat in self.features:
                if feat in chunk_df.columns and feat in bounds:
                    lcl, ucl = bounds[feat]
                    joint_in &= (chunk_df[feat].to_numpy() >= lcl) & \
                                 (chunk_df[feat].to_numpy() <= ucl)
            self._preq_joint['covered'] += int(joint_in.sum())
            self._preq_joint['total'] += k

        is_ooc = len(ooc_features) > 0
        latency_ms = (time.perf_counter() - t0) * 1000.0

        record = dict(
            chunk_idx=self._chunk_idx,
            is_ooc=is_ooc,
            ooc_features=ooc_features,
            n_samples=k,
            bounds=bounds,
            latency_ms=latency_ms,
        )
        self.history.append(record)
        return record

    # ------------------------------------------------------------------
    # Metrics (mirrors RBULTControlChart.compute_spc_metrics)
    # ------------------------------------------------------------------

    def compute_spc_metrics(
        self,
        sample_df: pd.DataFrame,
        in_control_mask: Optional[np.ndarray] = None,
    ) -> dict:
        """Compute coverage, FAR, ARL₀, ARL₁ from recorded history.

        Args:
            sample_df        : full stream DataFrame (used for marginal
                               and joint in-sample coverage).
            in_control_mask  : boolean array (len = n_chunks) marking
                               in-control chunks; derived from history if None.

        Returns:
            dict of metric names → values (NaN where not applicable).
        """
        if not self.history:
            return {}

        chunk_ooc = np.array([h['is_ooc'] for h in self.history])
        n_chunks = len(chunk_ooc)

        # ---------- in-sample coverage (all chunks, final limits) ----------
        all_feat_coverage: List[float] = []
        for feat in self.features:
            state = self._states[feat]
            if not state.ready or feat not in sample_df.columns:
                continue
            lcl, ucl = state.get_bounds()
            vals = sample_df[feat].to_numpy(dtype=float)
            all_feat_coverage.append(float(np.mean((vals >= lcl) & (vals <= ucl))))

        marginal_coverage = float(np.mean(all_feat_coverage)) * 100.0 \
            if all_feat_coverage else float('nan')

        # Joint coverage
        if all_feat_coverage:
            joint_in = np.ones(len(sample_df), dtype=bool)
            for feat in self.features:
                state = self._states[feat]
                if state.ready and feat in sample_df.columns:
                    lcl, ucl = state.get_bounds()
                    joint_in &= ((sample_df[feat].to_numpy() >= lcl) &
                                 (sample_df[feat].to_numpy() <= ucl))
            joint_coverage = float(joint_in.mean()) * 100.0
        else:
            joint_coverage = float('nan')

        # ---------- FAR / ARL₀ from in-control chunks ----------
        if in_control_mask is None:
            # Assume first warmup_chunks are in-control
            mask = np.zeros(n_chunks, dtype=bool)
            mask[:self.warmup_chunks] = True
            in_control_mask = mask

        ic_ooc = chunk_ooc[in_control_mask]
        n_ic = len(ic_ooc)
        false_alarms = int(ic_ooc.sum())

        if n_ic > 0:
            chunk_far = false_alarms / n_ic
        else:
            chunk_far = float('nan')

        # ARL₀: mean run length between false alarms in in-control region
        arl0 = self._compute_arl0(ic_ooc)

        # ---------- ARL₁ from out-of-control chunks ----------
        if in_control_mask.sum() < n_chunks:
            oc_start = int(np.where(~in_control_mask)[0][0])
            oc_ooc = chunk_ooc[oc_start:]
            arl1 = self._compute_arl1(oc_ooc)
        else:
            arl1 = float('nan')

        # ---------- Prequential coverage ----------
        preq_marginal = (
            np.mean([
                v['covered'] / v['total']
                for v in self._preq.values()
                if v['total'] > 0
            ]) * 100.0
            if any(v['total'] > 0 for v in self._preq.values())
            else float('nan')
        )
        preq_joint = (
            self._preq_joint['covered'] / self._preq_joint['total'] * 100.0
            if self._preq_joint['total'] > 0
            else float('nan')
        )

        return dict(
            marginal_coverage_pct=marginal_coverage,
            joint_coverage_pct=joint_coverage,
            joint_far_pct=100.0 - joint_coverage,
            chunk_far=chunk_far,
            false_alarms=false_alarms,
            in_control_chunks=n_ic,
            arl0=arl0,
            arl1=arl1,
            preq_marginal_coverage_pct=preq_marginal,
            preq_joint_coverage_pct=preq_joint,
            alpha_dim=self._alpha_dim,
            alpha_sys=self.alpha_sys,
            n_chunks=n_chunks,
        )

    # ------------------------------------------------------------------
    # ARL helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_arl0(ic_ooc: np.ndarray) -> float:
        """Mean run length between false alarms (in-control region)."""
        if len(ic_ooc) == 0:
            return float('nan')
        alarm_idx = np.where(ic_ooc)[0]
        if len(alarm_idx) == 0:
            return float(len(ic_ooc))   # no false alarms observed
        gaps = np.diff(np.concatenate([[-1], alarm_idx]))
        return float(np.mean(gaps))

    @staticmethod
    def _compute_arl1(oc_ooc: np.ndarray) -> float:
        """Detection delay in chunks from start of out-of-control region."""
        if len(oc_ooc) == 0:
            return float('nan')
        idx = np.where(oc_ooc)[0]
        if len(idx) == 0:
            return float('nan')   # never detected
        return float(idx[0] + 1)

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    def get_bounds(self) -> Dict[str, Tuple[float, float]]:
        """Return {feature: (lcl, ucl)} for all fitted dimensions."""
        return {
            feat: self._states[feat].get_bounds()
            for feat in self.features
            if self._states[feat].ready
        }

    def get_gpd_params(self) -> Dict[str, dict]:
        """Return fitted GPD parameters per feature (for diagnostics)."""
        out = {}
        for feat in self.features:
            s = self._states[feat]
            out[feat] = dict(
                u_lower=s.u_lower,
                u_upper=s.u_upper,
                xi_lo=s.xi_lo, sigma_lo=s.sigma_lo,
                xi_hi=s.xi_hi, sigma_hi=s.sigma_hi,
                n_exc_lo=s.n_lo, n_exc_hi=s.n_hi,
                n_total=s.n_total,
                # zeta_u = P(X > u), the divisor in the return level. Reported
                # so a reader can check it against 1 - u_quantile.
                zeta_u_lo=s.n_lo / max(1, s.n_total),
                zeta_u_hi=s.n_hi / max(1, s.n_total),
                # True when that tail's limit came from the empirical fallback
                # rather than the GPD. A run with these set did not use EVT.
                fallback_lo=s.fallback_lo, fallback_hi=s.fallback_hi,
                lcl=s.lcl, ucl=s.ucl,
                ready=s.ready,
            )
        return out

    def is_ready(self) -> bool:
        """True once ALL features have fitted limits."""
        return all(s.ready for s in self._states.values())


# ---------------------------------------------------------------------------
# Quick smoke-test (run this file directly)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    rng = np.random.default_rng(42)
    D = 5
    feats = [f'sensor_{i}' for i in range(D)]
    CHUNK = 100

    chart = EVTControlChart(
        features=feats,
        alpha_sys=0.05,
        fwer_correction='bonferroni',
        warmup_chunks=50,
        chunk_size=CHUNK,
        min_fit_n=20,
        seed=42,
    )

    print("=== Warm-up (in-control, Normal) ===")
    for c in range(60):
        df = pd.DataFrame(rng.normal(0, 1, size=(CHUNK, D)), columns=feats)
        res = chart.update_chunk(df)
        if c == 49:
            print(f"  chunk {c+1}: limits set — ready={chart.is_ready()}")

    print("\nGPD params after warm-up:")
    for feat, p in chart.get_gpd_params().items():
        print(f"  {feat}: u_upper={p['u_upper']:.3f}  xi_hi={p['xi_hi']:.3f}"
              f"  sigma_hi={p['sigma_hi']:.3f}  ucl={p['ucl']:.3f}"
              f"  lcl={p['lcl']:.3f}  n_exc_hi={p['n_exc_hi']}")

    print("\n=== Out-of-control phase (mean shift +3σ) ===")
    n_detected = 0
    for c in range(30):
        df = pd.DataFrame(rng.normal(3, 1, size=(CHUNK, D)), columns=feats)
        res = chart.update_chunk(df)
        if res['is_ooc']:
            n_detected += 1
            if n_detected == 1:
                print(f"  First detection at OOC chunk {c+1}  (ARL1={c+1})")

    # Build a mock sample_df for metric computation
    ic_df = pd.DataFrame(rng.normal(0, 1, size=(60 * CHUNK, D)), columns=feats)
    ic_mask = np.array([True] * 50 + [False] * 10 + [False] * 30)

    metrics = chart.compute_spc_metrics(ic_df, in_control_mask=ic_mask)
    print("\n=== Metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
