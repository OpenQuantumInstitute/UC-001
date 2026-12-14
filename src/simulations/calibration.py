"""Detection-threshold calibration from the no-leak null distribution.

The defaults use 200 simulations and configurable per-hour demand noise
to estimate a high percentile of the no-leak response.

The calibration loop reuses the same network in place, just like the main
campaign loop, so the cost is the same as ``n_sims`` no-leak simulations.

Output
------
A dict with:

- ``threshold``: the chosen percentile.
- ``threshold_ci_low``, ``threshold_ci_high``: 95 % bootstrap CI bounds.
- ``noise_drops``: the per-simulation maxima used to build the null
  distribution (handy for plotting).
- ``n_attempted``: total simulations attempted.
- ``n_sims``: simulations that produced a finite max-drop.
- ``n_nan``: simulations that returned NaN (typically WNTRSimulator
  non-convergence on hydraulically tight networks under aggressive
  demand noise).
- ``n_exception``: simulations that raised an exception.

A NaN-filtered ``n_sims`` is used for the percentile and bootstrap CI
so that a single non-converged simulation cannot poison the threshold.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
import wntr

from simulations.config import CampaignConfig
from simulations.noise import (
    apply_demand_noise,
    clear_noisy_patterns,
    restore_base_demand,
)
from simulations.run_campaign import BaselineResult, _make_simulator
from simulations.wn_setup import reset_initial_state

logger = logging.getLogger(__name__)


def calibrate_threshold(
    wn: wntr.network.WaterNetworkModel,
    cfg: CampaignConfig,
    baseline: BaselineResult,
    base_pattern_values: np.ndarray,
) -> Dict[str, object]:
    """Estimate ``DETECTION_THRESHOLD`` and a bootstrap CI around it."""
    ccfg = cfg.calibration
    if not ccfg.enabled:
        logger.info("Threshold calibration disabled by config.")
        return {"enabled": False}

    if not cfg.noise.enabled:
        raise ValueError(
            "Threshold calibration requires noise.enabled=True (otherwise the "
            "null distribution is degenerate)."
        )

    base_values = _snapshot_base_values(wn)
    original_pattern_per_junction = _snapshot_pattern_assignment(wn)
    rng = np.random.default_rng(cfg.random_seed + 99)
    sensors = baseline.sensor_labels

    # Calibration MUST use the same engine as the leak loop -- the
    # threshold is a percentile of (baseline - noisy) drops, and that
    # subtraction is only meaningful if both halves come from the same
    # physical model. For engine='both' we fall back to DDA (same choice
    # as run_baseline) so that the calibration and the baseline stay
    # consistent.
    calib_engine = cfg.engine.engine if cfg.engine.engine != "both" else "dda"

    drops: List[float] = []
    n_exception = 0  # sim raised
    n_nan = 0  # sim returned but max-drop is NaN (non-converged junctions)
    n_ok = 0  # finite max-drop recorded
    logger.info(
        "Calibration: %d no-leak noisy simulations (engine=%s, sigma=%.3f, mode=%s)",
        ccfg.n_sims, calib_engine, cfg.noise.sigma, cfg.noise.mode,
    )

    for i in range(ccfg.n_sims):
        rep_rng = np.random.default_rng(rng.integers(0, 2**31 - 1))
        prefix = apply_demand_noise(
            wn=wn,
            ncfg=cfg.noise,
            base_pattern=base_pattern_values,
            base_values=base_values,
            rng=rep_rng,
            pattern_name_prefix=f"calib_{i}",
        )
        try:
            sim = _make_simulator(wn, engine=calib_engine, engine_cfg=cfg.engine)
            pressure = sim.run_sim().node["pressure"]
            diff = baseline.pressure[sensors] - pressure[sensors]
            max_drop = float(np.nanmax(diff.values))
            if np.isnan(max_drop):
                n_nan += 1
                if n_nan <= 3:  # avoid log spam
                    nan_sensors = (
                        diff.columns[diff.isna().any(axis=0)].tolist()[:5]
                    )
                    logger.warning(
                        "Calibration sim %d returned NaN drops "
                        "(first NaN sensors: %s)", i, nan_sensors,
                    )
            else:
                drops.append(max_drop)
                n_ok += 1
        except Exception as exc:  # noqa: BLE001
            n_exception += 1
            logger.warning("Calibration sim %d failed: %s", i, exc)
        finally:
            # Restore pattern names BEFORE removing the noisy patterns so
            # the network is never in a referentially inconsistent state.
            if prefix:
                _restore_pattern_assignment(wn, original_pattern_per_junction)
                clear_noisy_patterns(wn, prefix)
            if cfg.noise.mode == "per_sim":
                restore_base_demand(wn, base_values)
            reset_initial_state(wn)

        if (i + 1) % max(ccfg.n_sims // 10, 1) == 0:
            logger.info(
                "  calibration %d/%d (ok=%d, nan=%d, err=%d)",
                i + 1, ccfg.n_sims, n_ok, n_nan, n_exception,
            )

    logger.info(
        "Calibration summary: %d/%d OK, %d NaN-dropped, %d exceptions",
        n_ok, ccfg.n_sims, n_nan, n_exception,
    )
    if not drops:
        raise RuntimeError(
            f"Calibration produced no finite samples "
            f"({n_nan} NaN, {n_exception} exceptions out of {ccfg.n_sims}). "
            "On hydraulically stressed networks under PDA, demand noise "
            "can push the solver into non-convergence. Remediations: "
            "(a) reduce noise.sigma, (b) raise noise.min_factor and/or "
            "add an upper cap on the multiplier, (c) widen the PDA "
            "throttling band by lowering engine.pda_required_pressure_m."
        )
    if n_ok < ccfg.n_sims * 0.8:
        logger.warning(
            "Only %d/%d calibration sims succeeded (%.0f%%). The P%.1f "
            "estimate is based on a heavily-attrited sample; treat the "
            "threshold as a lower bound.",
            n_ok, ccfg.n_sims, 100.0 * n_ok / ccfg.n_sims, ccfg.percentile,
        )

    arr = np.asarray(drops, dtype=float)
    # nanpercentile is defensive: drops is already NaN-filtered, but
    # this guarantees the percentile is never NaN due to numerical
    # quirks in scipy/numpy boundary handling.
    threshold = float(np.nanpercentile(arr, ccfg.percentile))

    ci_low, ci_high = (np.nan, np.nan)
    if ccfg.bootstrap_iters > 0:
        bs_rng = np.random.default_rng(cfg.random_seed + 1234)
        bs_vals = np.empty(ccfg.bootstrap_iters, dtype=float)
        n = len(arr)
        for b in range(ccfg.bootstrap_iters):
            sample = bs_rng.choice(arr, size=n, replace=True)
            bs_vals[b] = np.nanpercentile(sample, ccfg.percentile)
        ci_low = float(np.nanpercentile(bs_vals, 2.5))
        ci_high = float(np.nanpercentile(bs_vals, 97.5))

    logger.info(
        "DETECTION_THRESHOLD = %.4f m (P%.1f over %d sims, 95%% CI [%.4f, %.4f])",
        threshold, ccfg.percentile, len(arr), ci_low, ci_high,
    )

    return {
        "enabled": True,
        "threshold": threshold,
        "threshold_ci_low": ci_low,
        "threshold_ci_high": ci_high,
        "percentile": ccfg.percentile,
        "n_sims": len(arr),
        "n_nan": n_nan,
        "n_exception": n_exception,
        "n_attempted": ccfg.n_sims,
        "noise_drops": arr.tolist(),
    }


# ---------------------------------------------------------------------------
# Internal snapshots/restorers (deliberately duplicated from run_campaign so
# this module is not coupled to private symbols there)
# ---------------------------------------------------------------------------

def _snapshot_base_values(wn: wntr.network.WaterNetworkModel) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for jname, junction in wn.junctions():
        if junction.demand_timeseries_list:
            out[jname] = float(junction.demand_timeseries_list[0].base_value)
    return out


def _snapshot_pattern_assignment(wn: wntr.network.WaterNetworkModel):
    out: Dict[str, list] = {}
    for jname, junction in wn.junctions():
        out[jname] = [ts.pattern_name for ts in junction.demand_timeseries_list]
    return out


def _restore_pattern_assignment(wn, snapshot) -> None:
    for jname, junction in wn.junctions():
        names = snapshot.get(jname, [])
        for ts, name in zip(junction.demand_timeseries_list, names):
            ts.pattern_name = name
