"""Effective detection threshold τ(i) computation.

τ(i) = max(σ_sensor, σ_demand(i))

For steady-state networks (no patterns):
    σ_demand(i) = 0  →  τ(i) = σ_sensor everywhere

For time-varying (24h sim):
    Run full 24h baseline, extract the requested time window.
    σ_demand(i, window) = demand_cv * mean(P_baseline[i, window_timesteps])
    τ(i) = max(σ_sensor, σ_demand(i))
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import wntr

log = logging.getLogger(__name__)


def _run_24h(wn: wntr.network.WaterNetworkModel) -> pd.DataFrame:
    """Run 24h EPANET sim and return pressure DataFrame (timesteps × nodes)."""
    wn.options.time.duration = 86400
    wn.options.time.hydraulic_timestep = 3600
    wn.options.time.report_timestep = 3600
    sim = wntr.sim.EpanetSimulator(wn)
    res = sim.run_sim(file_prefix="wntr_tmp_24h")
    return res.node["pressure"]   # pd.DataFrame


def compute_steady_state_threshold(
    junction_names: list[str],
    sigma_sensor: float,
) -> pd.Series:
    """Flat threshold τ(i) = σ_sensor for all junctions (no demand variability)."""
    tau = pd.Series(sigma_sensor, index=junction_names, name="tau")
    log.info("Steady-state threshold: τ = %.4f mH₂O for all %d junctions",
             sigma_sensor, len(junction_names))
    return tau


def compute_dynamic_threshold(
    wn: wntr.network.WaterNetworkModel,
    junction_names: list[str],
    sigma_sensor: float,
    demand_cv: float = 0.15,
    time_window_s: tuple[int, int] = (7200, 14400),   # MNF: 02-04h
    mode: str = "residual_std",
) -> pd.Series:
    """Compute dynamic τ(i) from leak-free baseline variability.

    Modes:
      - residual_std: standard deviation after removing network-wide mean
      - window_std:   raw pressure standard deviation in the time window
      - cv_mean:      demand_cv * mean pressure (legacy fallback)
    """
    log.info("Running 24h baseline for threshold computation ...")
    p_24h = _run_24h(wn)

    # Convert time window from seconds to DataFrame row indices
    # Rows in WNTR output are at report_timestep intervals
    report_ts = wn.options.time.report_timestep or 3600
    t_start_idx = int(time_window_s[0] // report_ts)
    t_end_idx = int(time_window_s[1] // report_ts)

    # Clamp to available rows (some sims report n+1 rows including t=0)
    t_start_idx = max(0, t_start_idx)
    t_end_idx = min(len(p_24h) - 1, t_end_idx)

    window_rows = p_24h.iloc[t_start_idx : t_end_idx + 1]
    log.info("  Time window rows [%d:%d] (%.0f – %.0f s)",
             t_start_idx, t_end_idx, time_window_s[0], time_window_s[1])

    if window_rows.empty:
        log.warning("Time window produced empty slice — falling back to full 24h mean")
        window_rows = p_24h

    # Restrict to junctions only
    available_cols = [c for c in junction_names if c in window_rows.columns]
    window = window_rows[available_cols]

    if len(window) > 1:
        if mode == "residual_std":
            # Remove common-mode system pressure drift so τ reflects local
            # variability/noise rather than the absolute hydraulic level.
            residual = window.sub(window.mean(axis=1), axis=0)
            sigma_demand = residual.std(axis=0).reindex(junction_names).fillna(0.0)
        elif mode == "window_std":
            sigma_demand = window.std(axis=0).reindex(junction_names).fillna(0.0)
        elif mode == "cv_mean":
            mean_p = window.mean(axis=0).reindex(junction_names)
            sigma_demand = demand_cv * mean_p.fillna(0.0)
        else:
            raise ValueError(
                f"Unknown threshold mode={mode!r}; "
                "use one of {'residual_std', 'window_std', 'cv_mean'}."
            )
    else:
        mean_p = window.mean(axis=0).reindex(junction_names)
        sigma_demand = demand_cv * mean_p.fillna(0.0)
    tau = np.maximum(sigma_sensor, sigma_demand.values)
    result = pd.Series(tau, index=junction_names, name="tau")

    log.info(
        "Dynamic threshold (%s): σ_sensor=%.3f  σ_demand=[%.3f, %.3f]  τ=[%.3f, %.3f]",
        mode,
        sigma_sensor, float(sigma_demand.min()), float(sigma_demand.max()),
        float(result.min()), float(result.max()),
    )
    return result


def save_threshold(tau: pd.Series, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tau.to_csv(path, header=True)
    log.info("Saved τ (%d junctions) → %s", len(tau), path)


def load_threshold(path: Path) -> pd.Series:
    df = pd.read_csv(path, index_col=0)
    tau = df.iloc[:, 0]
    tau.name = "tau"
    tau.index = tau.index.astype(str)
    log.info("Loaded τ (%d junctions) from %s", len(tau), path)
    return tau
