"""Sensitivity matrix S[sensor, leak_node] in mH₂O per unit demand added.

Strategy: steady-state (duration=0) EPANET runs.
  - Run baseline once → P_base
  - For each leak junction j: add 0.001 m³/s (= 1 L/s) demand to j,
    run EPANET, record P_j, remove the added demand.
  - S[i, j] = max(0, P_base[i] - P_j[i])
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import wntr

log = logging.getLogger(__name__)

UNIT_LEAK_M3S = 0.001   # 1 L/s unit leak
LEAK_DEMAND_CATEGORY = "_leak_probe_"


def _run_steady_state(wn: wntr.network.WaterNetworkModel) -> pd.Series:
    """Run single-timestep EPANET sim and return pressure Series indexed by node name."""
    wn.options.time.duration = 0
    sim = wntr.sim.EpanetSimulator(wn)
    res = sim.run_sim(file_prefix="wntr_tmp")
    # Shape (1, N_nodes); iloc[0] is the single timestep row
    return res.node["pressure"].iloc[0]


def build_sensitivity_matrix(
    wn: wntr.network.WaterNetworkModel,
    junction_names: list[str] | None = None,
) -> pd.DataFrame:
    """Build S[sensor_node, leak_node] in mH₂O.

    Args:
        wn: Loaded WaterNetworkModel. Modified temporarily during computation but
            restored to original state before returning.
        junction_names: Ordered list of junctions to use as both sensors and
            leak candidates. Defaults to wn.junction_name_list.

    Returns:
        DataFrame(index=junction_names, columns=junction_names), dtype float64.
        S[i, j] = pressure drop (mH₂O) at sensor i for a 1 L/s leak at j.
    """
    if junction_names is None:
        junction_names = list(wn.junction_name_list)

    n = len(junction_names)
    log.info("Building S matrix: %d × %d  (%d EPANET runs)", n, n, n + 1)

    # Backup and set steady-state options
    orig_duration = wn.options.time.duration
    wn.options.time.duration = 0

    # Baseline
    t0 = time.perf_counter()
    p_base = _run_steady_state(wn)
    log.debug("Baseline run: %.2fs", time.perf_counter() - t0)

    data = np.zeros((n, n), dtype=np.float64)

    for col_idx, leak_node in enumerate(junction_names):
        j = wn.get_node(leak_node)
        n_before = len(j.demand_timeseries_list)
        # Add probe demand (WNTR 1.4 positional: base, pattern_name, category)
        j.add_demand(UNIT_LEAK_M3S, None, LEAK_DEMAND_CATEGORY)
        p_leak = _run_steady_state(wn)
        # Remove the added demand (last entry added)
        dtl = j.demand_timeseries_list
        if len(dtl) > n_before:
            del dtl[len(dtl) - 1]

        # ΔP at each sensor (clamped to ≥ 0)
        for row_idx, sensor_node in enumerate(junction_names):
            dp = float(p_base.get(sensor_node, np.nan)) - float(p_leak.get(sensor_node, np.nan))
            data[row_idx, col_idx] = max(0.0, dp)

        if (col_idx + 1) % 20 == 0 or col_idx == n - 1:
            log.info("  S matrix: %d/%d leak nodes done  (%.1fs elapsed)",
                     col_idx + 1, n, time.perf_counter() - t0)

    wn.options.time.duration = orig_duration  # restore

    # Use string labels consistently so index/column alignment works across CSV round-trips
    str_names = [str(n) for n in junction_names]
    S = pd.DataFrame(data, index=str_names, columns=str_names)
    log.info("S matrix complete. Range: [%.4f, %.4f] mH₂O",
             float(S.values.min()), float(S.values.max()))
    return S


def save_sensitivity_matrix(S: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    S.to_csv(path)
    log.info("Saved S matrix (%s) → %s", S.shape, path)


def load_sensitivity_matrix(path: Path) -> pd.DataFrame:
    S = pd.read_csv(path, index_col=0)
    # Ensure index and columns are strings (node names may be read as int by pandas)
    S.index = S.index.astype(str)
    S.columns = S.columns.astype(str)
    log.info("Loaded S matrix (%s) from %s", S.shape, path)
    return S
