"""Step 1: Build sensitivity matrix and threshold cache.

Usage:
    cd wntr_sim
    python scripts/01_build_cache.py [--config config.yaml] [--network path/to/net.inp]

Outputs:
    data/cache/S_matrix.csv
    data/cache/tau_mnf.csv
    data/cache/tau_peak.csv
    data/cache/unobservable_nodes.txt
    data/cache/demand_check.json
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import yaml

# Make src/ importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from network import load_network, derive_k, network_summary
from demand import (
    check_demand_patterns,
    inject_synthetic_diurnal,
    save_demand_check,
    validate_pressure_swing,
)
from sensitivity import build_sensitivity_matrix, save_sensitivity_matrix, load_sensitivity_matrix
from threshold import (
    compute_steady_state_threshold,
    compute_dynamic_threshold,
    save_threshold,
)
from simulation import find_unobservable_nodes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("01_build_cache")


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--network", default=None,
                        help="Override network.inp_path from config")
    args = parser.parse_args()

    # --- 1.1 Load config ---
    cfg = load_config(args.config)
    inp_path = args.network or cfg["network"]["inp_path"]
    inp_path = Path(inp_path)

    cache_dir = Path("data/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    force_rebuild = cfg.get("cache", {}).get("force_rebuild", False)

    sim_cfg = cfg.get("simulation", {})
    sigma_sensor = sim_cfg.get("sigma_sensor", {}).get(
        sim_cfg.get("active_sensor_tier", "utility_logger"), 0.20
    )
    threshold_mode = sim_cfg.get("threshold_mode", "residual_std")
    demand_cv = cfg.get("demand", {}).get("demand_cv", 0.15)
    time_windows = sim_cfg.get("time_windows", {"mnf": [7200, 14400], "peak": [25200, 32400]})

    # --- 1.2 Load network ---
    wn = load_network(inp_path)
    summary = network_summary(wn)
    log.info("Network summary: %s", summary)

    # --- 1.3 Derive k ---
    k_override = cfg.get("optimiser", {}).get("k_override")
    k = derive_k(wn, k_override)
    log.info("k = %d", k)

    junction_names = list(wn.junction_name_list)
    N = len(junction_names)

    # Sanity check C5
    assert k == math.floor(math.log(N)), \
        f"k consistency check failed: k={k}, floor(log({N}))={math.floor(math.log(N))}"

    # --- 1.4 Demand pattern check ---
    demand_check = check_demand_patterns(wn)
    save_demand_check(demand_check, cache_dir / "demand_check.json")

    has_real_patterns = demand_check["recommendation"] == "use_existing"

    if not has_real_patterns and cfg.get("demand", {}).get("synthetic_fallback", True):
        log.info("No real demand patterns — injecting synthetic diurnal")
        inject_synthetic_diurnal(wn)
        log.info("Synthetic diurnal injected — running 24h simulations for thresholds")
    else:
        log.info("Using existing demand patterns")

    # --- 1.5 S matrix ---
    s_path = cache_dir / "S_matrix.csv"
    if s_path.exists() and not force_rebuild:
        log.info("Loading cached S matrix from %s", s_path)
        S = load_sensitivity_matrix(s_path)
    else:
        log.info("Building S matrix (%d junctions × %d leak nodes) ...", N, N)
        import wntr as _wntr
        wn_ss = _wntr.network.WaterNetworkModel(str(inp_path))  # fresh steady-state copy
        S = build_sensitivity_matrix(wn_ss, junction_names)
        save_sensitivity_matrix(S, s_path)

    # Sanity checks
    # C1: diagonal dominance
    diag = np.diag(S.values)
    col_max = S.values.max(axis=0)
    with np.errstate(invalid="ignore"):
        dominance_rate = float((diag >= col_max * 0.5).mean())
    log.info("C1 diagonal dominance rate: %.1f%%", dominance_rate * 100)
    if dominance_rate <= 0.75:
        warnings.warn(
            f"S diagonal dominance {dominance_rate:.0%} < 75% — check leak model",
            stacklevel=1,
        )
        assert dominance_rate > 0.0, (
            f"C1 FAIL: S matrix diagonal dominance {dominance_rate:.0%} — "
            "all-zero S matrix or broken leak model"
        )

    # C2: no NaN
    assert not S.isnull().any().any(), "S matrix contains NaN values"
    log.info("C2: S matrix has no NaN values ✓")

    # --- 1.6 Thresholds ---
    for window_name, window_s in time_windows.items():
        tau_path = cache_dir / f"tau_{window_name}.csv"
        if tau_path.exists() and not force_rebuild:
            log.info("Cached τ_%s found, skipping", window_name)
            continue

        if has_real_patterns or (not has_real_patterns and wn.options.time.duration > 0):
            tau = compute_dynamic_threshold(
                wn, junction_names, sigma_sensor,
                demand_cv=demand_cv,
                time_window_s=tuple(window_s),
                mode=threshold_mode,
            )
        else:
            tau = compute_steady_state_threshold(junction_names, sigma_sensor)

        # C3: τ ≥ σ_sensor
        assert (tau >= sigma_sensor - 1e-9).all(), \
            f"τ violation: some values below σ_sensor={sigma_sensor}"
        log.info("C3: τ ≥ σ_sensor everywhere ✓")

        save_threshold(tau, tau_path)

    # --- 1.7 Unobservable nodes ---
    unobs_nodes = find_unobservable_nodes(S)
    unobs_path = cache_dir / "unobservable_nodes.txt"
    unobs_path.write_text("\n".join(unobs_nodes), encoding="utf-8")
    log.info("Unobservable nodes: %d / %d → %s", len(unobs_nodes), N, unobs_path)

    # --- 1.8 Pressure swing check (C4) ---
    if has_real_patterns or wn.options.time.duration > 0:
        import wntr as _wntr
        wn_check = _wntr.network.WaterNetworkModel(str(inp_path))
        if not has_real_patterns:
            inject_synthetic_diurnal(wn_check)
        wn_check.options.time.duration = 86400
        wn_check.options.time.hydraulic_timestep = 3600
        wn_check.options.time.report_timestep = 3600
        _sim = _wntr.sim.EpanetSimulator(wn_check)
        _res = _sim.run_sim(file_prefix="wntr_tmp_c4")
        p_all = _res.node["pressure"][junction_names]
        validate_pressure_swing(p_all, min_swing_m=0.5)

    log.info("Cache build complete. Output in %s/", cache_dir)
    log.info("Summary: N=%d  k=%d  unobservable=%d", N, k, len(unobs_nodes))


if __name__ == "__main__":
    main()
