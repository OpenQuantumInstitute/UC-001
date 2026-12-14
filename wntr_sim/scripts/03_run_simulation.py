"""Step 3: Evaluate all placements (new + legacy) using the S matrix.

Usage:
    cd wntr_sim
    python scripts/03_run_simulation.py [--config config.yaml] [--network path.inp]

Output:
    results/metrics_all.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from network import load_network, derive_k
from sensitivity import load_sensitivity_matrix
from threshold import load_threshold
from simulation import (
    build_detectability_matrices,
    evaluate_placement,
    find_unobservable_nodes,
    BIN_Q_REPRESENTATIVE,
)
from placement_io import load_all_placements, validate_placement
from compare import results_to_dataframe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("03_run_simulation")


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_unobservable(path: Path) -> list[str]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    return [l for l in text.splitlines() if l] if text else []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--network", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    inp_path = args.network or cfg["network"]["inp_path"]

    cache_dir = Path("data/cache")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    sim_cfg = cfg.get("simulation", {})
    active_window = sim_cfg.get("active_time_window", "mnf")
    representative_mode = sim_cfg.get("bin_representative", "upper")
    opt_cfg = cfg.get("optimiser", {})
    bin_weights = opt_cfg.get("bin_weights", {"tiny": 3.0, "small": 2.0, "medium": 1.0, "large": 0.5})
    placements_root = Path(cfg.get("placements", {}).get("root", "data/placements/good"))
    leak_bins = cfg.get("leak_bins", BIN_Q_REPRESENTATIVE)

    # Load cached data
    S = load_sensitivity_matrix(cache_dir / "S_matrix.csv")
    tau = load_threshold(cache_dir / f"tau_{active_window}.csv")
    unobservable = load_unobservable(cache_dir / "unobservable_nodes.txt")

    # Load demand check for metadata annotation
    demand_check_path = cache_dir / "demand_check.json"
    demand_real = True
    if demand_check_path.exists():
        dc = json.loads(demand_check_path.read_text(encoding="utf-8"))
        demand_real = dc.get("recommendation") == "use_existing"

    # Derive k
    wn = load_network(inp_path)
    k_override = opt_cfg.get("k_override")
    k = derive_k(wn, k_override)
    log.info("k = %d", k)

    # Build detectability matrices
    A_dict = build_detectability_matrices(
        S, tau, unobservable,
        bin_q=leak_bins,
        representative_mode=representative_mode,
    )

    # Load all placements
    placements = load_all_placements(placements_root, derived_k=k)
    if not placements:
        log.warning("No placements found in %s. Run 02_run_new_solvers.py first.", placements_root)
        return

    log.info("Evaluating %d placements ...", len(placements))

    eval_results = []
    for p in placements:
        validate_placement(p, wn)
        r = evaluate_placement(
            p, S, tau, unobservable,
            bin_q=leak_bins,
            bin_weights=bin_weights,
            derived_k=k,
            representative_mode=representative_mode,
        )
        log.info(
            "  %-20s k=%d  mismatch=%s  valid=%s  weighted_tp=%.3f",
            r.source, r.k, r.k_mismatch, p.get("valid"), r.weighted_tp_rate,
        )
        eval_results.append(r)

    df = results_to_dataframe(eval_results, bin_weights=bin_weights)
    # Annotate metadata
    df["time_window"] = active_window
    df["sigma_tier"] = sim_cfg.get("active_sensor_tier", "utility_logger")
    df["demand_real"] = demand_real

    out_path = results_dir / "metrics_all.csv"
    df.to_csv(out_path, index=False)
    log.info("Saved: %s  (%d rows)", out_path, len(df))

    # Print pivot: source × bin → tp_rate
    from compare import make_tp_rate_table
    table = make_tp_rate_table(df)
    log.info("\nTP Rate table:\n%s", table.to_string(index=False))


if __name__ == "__main__":
    main()
