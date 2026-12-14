"""Step 2: Run greedy and MILP sensor placement using cached S matrix.

Usage:
    cd wntr_sim
    python scripts/02_run_new_solvers.py [--config config.yaml] [--network path.inp]

Outputs:
    data/placements/good/k<k>/greedy.csv
    data/placements/good/k<k>/milp.csv
    results/coverage_curve_greedy.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from network import load_network, derive_k
from sensitivity import load_sensitivity_matrix
from threshold import load_threshold
from simulation import build_detectability_matrices, BIN_Q_REPRESENTATIVE
from simulation import resolve_bin_q
from placement_io import save_placement
from demand import load_demand_check
from optimisers.greedy import greedy_placement, greedy_coverage_sweep
from optimisers.milp import milp_placement

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("02_run_new_solvers")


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
    milp_time_limit = opt_cfg.get("milp_time_limit_sec", 300)
    placements_root = Path(cfg.get("placements", {}).get("root", "data/placements/good"))
    leak_bins = cfg.get("leak_bins", BIN_Q_REPRESENTATIVE)

    # Load cached data
    S = load_sensitivity_matrix(cache_dir / "S_matrix.csv")
    tau = load_threshold(cache_dir / f"tau_{active_window}.csv")
    unobservable = load_unobservable(cache_dir / "unobservable_nodes.txt")

    log.info("S matrix: %s  τ window: %s  unobservable: %d",
             S.shape, active_window, len(unobservable))

    # Derive k
    wn = load_network(inp_path)
    k_override = opt_cfg.get("k_override")
    k = derive_k(wn, k_override)
    log.info("k = %d", k)

    # Build detectability matrices
    A_dict = build_detectability_matrices(
        S, tau, unobservable, bin_q=leak_bins,
        representative_mode=representative_mode,
    )
    log.info(
        "Detectability matrices built: bins=%s  representative=%s  q=%s",
        list(A_dict.keys()), representative_mode,
        resolve_bin_q(leak_bins, representative_mode=representative_mode),
    )

    # --- 2.5 Greedy ---
    log.info("Running greedy placement (k=%d) ...", k)
    greedy_pl, greedy_gains = greedy_placement(
        A_dict, k, bin_weights=bin_weights, verbose=True,
    )
    save_placement(greedy_pl, "greedy", k, placements_root)

    # --- 2.6 MILP ---
    log.info("Running MILP placement (k=%d, limit=%ds) ...", k, milp_time_limit)
    milp_pl, milp_obj = milp_placement(
        A_dict, k, bin_weights=bin_weights,
        time_limit_sec=milp_time_limit, verbose=True,
    )
    save_placement(milp_pl, "milp", k, placements_root)

    # --- 2.7 Coverage curve ---
    log.info("Running coverage curve sweep (k_max=%d) ...", k * 3)
    sweep = greedy_coverage_sweep(A_dict, k_max=k * 3, bin_weights=bin_weights)
    sweep_df = pd.DataFrame(sweep)[["k", "weighted_tp_rate"]]
    curve_path = results_dir / "coverage_curve_greedy.csv"
    sweep_df.to_csv(curve_path, index=False)
    log.info("Coverage curve saved: %s", curve_path)

    log.info("New solvers complete.")
    log.info("  Greedy: %s", greedy_pl)
    log.info("  MILP:   %s (obj=%.4f)", milp_pl, milp_obj)


if __name__ == "__main__":
    main()
