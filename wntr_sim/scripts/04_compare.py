"""Step 4: Generate comparison tables and figures.

Usage:
    cd wntr_sim
    python scripts/04_compare.py [--config config.yaml] [--network path.inp]

Outputs:
    results/tables/tp_rate_table.csv
    results/tables/fn_rate_table.csv
    results/figures/fig1_coverage_curve.png
    results/figures/fig2_tp_by_bin.png
    results/figures/fig3_tp_fn_scatter.png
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
from compare import (
    make_tp_rate_table,
    make_fn_rate_table,
    plot_tp_by_bin,
    plot_tp_fn_scatter,
    plot_coverage_curve,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("04_compare")


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--network", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    inp_path = args.network or cfg["network"]["inp_path"]

    results_dir = Path("results")
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / "metrics_all.csv"
    if not metrics_path.exists():
        log.error("metrics_all.csv not found. Run 03_run_simulation.py first.")
        return

    df = pd.read_csv(metrics_path)
    log.info("Loaded metrics: %d rows from %s", len(df), metrics_path)

    # Split main vs flagged
    main_df = df[df["valid"] & ~df["k_mismatch"]]
    flag_df = df[~df["valid"] | df["k_mismatch"]]
    log.info("Main placements (valid, k-matched): %d  Flagged: %d",
             len(main_df), len(flag_df))

    if main_df.empty:
        log.warning("No valid k-matched placements — using all placements for tables")
        main_df = df

    # Derive k
    wn = load_network(inp_path)
    k_override = cfg.get("optimiser", {}).get("k_override")
    k = derive_k(wn, k_override)

    # --- TABLE 1: TP rate ---
    tp_table = make_tp_rate_table(main_df)
    tp_path = tables_dir / "tp_rate_table.csv"
    tp_table.to_csv(tp_path, index=False)
    log.info("TABLE 1 (TP rate):\n%s", tp_table.to_string(index=False))
    log.info("Saved: %s", tp_path)

    # --- TABLE 2: FN breakdown ---
    fn_table = make_fn_rate_table(main_df)
    fn_path = tables_dir / "fn_rate_table.csv"
    fn_table.to_csv(fn_path, index=False)
    log.info("TABLE 2 (FN rate):\n%s", fn_table.to_string(index=False))
    log.info("Saved: %s", fn_path)

    # --- TABLE 3: Structural coverage (per-bin, per plan section 4.4) ---
    n_unobs = int(main_df["n_unobservable"].iloc[0]) if not main_df.empty else 0
    n_junc = int(main_df["n_junctions"].iloc[0]) if not main_df.empty else 0
    n_observable = n_junc - n_unobs
    from compare import BINS_ORDERED
    struct_rows = [{
        "bin": "(all)",
        "n_junctions": n_junc,
        "n_unobservable": n_unobs,
        "n_observable": n_observable,
        "fraction_unobservable": round(n_unobs / n_junc, 4) if n_junc > 0 else 0.0,
        "mean_tp_rate_across_placements": float("nan"),
    }]
    for b in BINS_ORDERED:
        tp_col = f"tp_rate_{b}"
        avg_tp = float(main_df[tp_col].mean()) if tp_col in main_df.columns else float("nan")
        struct_rows.append({
            "bin": b,
            "n_junctions": n_junc,
            "n_unobservable": n_unobs,
            "n_observable": n_observable,
            "fraction_unobservable": round(n_unobs / n_junc, 4) if n_junc > 0 else 0.0,
            "mean_tp_rate_across_placements": round(avg_tp, 4),
        })
    struct_table = pd.DataFrame(struct_rows)
    struct_path = tables_dir / "structural_coverage.csv"
    struct_table.to_csv(struct_path, index=False)
    log.info("TABLE 3 (structural per-bin):\n%s", struct_table.to_string(index=False))
    log.info("Saved: %s", struct_path)

    # --- FIGURE 1: Coverage curve ---
    plot_coverage_curve(
        coverage_csv=results_dir / "coverage_curve_greedy.csv",
        out_path=figures_dir / "fig1_coverage_curve.png",
        derived_k=k,
        title=f"Greedy Coverage Curve (k={k})",
    )

    # --- FIGURE 2: TP by bin ---
    net_name = Path(inp_path).stem
    plot_tp_by_bin(
        main_df,
        out_path=figures_dir / "fig2_tp_by_bin.png",
        title=f"TP Rate by Leak Bin — {net_name}",
    )

    # --- FIGURE 3: Scatter ---
    plot_tp_fn_scatter(
        main_df,
        out_path=figures_dir / "fig3_tp_fn_scatter.png",
        title=f"Weighted TP vs FN — {net_name}",
    )

    if not flag_df.empty:
        log.info("Flagged placements (k_mismatch or invalid nodes):")
        for _, row in flag_df.iterrows():
            log.info("  %-20s k=%d  mismatch=%s  valid=%s",
                     row["source"], row["k"], row["k_mismatch"], row["valid"])

    log.info("Compare complete. Tables in %s/  Figures in %s/", tables_dir, figures_dir)


if __name__ == "__main__":
    main()
