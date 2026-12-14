"""Comparison tables and figures for placement evaluation results."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simulation import PlacementEvalResult

log = logging.getLogger(__name__)

BINS_ORDERED = ["tiny", "small", "medium", "large"]


def results_to_dataframe(
    results: list[PlacementEvalResult],
    bin_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Convert list of PlacementEvalResult to a tidy long-format DataFrame."""
    if bin_weights is None:
        bin_weights = {"tiny": 3.0, "small": 2.0, "medium": 1.0, "large": 0.5}

    rows = []
    for r in results:
        base = {
            "source": r.source,
            "k": r.k,
            "k_mismatch": r.k_mismatch,
            "n_sensors": r.n_sensors,
            "n_junctions": r.n_junctions,
            "n_unobservable": r.n_unobservable,
            "n_invalid_sensors": r.n_invalid_sensors,
            "valid": r.n_invalid_sensors == 0,
            "weighted_tp_rate": r.weighted_tp_rate,
        }
        for b in BINS_ORDERED:
            base[f"tp_{b}"] = r.tp_by_bin.get(b, 0)
            base[f"fn_{b}"] = r.fn_by_bin.get(b, 0)
            base[f"tp_rate_{b}"] = r.tp_rate_by_bin.get(b, 0.0)
        rows.append(base)

    return pd.DataFrame(rows)


def make_tp_rate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table: source × bin → tp_rate."""
    cols = {b: f"tp_rate_{b}" for b in BINS_ORDERED}
    tbl = df[["source"] + list(cols.values()) + ["weighted_tp_rate"]].copy()
    tbl = tbl.rename(columns={v: b for b, v in cols.items()})
    tbl = tbl.rename(columns={"weighted_tp_rate": "weighted"})
    return tbl.sort_values("weighted", ascending=False).reset_index(drop=True)


def make_fn_rate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table: source × bin → fn_rate (= 1 − tp_rate per bin)."""
    tbl = df[["source"]].copy()
    for b in BINS_ORDERED:
        tbl[b] = 1.0 - df[f"tp_rate_{b}"]
    tbl["weighted_fn_rate"] = 1.0 - df["weighted_tp_rate"]
    return tbl.sort_values("weighted_fn_rate").reset_index(drop=True)


def plot_tp_by_bin(
    df: pd.DataFrame,
    out_path: Path,
    title: str = "TP Rate by Leak Size Bin",
) -> None:
    """Grouped bar chart: bin × source."""
    main_df = df[df["valid"] & ~df["k_mismatch"]].copy()
    if main_df.empty:
        main_df = df.copy()

    sources = main_df["source"].tolist()
    x = np.arange(len(BINS_ORDERED))
    width = 0.8 / max(len(sources), 1)

    fig, ax = plt.subplots(figsize=(max(10, len(sources) * 1.5), 6))
    for i, source in enumerate(sources):
        row = main_df[main_df["source"] == source].iloc[0]
        vals = [row.get(f"tp_rate_{b}", 0.0) for b in BINS_ORDERED]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width=width * 0.9,
               label=source, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([b.capitalize() for b in BINS_ORDERED])
    ax.set_xlabel("Leak Size Bin")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved figure: %s", out_path)


def plot_tp_fn_scatter(
    df: pd.DataFrame,
    out_path: Path,
    title: str = "Weighted TP vs FN Rate",
) -> None:
    """Scatter: weighted_tp_rate vs (1 - weighted_tp_rate), labelled by source."""
    main_df = df[df["valid"] & ~df["k_mismatch"]].copy()
    if main_df.empty:
        main_df = df.copy()

    fig, ax = plt.subplots(figsize=(8, 6))
    for _, row in main_df.iterrows():
        tp = row["weighted_tp_rate"]
        fn = 1.0 - tp
        ax.scatter(fn, tp, s=80, zorder=5)
        ax.annotate(row["source"], (fn, tp), textcoords="offset points",
                    xytext=(5, 3), fontsize=8)

    ax.set_xlabel("Weighted FN Rate")
    ax.set_ylabel("Weighted TP Rate")
    ax.set_title(title)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.plot([0, 1], [1, 0], "k--", alpha=0.3, linewidth=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved figure: %s", out_path)


def plot_coverage_curve(
    coverage_csv: Path,
    out_path: Path,
    derived_k: int,
    title: str = "Greedy Coverage Curve",
) -> None:
    """Line plot: k → weighted TP rate from coverage curve CSV."""
    if not coverage_csv.exists():
        log.warning("Coverage curve CSV not found: %s", coverage_csv)
        return

    df = pd.read_csv(coverage_csv)
    if "k" not in df.columns or "weighted_tp_rate" not in df.columns:
        log.warning("Coverage curve CSV missing expected columns")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df["k"], df["weighted_tp_rate"], "b-o", markersize=4)
    ax.axvline(x=derived_k, color="red", linestyle="--", label=f"k={derived_k}")
    ax.set_xlabel("Sensor Budget k")
    ax.set_ylabel("Weighted TP Rate")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved figure: %s", out_path)
