"""Step 5: Network scenario plots for every (placement × leak-size-bin) combination.

For each placement × bin this produces:
  - A network map coloured by leak-node detection outcome:
      GREEN  circle  = TP leak node (detected by ≥1 sensor in this placement)
      RED    circle  = FN leak node (not detected)
      GREY   circle  = unobservable node
      BLUE   star    = sensor node that detects ≥1 leak
      CYAN   star    = sensor node that detects 0 leaks (blind sensor)
      PURPLE diamond = source / reservoir
  - A 1×4 summary strip per placement (all bins side-by-side)
  - A signal heatmap per placement: S[sensor, leak] scaled to bin q

Usage:
    cd wntr_sim
    python scripts/05_plot_scenarios.py [--config config.yaml] [--network path.inp]

Outputs:
    results/figures/scenarios/<source>/bin_<bin>.png
    results/figures/scenarios/<source>/summary_4bins.png
    results/figures/scenarios/<source>/heatmap_<bin>.png
    results/figures/scenarios/overview_grid.png
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wntr
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from network import load_network, derive_k
from sensitivity import load_sensitivity_matrix
from threshold import load_threshold
from simulation import (
    build_detectability_matrices,
    find_unobservable_nodes,
    BIN_Q_REPRESENTATIVE,
    UNIT_LEAK_M3S,
    resolve_bin_q,
)
from placement_io import load_all_placements

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("05_plot_scenarios")

# ── colours ──────────────────────────────────────────────────────────────────
C_TP          = "#27ae60"   # detected leak node
C_FN          = "#e74c3c"   # undetected leak node
C_UNOBS       = "#bdc3c7"   # unobservable junction
C_PLAIN       = "#95a5a6"   # ordinary junction (not in scenario)
C_SENSOR_HOT  = "#2980b9"   # sensor detects ≥1 leak
C_SENSOR_COLD = "#85c1e9"   # sensor detects 0 leaks
C_SOURCE      = "#8e44ad"   # reservoir / tank
C_PIPE        = "#7f8c8d"   # pipe edge

BIN_LABELS = {
    "tiny":   "Tiny (<0.2 L/s)",
    "small":  "Small (0.2–1 L/s)",
    "medium": "Medium (1–5 L/s)",
    "large":  "Large (5–50 L/s)",
}
BINS_ORDERED = ["tiny", "small", "medium", "large"]


# ── helpers ───────────────────────────────────────────────────────────────────

def _node_positions(wn: wntr.network.WaterNetworkModel) -> dict[str, tuple[float, float]]:
    """Return {node_name: (x, y)} for all nodes."""
    pos = {}
    for name in wn.node_name_list:
        c = wn.get_node(name).coordinates
        pos[name] = (float(c[0]), float(c[1]))
    return pos


def _pipe_segments(
    wn: wntr.network.WaterNetworkModel,
    pos: dict[str, tuple[float, float]],
) -> list[tuple[tuple, tuple]]:
    """Return list of ((x0,y0),(x1,y1)) for every pipe/valve/pump link."""
    segs = []
    for lname in wn.link_name_list:
        link = wn.get_link(lname)
        u = link.start_node_name
        v = link.end_node_name
        if u in pos and v in pos:
            segs.append((pos[u], pos[v]))
    return segs


def _draw_pipes(ax, segs, lw=0.8, alpha=0.45, color=C_PIPE):
    for (x0, y0), (x1, y1) in segs:
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=alpha, zorder=1)


def _legend_handles(bin_label: str) -> list:
    return [
        mpatches.Patch(color=C_TP,          label="TP – detected leak"),
        mpatches.Patch(color=C_FN,          label="FN – missed leak"),
        mpatches.Patch(color=C_UNOBS,       label="Unobservable"),
        mpatches.Patch(color=C_PLAIN,       label="Non-leak junction"),
        mpatches.Patch(color=C_SENSOR_HOT,  label="Sensor (active)"),
        mpatches.Patch(color=C_SENSOR_COLD, label="Sensor (blind)"),
        mpatches.Patch(color=C_SOURCE,      label="Reservoir/tank"),
        mpatches.Patch(color="none",        label=f"Bin: {bin_label}"),
    ]


# ── per-bin scenario map ──────────────────────────────────────────────────────

def plot_scenario_map(
    wn: wntr.network.WaterNetworkModel,
    pos: dict[str, tuple[float, float]],
    segs: list,
    sensors: list[str],
    A: pd.DataFrame,           # binary detectability (sensor × leak_node)
    unobservable: set[str],
    bin_name: str,
    source_name: str,
    ax=None,
    show_legend: bool = True,
    title: str | None = None,
) -> plt.Axes:
    """Draw one network scenario map onto ax.

    Node classification (priority order):
      source/reservoir/tank  → purple diamond
      sensor                 → blue/cyan star (hot if detects ≥1 leak)
      unobservable           → grey circle (small)
      TP junction            → green circle
      FN junction            → red circle
      other junction         → plain grey circle (smallest)
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(8, 7))

    _draw_pipes(ax, segs)

    sensor_set  = set(sensors)
    unobs_set   = set(unobservable)
    leak_nodes  = set(A.columns.tolist())
    all_junc    = set(wn.junction_name_list)

    # Which sensors detect ≥1 leak in this bin?
    hot_sensors: set[str] = set()
    for s in sensors:
        if s in A.index and A.loc[s].any():
            hot_sensors.add(s)

    # Which leak nodes are TP vs FN?
    tp_leaks: set[str] = set()
    fn_leaks: set[str] = set()
    for j in leak_nodes:
        detected = False
        for s in sensors:
            if s in A.index and A.loc[s, j] == 1:
                detected = True
                break
        if detected:
            tp_leaks.add(j)
        else:
            fn_leaks.add(j)

    # Reservoir / tank sources
    source_nodes = set(wn.reservoir_name_list) | set(wn.tank_name_list)

    # Layer order: pipes → plain junctions → TP/FN → sensors → sources
    groups = {
        "plain":  [],
        "unobs":  [],
        "tp":     [],
        "fn":     [],
        "s_cold": [],
        "s_hot":  [],
        "source": [],
    }
    for name in wn.node_name_list:
        if name in source_nodes:
            groups["source"].append(name)
        elif name in sensor_set:
            if name in hot_sensors:
                groups["s_hot"].append(name)
            else:
                groups["s_cold"].append(name)
        elif name in unobs_set:
            groups["unobs"].append(name)
        elif name in tp_leaks:
            groups["tp"].append(name)
        elif name in fn_leaks:
            groups["fn"].append(name)
        else:
            groups["plain"].append(name)

    def scatter_group(names, color, marker, size, zorder, edgecolor="white", lw=0.6):
        if not names:
            return
        xs = [pos[n][0] for n in names if n in pos]
        ys = [pos[n][1] for n in names if n in pos]
        ax.scatter(xs, ys, c=color, marker=marker, s=size,
                   zorder=zorder, edgecolors=edgecolor, linewidths=lw)

    scatter_group(groups["plain"],  C_PLAIN,       "o", 18,  2)
    scatter_group(groups["unobs"],  C_UNOBS,       "o", 18,  3)
    scatter_group(groups["tp"],     C_TP,          "o", 55,  4)
    scatter_group(groups["fn"],     C_FN,          "o", 55,  4)
    scatter_group(groups["s_cold"], C_SENSOR_COLD, "*", 200, 5, edgecolor="#2980b9", lw=0.8)
    scatter_group(groups["s_hot"],  C_SENSOR_HOT,  "*", 200, 6, edgecolor="#1a5276", lw=0.8)
    scatter_group(groups["source"], C_SOURCE,      "D", 80,  6, edgecolor="#5b2c6f", lw=0.8)

    # Stats annotation
    n_tp  = len(tp_leaks)
    n_fn  = len(fn_leaks)
    n_obs = n_tp + n_fn
    rate  = n_tp / n_obs if n_obs > 0 else 0.0
    ax.text(0.02, 0.97,
            f"TP={n_tp}  FN={n_fn}  unobs={len(unobs_set)}\nTPR={rate:.1%}",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75))

    t = title or f"{source_name} — {BIN_LABELS.get(bin_name, bin_name)}"
    ax.set_title(t, fontsize=9, pad=4)
    ax.set_aspect("equal")
    ax.axis("off")

    if show_legend and standalone:
        ax.legend(handles=_legend_handles(BIN_LABELS.get(bin_name, bin_name)),
                  fontsize=7, loc="lower right", framealpha=0.8)

    if standalone:
        plt.tight_layout()

    return ax


# ── 1×4 summary strip ─────────────────────────────────────────────────────────

def plot_summary_strip(
    wn: wntr.network.WaterNetworkModel,
    pos: dict,
    segs: list,
    sensors: list[str],
    A_dict: dict[str, pd.DataFrame],
    unobservable: list[str],
    source_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(28, 7))
    fig.suptitle(f"Placement: {source_name} — all leak-size bins", fontsize=12, y=1.01)

    for ax, bin_name in zip(axes, BINS_ORDERED):
        A = A_dict[bin_name]
        plot_scenario_map(
            wn, pos, segs, sensors, A, set(unobservable),
            bin_name, source_name, ax=ax, show_legend=False,
        )

    # Shared legend below
    handles = _legend_handles("")
    fig.legend(handles=handles, fontsize=8, loc="lower center",
               ncol=len(handles), bbox_to_anchor=(0.5, -0.04), framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved summary strip: %s", out_path)


# ── signal heatmap ─────────────────────────────────────────────────────────────

def plot_signal_heatmap(
    S: pd.DataFrame,
    tau: pd.Series,
    sensors: list[str],
    bin_name: str,
    bin_q_resolved: dict[str, float],
    source_name: str,
    out_path: Path,
) -> None:
    """Heatmap of scaled signal S[sensor, leak] with τ contour."""
    valid_sensors = [s for s in sensors if s in S.index]
    if not valid_sensors:
        return

    q = bin_q_resolved[bin_name]
    scale = q / UNIT_LEAK_M3S
    signal = S.loc[valid_sensors] * scale   # (n_sensors × n_leaks)

    tau_vals = tau.reindex(valid_sensors).fillna(0.0)

    # Sort leak nodes by mean signal descending for readability
    col_order = signal.mean(axis=0).sort_values(ascending=False).index.tolist()
    signal = signal[col_order]

    fig, ax = plt.subplots(figsize=(max(10, len(col_order) * 0.25), max(3, len(valid_sensors) * 0.7 + 1.5)))

    vmax = float(signal.values.max()) if signal.values.max() > 0 else 1.0
    im = ax.imshow(signal.values, aspect="auto", cmap="YlOrRd",
                   vmin=0, vmax=vmax, interpolation="nearest")

    # Overlay τ threshold line per sensor row
    for row_idx, sname in enumerate(valid_sensors):
        t = float(tau_vals[sname])
        # Draw a contour: cells where signal > τ get a hatching
        for col_idx in range(len(col_order)):
            if signal.iloc[row_idx, col_idx] > t:
                ax.add_patch(
                    plt.Rectangle((col_idx - 0.5, row_idx - 0.5), 1, 1,
                                  fill=False, edgecolor="#1a5276", lw=0.4, zorder=5)
                )

    ax.set_yticks(range(len(valid_sensors)))
    ax.set_yticklabels(valid_sensors, fontsize=8)

    # X-axis: only show every n-th label to avoid crowding
    step = max(1, len(col_order) // 20)
    ax.set_xticks(range(0, len(col_order), step))
    ax.set_xticklabels([col_order[i] for i in range(0, len(col_order), step)], rotation=90, fontsize=7)

    ax.set_xlabel("Leak node (sorted by mean signal, descending)", fontsize=9)
    ax.set_ylabel("Sensor node", fontsize=9)
    ax.set_title(
        f"{source_name} — Signal heatmap — {BIN_LABELS.get(bin_name, bin_name)}\n"
        f"(blue border = detectable; scale = ΔP × {scale:.1f})",
        fontsize=9,
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Scaled pressure drop (mH₂O)", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved heatmap: %s", out_path)


# ── per-node TP/FN bar chart ───────────────────────────────────────────────────

def plot_per_node_bar(
    A_dict: dict[str, pd.DataFrame],
    sensors: list[str],
    source_name: str,
    out_path: Path,
) -> None:
    """Stacked bar: for each leak node, show which bins detect it."""
    any_A = next(iter(A_dict.values()))
    leak_nodes = any_A.columns.tolist()

    # For each leak node j: which bins detect it (given this placement)?
    detection = {}
    for j in leak_nodes:
        detection[j] = []
        for bin_name in BINS_ORDERED:
            A = A_dict[bin_name]
            if j not in A.columns:
                detection[j].append(0)
                continue
            detected = any(
                A.loc[s, j] == 1 for s in sensors if s in A.index
            )
            detection[j].append(1 if detected else 0)

    df = pd.DataFrame(detection, index=BINS_ORDERED).T   # (leak_nodes × bins)

    # Sort by total detected bins descending
    df["total"] = df.sum(axis=1)
    df = df.sort_values("total", ascending=False).drop(columns="total")

    bin_colors = {"tiny": "#85c1e9", "small": "#2980b9", "medium": "#1a5276", "large": "#0b2545"}

    fig, ax = plt.subplots(figsize=(max(12, len(leak_nodes) * 0.35), 4))
    bottom = np.zeros(len(df))
    for bin_name in BINS_ORDERED:
        vals = df[bin_name].values.astype(float)
        ax.bar(range(len(df)), vals, bottom=bottom,
               label=BIN_LABELS[bin_name], color=bin_colors[bin_name], alpha=0.85)
        bottom += vals

    ax.set_xticks(range(len(df)))
    step = max(1, len(df) // 25)
    labels = [df.index[i] if i % step == 0 else "" for i in range(len(df))]
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("# bins detecting this node")
    ax.set_ylim(0, 4.5)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_title(f"{source_name} — Detection by leak node and bin (sorted by coverage)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # Shade FN nodes red
    for i, node in enumerate(df.index):
        if df.loc[node].sum() == 0:
            ax.axvspan(i - 0.5, i + 0.5, color="#e74c3c", alpha=0.15)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved per-node bar: %s", out_path)


# ── overview grid (all placements, all bins) ───────────────────────────────────

def plot_overview_grid(
    wn: wntr.network.WaterNetworkModel,
    pos: dict,
    segs: list,
    placements: list[dict],
    A_dicts: dict[str, dict[str, pd.DataFrame]],   # source → bin → A
    unobservable: list[str],
    out_path: Path,
) -> None:
    """Grid: rows=placements, cols=bins."""
    n_rows = len(placements)
    n_cols = len(BINS_ORDERED)
    if n_rows == 0:
        return

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 5.5))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle("Overview: all placements × all leak-size bins", fontsize=13)

    for row, p in enumerate(placements):
        source = p["source"]
        sensors = p["nodes"]
        for col, bin_name in enumerate(BINS_ORDERED):
            ax = axes[row, col]
            A = A_dicts[source][bin_name]
            plot_scenario_map(
                wn, pos, segs, sensors, A, set(unobservable),
                bin_name, source, ax=ax, show_legend=False,
                title=f"{source} | {bin_name}",
            )

    # Column headers
    for col, bin_name in enumerate(BINS_ORDERED):
        axes[0, col].set_title(
            f"{BIN_LABELS[bin_name]}\n{placements[0]['source']}",
            fontsize=8, pad=4,
        )
    # Row labels
    for row, p in enumerate(placements):
        axes[row, 0].set_ylabel(p["source"], fontsize=9, labelpad=4)

    handles = _legend_handles("")
    fig.legend(handles=handles, fontsize=8, loc="lower center",
               ncol=len(handles), bbox_to_anchor=(0.5, -0.02), framealpha=0.9)

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved overview grid: %s", out_path)


# ── main ──────────────────────────────────────────────────────────────────────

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
    figures_dir = Path("results/figures/scenarios")
    figures_dir.mkdir(parents=True, exist_ok=True)

    sim_cfg  = cfg.get("simulation", {})
    active_window = sim_cfg.get("active_time_window", "mnf")
    representative_mode = sim_cfg.get("bin_representative", "upper")
    bin_weights   = cfg.get("optimiser", {}).get("bin_weights",
                            {"tiny": 3.0, "small": 2.0, "medium": 1.0, "large": 0.5})
    placements_root = Path(cfg.get("placements", {}).get("root", "data/placements/good"))
    leak_bins = cfg.get("leak_bins", BIN_Q_REPRESENTATIVE)
    bin_q_resolved = resolve_bin_q(leak_bins, representative_mode=representative_mode)

    # Load network
    wn  = load_network(inp_path)
    k   = derive_k(wn, cfg.get("optimiser", {}).get("k_override"))
    pos = _node_positions(wn)
    segs = _pipe_segments(wn, pos)
    log.info("Network: %d junctions  k=%d", len(wn.junction_name_list), k)

    # Load cached data
    S          = load_sensitivity_matrix(cache_dir / "S_matrix.csv")
    tau        = load_threshold(cache_dir / f"tau_{active_window}.csv")
    unobservable = load_unobservable(cache_dir / "unobservable_nodes.txt")
    log.info("S %s  τ window=%s  unobservable=%d",
             S.shape, active_window, len(unobservable))

    # Build detectability matrices (one set, shared)
    A_dict = build_detectability_matrices(
        S, tau, unobservable,
        bin_q=leak_bins,
        representative_mode=representative_mode,
    )

    # Load placements
    placements = load_all_placements(placements_root, derived_k=k)
    if not placements:
        log.error("No placements found in %s. Run 02_run_new_solvers.py first.", placements_root)
        return

    log.info("Loaded %d placements", len(placements))

    # Cache A_dicts per source (all share the same A_dict since it is placement-agnostic)
    A_dicts_by_source: dict[str, dict[str, pd.DataFrame]] = {}
    for p in placements:
        A_dicts_by_source[p["source"]] = A_dict

    # ── Per-placement plots ────────────────────────────────────────────────────
    for p in placements:
        source  = p["source"]
        sensors = [s for s in p["nodes"] if s in set(wn.junction_name_list)]
        out_dir = figures_dir / source
        out_dir.mkdir(parents=True, exist_ok=True)

        log.info("Plotting placement: %s  (k=%d, %d valid sensors)",
                 source, p["k"], len(sensors))

        # 1. Individual bin maps
        for bin_name in BINS_ORDERED:
            A = A_dict[bin_name]
            fig, ax = plt.subplots(figsize=(8, 7))
            plot_scenario_map(
                wn, pos, segs, sensors, A, set(unobservable),
                bin_name, source, ax=ax, show_legend=True,
            )
            ax.legend(handles=_legend_handles(BIN_LABELS[bin_name]),
                      fontsize=7, loc="lower right", framealpha=0.85)
            fig.tight_layout()
            out_path = out_dir / f"bin_{bin_name}.png"
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            log.info("  Saved: %s", out_path)

        # 2. 1×4 summary strip
        plot_summary_strip(
            wn, pos, segs, sensors, A_dict, unobservable,
            source, out_dir / "summary_4bins.png",
        )

        # 3. Signal heatmaps per bin
        for bin_name in BINS_ORDERED:
            plot_signal_heatmap(
                S, tau, sensors, bin_name, bin_q_resolved, source,
                out_dir / f"heatmap_{bin_name}.png",
            )

        # 4. Per-node detection bar
        plot_per_node_bar(
            A_dict, sensors, source,
            out_dir / "per_node_detection.png",
        )

    # ── Overview grid: all placements × all bins ───────────────────────────────
    plot_overview_grid(
        wn, pos, segs,
        placements, A_dicts_by_source, unobservable,
        figures_dir / "overview_grid.png",
    )

    # ── TP/FN summary table printed to console ────────────────────────────────
    log.info("\n%s", "=" * 70)
    log.info("SCENARIO SUMMARY  (window=%s)", active_window)
    log.info("%-20s  %6s  %6s  %6s  %6s  %8s",
             "placement", "tiny", "small", "medium", "large", "weighted")
    log.info("%s", "-" * 70)
    total_w = sum(bin_weights.get(b, 1.0) for b in BINS_ORDERED)
    for p in placements:
        source  = p["source"]
        sensors = [s for s in p["nodes"] if s in set(wn.junction_name_list)]
        rates   = []
        for bin_name in BINS_ORDERED:
            A = A_dict[bin_name]
            observable_leaks = A.columns.tolist()
            if not observable_leaks:
                rates.append(0.0)
                continue
            placed = A.loc[[s for s in sensors if s in A.index]]
            detected = int(placed.any(axis=0).sum())
            rates.append(detected / len(observable_leaks))
        weighted = sum(r * bin_weights.get(b, 1.0) for r, b in zip(rates, BINS_ORDERED)) / total_w
        log.info("%-20s  %5.1f%%  %5.1f%%  %6.1f%%  %5.1f%%  %7.1f%%",
                 source,
                 rates[0] * 100, rates[1] * 100,
                 rates[2] * 100, rates[3] * 100,
                 weighted * 100)

    log.info("=" * 70)
    log.info("All plots saved under %s/", figures_dir)


if __name__ == "__main__":
    main()
