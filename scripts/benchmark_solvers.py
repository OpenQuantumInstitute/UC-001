"""Benchmark k-MWIS solvers on WDN and synthetic graphs.

Compares three MILP backends (HiGHS, Gurobi, SciPy/HiGHS) on:
  - The bundled Hanoi EPANET model, when a real-network run is requested
  - Synthetic random-geometric graphs

Modules / scripts required to run this file::

    src/core/algorithms/highs_solver.py   -- HiGHS MILP wrapper
    src/core/algorithms/gurobi_solver.py  -- Gurobi MILP wrapper
    src/core/algorithms/scipy_solver.py   -- SciPy/HiGHS MILP wrapper

Commands::

    poetry run python scripts/benchmark_solvers.py --skip-wdn --solvers SciPy --sizes 20 --instances 1

Outputs (timestamped under data/03_output/benchmark_solvers_<ts>/):
    results.json          -- raw per-run data
    plot_time_wdn.png     -- solve-time bar chart for WDN graphs
    plot_time_synth.png   -- solve-time vs graph size (mean ± std), by weight mode
    plot_quality_wdn.png  -- solution weight bar chart for WDN graphs
    plot_quality_synth.png-- solution weight vs graph size (mean ± std), by weight mode
    plot_time_vs_n.png    -- log-log solve time vs n for all graphs

Note: k is fixed as ceil(log2(n)) per graph, where log2 is the base-2 logarithm.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from concurrent.futures import as_completed, ThreadPoolExecutor
from typing import Callable

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; no display needed
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "benchmark_solvers.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("benchmark")

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    solver: str
    graph_name: str
    n_nodes: int
    n_edges: int
    k: int
    selected_count: int
    total_weight: float
    wall_clock_s: float
    is_independent: bool
    status: str  # "ok" | "error" | "skipped"
    error_msg: str = ""
    selected_nodes: list = None  # actual selected node IDs (for cost computation)


# ---------------------------------------------------------------------------
# Solver wrappers (uniform interface)
# ---------------------------------------------------------------------------

SolverFn = Callable[[nx.Graph, int], tuple[list, float]]


def _wrap_highs(G: nx.Graph, k: int) -> tuple[list, float]:
    from core.algorithms.highs_solver import solve_osp_at_most_k_mwis
    return solve_osp_at_most_k_mwis(G, k, time_limit=300.0)


def _wrap_gurobi(G: nx.Graph, k: int) -> tuple[list, float]:
    from core.algorithms.gurobi_solver import solve_mwis_gurobi
    return solve_mwis_gurobi(G, k, time_limit=300.0)


def _wrap_scipy(G: nx.Graph, k: int) -> tuple[list, float]:
    from core.algorithms.scipy_solver import solve_osp_at_most_k_mwis
    return solve_osp_at_most_k_mwis(G, k)


SOLVERS: dict[str, SolverFn] = {
    "HiGHS": _wrap_highs,
    "Gurobi": _wrap_gurobi,
    "SciPy": _wrap_scipy,
}


def _check_solver_available(name: str) -> bool:
    """Return True if the solver's backend can be imported."""
    try:
        if name == "HiGHS":
            import highspy  # noqa: F401
        elif name == "Gurobi":
            import gurobipy  # noqa: F401
        elif name == "SciPy":
            from scipy.optimize import milp  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _is_independent_set(G: nx.Graph, selected: list) -> bool:
    s = set(selected)
    for u, v in G.edges():
        if u in s and v in s:
            return False
    return True


# ---------------------------------------------------------------------------
# WDN graph loading
# ---------------------------------------------------------------------------

WDN_DATA_DIR = Path("data/01_source/wdn_data")

# The public tree ships one raw network for this loader.
WDN_INP_FILES: dict[str, str] = {
    "Hanoi": "Hanoi.inp",
}


# ---------------------------------------------------------------------------
# Performance tuning constants
# ---------------------------------------------------------------------------

# Betweenness-centrality: exact for small graphs (O(n·m)), approximate for
# large graphs using k random-pivot samples (O(k·m)).  k=500 gives accurate
# enough weights for our purposes while being ~n/k times faster.
_BC_EXACT_MAX_NODES: int = 5000
_BC_APPROX_SAMPLES: int = 1500

# Default thread-pool size for parallel graph loading and solver runs.
# MILP back-ends (HiGHS, Gurobi, SciPy/HiGHS) release the GIL during
# their C/C++ solve phase, so threads give genuine concurrency.
_DEFAULT_WORKERS: int = min((os.cpu_count() or 4), 8)

# Sections whose first token is an element name subject to wntr's 32-char /
# no-spaces constraint.  Names in other sections (e.g. OPTIONS) are not IDs.
_WNTR_NAME_SECTIONS: frozenset[str] = frozenset({
    "JUNCTIONS", "RESERVOIRS", "TANKS", "PIPES", "PUMPS", "VALVES",
    "PATTERNS", "CURVES", "DEMANDS", "STATUS", "ROUGHNESS", "EMITTERS",
    "QUALITY", "SOURCES", "REACTIONS", "MIXING", "COORDINATES",
    "VERTICES", "LABELS", "TAGS",
})


def _sanitize_inp(raw: str) -> str:
    """Return a copy of *raw* with all element names made wntr-safe.

    wntr requires element names to be strings of at most 31 characters
    containing no spaces (AssertionError otherwise).  This function:
      - replaces spaces in names with underscores
      - truncates names longer than 31 characters

    Only the first token of non-comment lines inside the relevant sections
    is modified; all other content is left byte-for-byte identical.
    """
    lines_out: list[str] = []
    current_section: str | None = None
    for line in raw.splitlines(keepends=True):
        stripped = line.strip()
        m = re.match(r"^\[(\w+)\]", stripped)
        if m:
            current_section = m.group(1).upper()
            lines_out.append(line)
            continue

        if (
            current_section in _WNTR_NAME_SECTIONS
            and stripped
            and not stripped.startswith(";")
        ):
            leading = len(line) - len(line.lstrip())
            rest = line.lstrip()
            space_m = re.search(r"\s", rest)
            if space_m:
                name_token = rest[: space_m.start()]
                remainder = rest[space_m.start() :]
                safe = name_token.replace(" ", "_")[:31]
                lines_out.append(line[:leading] + safe + remainder)
            else:
                lines_out.append(line)
        else:
            lines_out.append(line)
    return "".join(lines_out)


def load_wdn_graph(name: str) -> nx.Graph:
    """Load a WDN as a simple undirected nx.Graph with betweenness-centrality weights."""
    import wntr  # deferred: heavy import

    inp_file = WDN_INP_FILES[name]
    path = WDN_DATA_DIR / name / inp_file
    if not path.exists():
        raise FileNotFoundError(f"WDN file not found: {path}")

    # .inp files may use latin-1 / cp1252 encoding and may contain element
    # names that violate wntr's 32-char / no-spaces constraint.  Decode with
    # latin-1 (lossless for any byte value), sanitize names, then write to a
    # UTF-8 temp file so wntr always succeeds.
    raw = path.read_bytes().decode("latin-1")
    clean = _sanitize_inp(raw)

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".inp", delete=False
    ) as tmp:
        tmp.write(clean)
        tmp_path = tmp.name

    try:
        wn = wntr.network.WaterNetworkModel(tmp_path)
    finally:
        os.unlink(tmp_path)
    multi_di = wn.to_graph()

    # Convert MultiDiGraph -> simple undirected Graph
    G = nx.Graph(multi_di.to_undirected())

    # Keep only junction nodes (drop reservoirs / tanks)
    non_junctions = [n for n, d in G.nodes(data=True) if d.get("type") != "Junction"]
    G.remove_nodes_from(non_junctions)

    # Assign betweenness-centrality weights (normalised, shifted so min > 0).
    # Use random-pivot approximation for large graphs to avoid O(n·m) cost.
    _n = G.number_of_nodes()
    if _n <= _BC_EXACT_MAX_NODES:
        bc = nx.betweenness_centrality(G, normalized=True)
    else:
        log.info(
            "  %s: n=%d > %d; using approx BC (k=%d samples)",
            name, _n, _BC_EXACT_MAX_NODES, _BC_APPROX_SAMPLES,
        )
        bc = nx.betweenness_centrality(G, normalized=True, k=_BC_APPROX_SAMPLES)
    bc_min = min(bc.values()) if bc else 0.0
    for n in G.nodes():
        G.nodes[n]["weight"] = bc[n] - bc_min + 1.0  # shift so minimum weight = 1.0

    return G


# ---------------------------------------------------------------------------
# WDN graph loading
# ---------------------------------------------------------------------------

def load_all_wdn_graphs(n_workers: int = _DEFAULT_WORKERS) -> dict[str, nx.Graph]:
    """Load all WDN graphs in parallel (wntr parsing + BC computation via a thread pool)."""
    graphs: dict[str, nx.Graph] = {}
    log.info("Loading %d WDN graphs with up to %d worker threads...", len(WDN_INP_FILES), n_workers)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(load_wdn_graph, name): name for name in WDN_INP_FILES}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                G = fut.result()
                log.info("Loaded WDN %-10s  n=%d  m=%d", name, G.number_of_nodes(), G.number_of_edges())
                graphs[name] = G
            except Exception as e:
                log.warning("Failed to load WDN %s: %s", name, e)
    return graphs


# ---------------------------------------------------------------------------
# Synthetic graph generation
# ---------------------------------------------------------------------------

def make_synthetic_graph(
    n: int,
    seed: int,
    weight_mode: str,  # "uniform" | "random"
) -> nx.Graph:
    """Generate a random-geometric graph resembling a WDN.

    Random geometric graphs embed nodes uniformly in [0,1]^2 and connect
    pairs within radius *r*.  We choose r to target mean degree ~4-6
    (typical for WDNs).  Formula:  r = sqrt(target_deg / (n * pi)).
    """
    rng = np.random.default_rng(seed)
    target_degree = 5.0
    r = math.sqrt(target_degree / (n * math.pi))
    # Clamp r so we don't get disconnected or complete graphs
    r = max(r, 0.05)
    r = min(r, 0.5)

    G = nx.random_geometric_graph(n, r, seed=int(rng.integers(0, 2**31)))

    # Ensure connected (add edges for largest component if needed)
    if not nx.is_connected(G):
        components = sorted(nx.connected_components(G), key=len, reverse=True)
        main = components[0]
        for comp in components[1:]:
            # Connect nearest pair between main component and this component
            u = min(comp, key=lambda c: min(
                np.linalg.norm(np.array(G.nodes[c]["pos"]) - np.array(G.nodes[m]["pos"]))
                for m in main
            ))
            v = min(main, key=lambda m: np.linalg.norm(
                np.array(G.nodes[u]["pos"]) - np.array(G.nodes[m]["pos"])
            ))
            G.add_edge(u, v)
            main = main | comp

    # Assign weights
    if weight_mode == "uniform":
        for n_id in G.nodes():
            G.nodes[n_id]["weight"] = 1.0
    else:
        # Random weights ~ Uniform(1, 10)
        ws = rng.uniform(1.0, 10.0, size=G.number_of_nodes())
        for i, n_id in enumerate(G.nodes()):
            G.nodes[n_id]["weight"] = float(ws[i])

    return G


def generate_synthetic_suite(
    sizes: list[int] = [20, 30, 50, 100],
    instances_per_config: int = 5,
    base_seed: int = 2026,
) -> dict[str, nx.Graph]:
    """Generate the full synthetic benchmark suite.

    For each size: 5 uniform-weight + 5 random-weight instances -> 10 per size.
    """
    graphs: dict[str, nx.Graph] = {}
    seed = base_seed
    for n in sizes:
        for mode in ("uniform", "random"):
            for i in range(instances_per_config):
                name = f"synth_{n}_{mode}_{i+1:02d}"
                G = make_synthetic_graph(n, seed=seed, weight_mode=mode)
                graphs[name] = G
                seed += 1
    log.info(
        "Generated %d synthetic graphs: sizes=%s, %d uniform + %d random each",
        len(graphs), sizes, instances_per_config, instances_per_config,
    )
    return graphs


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def _run_one_solver(
    graph_name: str,
    G: nx.Graph,
    solver_name: str,
    solver_fn: SolverFn,
    k: int,
    tag: str,
) -> BenchmarkResult:
    """Execute one (graph, solver) pair.  Safe to call from a thread.

    HiGHS / Gurobi / SciPy MILP back-ends call into C/C++ extensions that
    release the GIL, so a ThreadPoolExecutor gives genuine parallelism.
    """
    n, m = G.number_of_nodes(), G.number_of_edges()
    log.info("%s  %-8s  graph=%-25s  n=%d  m=%d  k=%d", tag, solver_name, graph_name, n, m, k)
    t0 = time.perf_counter()
    try:
        selected, weight = solver_fn(G, k)
        elapsed = time.perf_counter() - t0
        indep = _is_independent_set(G, selected)
        log.info(
            "    -> %s on %-25s  selected=%d  weight=%.4f  time=%.3fs  indep=%s",
            solver_name, graph_name, len(selected), weight, elapsed, indep,
        )
        return BenchmarkResult(
            solver=solver_name, graph_name=graph_name,
            n_nodes=n, n_edges=m, k=k,
            selected_count=len(selected),
            total_weight=round(weight, 6),
            wall_clock_s=round(elapsed, 4),
            is_independent=indep,
            status="ok",
            selected_nodes=sorted(int(v) for v in selected),
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        log.error("    -> FAILED %s on %s: %s", solver_name, graph_name, exc)
        return BenchmarkResult(
            solver=solver_name, graph_name=graph_name,
            n_nodes=n, n_edges=m, k=k,
            selected_count=0, total_weight=0.0,
            wall_clock_s=round(elapsed, 4),
            is_independent=False,
            status="error", error_msg=str(exc),
        )


def run_benchmark(
    graphs: dict[str, nx.Graph],
    n_workers: int = _DEFAULT_WORKERS,
) -> list[BenchmarkResult]:
    """Run all (graph, solver) pairs in parallel.  k = ceil(log2(n)) per graph.

    Uses a ThreadPoolExecutor so MILP back-ends (HiGHS, Gurobi, SciPy) run
    concurrently; they release the GIL inside their C/C++ solve phase.
    """
    available: dict[str, bool] = {}
    for name in SOLVERS:
        ok = _check_solver_available(name)
        available[name] = ok
        if not ok:
            log.warning("Solver %s is NOT available (import failed) — will skip.", name)

    # Build the job list; preserve run-index tags for log readability.
    jobs: list[tuple] = []
    skipped: list[BenchmarkResult] = []
    run_idx = 0
    total_pairs = len(graphs) * len(SOLVERS)

    for graph_name, G in sorted(graphs.items()):
        n = G.number_of_nodes()
        m = G.number_of_edges()
        k = max(1, math.ceil(math.log2(n)))
        for solver_name, solver_fn in SOLVERS.items():
            run_idx += 1
            tag = f"[{run_idx}/{total_pairs}]"
            if not available[solver_name]:
                skipped.append(BenchmarkResult(
                    solver=solver_name, graph_name=graph_name,
                    n_nodes=n, n_edges=m, k=k,
                    selected_count=0, total_weight=0.0,
                    wall_clock_s=0.0, is_independent=False,
                    status="skipped", error_msg="import failed",
                ))
            else:
                jobs.append((graph_name, G, solver_name, solver_fn, k, tag))

    log.info(
        "Running %d solver jobs with %d worker threads (%d skipped)...",
        len(jobs), n_workers, len(skipped),
    )
    results: list[BenchmarkResult] = list(skipped)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_run_one_solver, *job): job for job in jobs}
        for fut in as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: (r.graph_name, r.solver))
    return results


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path("data/03_output")
SOLVER_COLORS = {"HiGHS": "#1f77b4", "Gurobi": "#ff7f0e", "SciPy": "#2ca02c"}


def _make_run_dir(ts: str) -> Path:
    d = OUTPUT_DIR / f"benchmark_solvers_{ts}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_results(results: list[BenchmarkResult], run_dir: Path) -> Path:
    """Save raw per-run data to JSON."""
    path = run_dir / "results.json"
    payload = {
        "timestamp": run_dir.name,
        "n_runs": len(results),
        "results": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("Results saved to %s", path)
    return path


def print_summary_table(results: list[BenchmarkResult]) -> None:
    """Print a compact ASCII summary table."""
    header = (
        f"{'Solver':<10} {'Graph':<28} {'n':>5} {'m':>5} {'k':>4} "
        f"{'|S|':>4} {'Weight':>10} {'Time(s)':>8} {'Indep':>6} {'Status':<8}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.solver:<10} {r.graph_name:<28} {r.n_nodes:>5} {r.n_edges:>5} "
            f"{r.k:>4} {r.selected_count:>4} {r.total_weight:>10.4f} "
            f"{r.wall_clock_s:>8.3f} {'yes' if r.is_independent else 'NO':>6} "
            f"{r.status:<8}"
        )
    print("=" * len(header))

    agg: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r.status == "ok":
            agg[r.solver].append(r.wall_clock_s)
    print("\nSolver summary (successful runs only):")
    for solver, times in sorted(agg.items()):
        print(
            f"  {solver:<10}  runs={len(times):>3}  "
            f"mean_time={np.mean(times):.3f}s  "
            f"total_time={sum(times):.1f}s"
        )
    print()


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _ok(results: list[BenchmarkResult]) -> list[BenchmarkResult]:
    return [r for r in results if r.status == "ok"]


def _solver_list(results: list[BenchmarkResult]) -> list[str]:
    seen: dict[str, None] = {}
    for r in results:
        seen[r.solver] = None
    return list(seen)


def save_plots(results: list[BenchmarkResult], run_dir: Path) -> None:
    """Generate and save all benchmark plots."""
    wdn_names = set(WDN_INP_FILES.keys())
    wdn_results = [r for r in _ok(results) if r.graph_name in wdn_names]
    synth_results = [r for r in _ok(results) if r.graph_name not in wdn_names]
    solvers = _solver_list(_ok(results))

    _plot_wdn_bars(wdn_results, solvers, run_dir)
    _plot_synth_vs_size(synth_results, solvers, run_dir)
    _plot_time_vs_n(results, solvers, run_dir)
    log.info("Plots saved to %s", run_dir)


def _bar_group_positions(n_groups: int, n_solvers: int, bar_width: float = 0.25
                         ) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return (x_centers, [offsets_per_solver]) for grouped bar charts."""
    x = np.arange(n_groups)
    offsets = [
        x + (i - (n_solvers - 1) / 2) * bar_width
        for i in range(n_solvers)
    ]
    return x, offsets


def _plot_wdn_bars(
    results: list[BenchmarkResult],
    solvers: list[str],
    run_dir: Path,
) -> None:
    """One grouped-bar figure for solve time and one for solution weight on WDN graphs."""
    if not results:
        return

    graphs = sorted({r.graph_name for r in results})
    bar_width = 0.25
    x, offsets = _bar_group_positions(len(graphs), len(solvers), bar_width)

    for metric, ylabel, filename in [
        ("wall_clock_s", "Solve time (s)", "plot_time_wdn.png"),
        ("total_weight", "Solution weight", "plot_quality_wdn.png"),
    ]:
        fig, ax = plt.subplots(figsize=(max(8, len(graphs) * 1.4), 5))

        for si, solver in enumerate(solvers):
            vals = []
            for g in graphs:
                matches = [getattr(r, metric) for r in results
                           if r.solver == solver and r.graph_name == g]
                vals.append(np.mean(matches) if matches else 0.0)

            color = SOLVER_COLORS.get(solver, None)
            bars = ax.bar(offsets[si], vals, bar_width, label=solver, color=color,
                          edgecolor="white", linewidth=0.5)
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                            f"{v:.3f}" if metric == "wall_clock_s" else f"{v:.1f}",
                            ha="center", va="bottom", fontsize=7, rotation=45)

        ax.set_xticks(x)
        ax.set_xticklabels(graphs, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} — WDN graphs")
        ax.legend()
        fig.tight_layout()
        path = run_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("  saved %s", path)


def _plot_synth_vs_size(
    results: list[BenchmarkResult],
    solvers: list[str],
    run_dir: Path,
) -> None:
    """Mean ± std vs graph size, faceted by weight mode (uniform / random)."""
    if not results:
        return

    # Parse size and weight mode from graph names.
    # Handles both quantum naming (synth_20_rand_01, synth_20_unif_01)
    # and classical naming (synth_20_random_01, synth_20_uniform_01).
    def _parse(name: str) -> tuple[int, str] | None:
        parts = name.split("_")
        if len(parts) >= 3 and parts[0] == "synth":
            try:
                sz = int(parts[1])
                mode_raw = parts[2]
                # Normalise abbreviations
                if mode_raw in ("rand", "random"):
                    return sz, "random"
                if mode_raw in ("unif", "uniform"):
                    return sz, "uniform"
            except ValueError:
                pass
        return None

    sizes = sorted({_parse(r.graph_name)[0] for r in results if _parse(r.graph_name)})
    modes = ["uniform", "random"]

    for metric, ylabel, filename_tpl in [
        ("wall_clock_s", "Solve time (s)", "plot_time_synth_{mode}.png"),
        ("total_weight", "Solution weight", "plot_quality_synth_{mode}.png"),
    ]:
        for mode in modes:
            fig, ax = plt.subplots(figsize=(7, 5))

            for solver in solvers:
                means, stds, xs = [], [], []
                for sz in sizes:
                    vals = [
                        getattr(r, metric) for r in results
                        if r.solver == solver
                        and _parse(r.graph_name) == (sz, mode)
                    ]
                    if vals:
                        means.append(float(np.mean(vals)))
                        stds.append(float(np.std(vals, ddof=min(1, len(vals) - 1))))
                        xs.append(sz)

                if not xs:
                    continue

                color = SOLVER_COLORS.get(solver, None)
                ax.errorbar(
                    xs, means, yerr=stds,
                    marker="o", capsize=4, label=solver,
                    color=color, linewidth=1.5, markersize=5,
                )

            ax.set_xlabel("Graph size (n)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} vs size — synthetic ({mode} weights)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            path = run_dir / filename_tpl.format(mode=mode)
            fig.savefig(path, dpi=150)
            plt.close(fig)
            log.info("  saved %s", path)


def _plot_time_vs_n(
    results: list[BenchmarkResult],
    solvers: list[str],
    run_dir: Path,
) -> None:
    """Log-log scatter of solve time vs n for all graphs (WDN + synthetic)."""
    ok = _ok(results)
    if not ok:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    for solver in solvers:
        sub = [r for r in ok if r.solver == solver]
        if not sub:
            continue
        ns = [r.n_nodes for r in sub]
        ts = [r.wall_clock_s for r in sub]
        color = SOLVER_COLORS.get(solver, None)
        ax.scatter(ns, ts, label=solver, color=color, alpha=0.65, s=30)

        # Fit a log-log trend line if enough points
        if len(ns) >= 3:
            log_n = np.log(np.array(ns, dtype=float))
            log_t = np.log(np.clip(np.array(ts, dtype=float), 1e-9, None))
            coeffs = np.polyfit(log_n, log_t, 1)
            n_fit = np.linspace(min(ns), max(ns), 100)
            t_fit = np.exp(np.polyval(coeffs, np.log(n_fit)))
            ax.plot(n_fit, t_fit, "--", color=color, alpha=0.6,
                    label=f"{solver} trend (slope={coeffs[0]:.2f})")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Graph size n (log scale)")
    ax.set_ylabel("Solve time (s, log scale)")
    ax.set_title("Solve time vs graph size — all graphs")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    path = run_dir / "plot_time_vs_n.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("  saved %s", path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark k-MWIS solvers.  k = ceil(log(n)) per graph."
    )
    p.add_argument(
        "--sizes", nargs="+", type=int, default=[20, 30, 50, 100],
        help="Synthetic graph sizes.",
    )
    p.add_argument(
        "--instances", type=int, default=5,
        help="Instances per (size, weight-mode) combination.  Default: 5.",
    )
    p.add_argument(
        "--skip-wdn", action="store_true",
        help="Skip WDN graphs (synthetic only).",
    )
    p.add_argument(
        "--skip-synthetic", action="store_true",
        help="Skip synthetic graphs (WDN only).",
    )
    p.add_argument(
        "--solvers", nargs="+", default=list(SOLVERS.keys()),
        choices=list(SOLVERS.keys()),
        help="Which solvers to include.",
    )
    p.add_argument(
        "--workers", type=int, default=_DEFAULT_WORKERS,
        help=(
            f"Worker threads for parallel graph loading and solver runs."
            f"  Default: {_DEFAULT_WORKERS} (min(cpu_count, 8))."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log.info("Benchmark started.  k=ceil(log(n))  sizes=%s", args.sizes)

    # Restrict solvers if requested
    global SOLVERS
    SOLVERS = {k: v for k, v in SOLVERS.items() if k in args.solvers}

    # Load / generate graphs
    all_graphs: dict[str, nx.Graph] = {}

    if not args.skip_wdn:
        all_graphs.update(load_all_wdn_graphs(n_workers=args.workers))
    if not args.skip_synthetic:
        all_graphs.update(generate_synthetic_suite(
            sizes=args.sizes,
            instances_per_config=args.instances,
        ))

    if not all_graphs:
        log.error("No graphs to benchmark. Exiting.")
        sys.exit(1)

    log.info("Total graphs: %d", len(all_graphs))

    # Run benchmark
    results = run_benchmark(all_graphs, n_workers=args.workers)

    # Output
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = _make_run_dir(ts)
    print_summary_table(results)
    save_results(results, run_dir)
    save_plots(results, run_dir)
    log.info("Done. %d results written to %s", len(results), run_dir)


if __name__ == "__main__":
    main()
