from __future__ import annotations

import logging
import time

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from highspy import highs

log = logging.getLogger("highs_solver")



def solve_osp_at_most_k_mwis(
    G: nx.Graph, k: int, time_limit: float = 300.0
) -> tuple[list, float]:
    """
    Solves the 'at most k'-MWIS (Maximum Weight Independent Set) problem
    for Optimal Sensor Placement using the HiGHS MILP solver.

    Formulation:
    - Maximize: sum(w_i * x_i) where w_i is the weight of node i
    - Subject to:
      * x_u + x_v <= 1 for every edge (u, v)  [independence constraint]
      * sum(x_i) <= k                          [cardinality constraint]
      * x_i ∈ {0, 1}                           [binary variables]

    Args:
        G: NetworkX graph with optional 'weight' node attribute.
        k: Maximum number of nodes to select.
        time_limit: Time limit in seconds for the solver.

    Returns:
        Tuple of (selected_nodes: list, total_weight: float)

    Raises:
        RuntimeError: If the HiGHS solver cannot find a feasible solution.
    """
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}

    # Extract weights (default to 1.0 if not specified)
    weights = np.array(
        [G.nodes[node].get("weight", 1.0) for node in nodes],
        dtype=np.float64,
    )

    # Initialize HiGHS model
    h = highs.Highs()
    h.silent()  # Suppress verbose solver output

    # Set time limit
    h.setOptionValue("time_limit", time_limit)

    # =========================================================================
    # Variables: x_i ∈ {0, 1} for each node i
    # =========================================================================
    for i in range(n):
        h.addVar(0.0, 1.0)
        h.changeColIntegrality(i, highs.HighsVarType.kInteger)

    # =========================================================================
    # Objective: Maximize sum(w_i * x_i)
    # =========================================================================
    h.changeObjectiveSense(highs.ObjSense.kMaximize)
    for i, w in enumerate(weights):
        h.changeColCost(i, float(w))

    # =========================================================================
    # Constraints
    # =========================================================================

    # --- Constraint A: Independence Constraints ---
    # For each edge (u, v): x_u + x_v <= 1
    for u, v in G.edges():
        i, j = node_to_idx[u], node_to_idx[v]
        h.addRow(-1e30, 1.0, 2, [i, j], [1.0, 1.0])

    # --- Constraint B: Cardinality Constraint ---
    # sum(x_i) <= k
    h.addRow(-1e30, float(k), n, list(range(n)), [1.0] * n)

    # =========================================================================
    # Solve
    # =========================================================================
    h.run()

    # =========================================================================
    # Extract Solution
    # =========================================================================
    sol = h.getSolution()

    # Check if a feasible solution was found
    if sol.value_valid:
        x_vals = sol.col_value

        # Extract selected nodes (threshold > 0.5 for binary variables)
        selected_indices = [i for i in range(n) if x_vals[i] > 0.5]
        selected_nodes = [nodes[i] for i in selected_indices]

        # Calculate total weight
        total_weight = float(sum(weights[i] for i in selected_indices))

        return selected_nodes, total_weight
    else:
        raise RuntimeError(
            "HiGHS solver could not find a feasible solution."
        )


def visualize_sensor_placement(G: nx.Graph, selected_nodes: list):
    """
    Draws the network graph, highlighting the selected sensor locations.
    Node sizes are scaled by their utility weight.
    """
    plt.figure(figsize=(10, 8))
    
    # Use a spring layout for an organic network look
    pos = nx.spring_layout(G, seed=42)
    
    # Separate nodes for different styling
    unselected_nodes = [n for n in G.nodes() if n not in selected_nodes]
    
    # Extract weights to scale node sizes
    selected_weights = [G.nodes[n].get('weight', 1.0) * 10 for n in selected_nodes]
    unselected_weights = [G.nodes[n].get('weight', 1.0) * 10 for n in unselected_nodes]

    # Draw the base network (edges)
    nx.draw_networkx_edges(G, pos, alpha=0.3, edge_color="gray")
    
    # Draw unselected nodes
    nx.draw_networkx_nodes(G, pos, nodelist=unselected_nodes, 
                           node_size=unselected_weights, 
                           node_color="lightblue", 
                           alpha=0.6, label="Candidate Locations")
    
    # Draw selected nodes (Sensors)
    nx.draw_networkx_nodes(G, pos, nodelist=selected_nodes, 
                           node_size=selected_weights, 
                           node_color="red", 
                           edgecolors="darkred",
                           linewidths=2,
                           label="Placed Sensors")
    
    # Optional: Add node IDs if the graph isn't too dense
    if G.number_of_nodes() <= 50:
        nx.draw_networkx_labels(G, pos, font_size=8)

    plt.title("Optimal Sensor Placement (At Most k-MWIS)", fontsize=14, fontweight='bold')
    plt.legend(scatterpoints=1)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Cost-function-minimising sensor placement (no independence constraint)
# ---------------------------------------------------------------------------


def _apsp_and_diameter(G: nx.Graph) -> tuple[dict, int]:
    """All-pairs shortest path lengths and diameter."""
    if nx.is_connected(G):
        apsp = dict(nx.all_pairs_shortest_path_length(G))
    else:
        lcc = max(nx.connected_components(G), key=len)
        apsp = dict(nx.all_pairs_shortest_path_length(G.subgraph(lcc)))
    diam = max((max(dd.values()) for dd in apsp.values()), default=1)
    return apsp, max(diam, 1)


def solve_min_uc1_cost_highs(
    G: nx.Graph,
    k: int,
    w_ref: float,
    alpha: float = 0.5,
    time_limit: float = 600.0,
) -> tuple[list, float]:
    """Minimise UC1 cost (Eq. 8) via HiGHS ILP — no independence constraint.

    Cost(S) = α·(1 - Σw(S)/w_ref) + (1-α)·max_{u∉S} min_{v∈S} d(u,v)/diam

    Uses assignment variables y_ij (continuous, integral at optimality).

    Column layout:
        [0..n)         x_j   binary — sensor placement
        [n..n+n²)      y_ij  continuous [0,1] — assignment (row-major)
        [n+n²]         z     continuous ≥ 0 — max coverage distance

    Returns:
        ``(selected_nodes, cost_value)``
    """
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return [], 1.0

    idx = {nd: i for i, nd in enumerate(nodes)}
    w = np.array([float(G.nodes[nd].get("weight", 1.0)) for nd in nodes])

    apsp, diam = _apsp_and_diameter(G)
    bigM = diam + 1

    d = np.full((n, n), bigM, dtype=float)
    for u in nodes:
        ui = idx[u]
        d[ui, ui] = 0
        if u in apsp:
            for v, dv in apsp[u].items():
                if v in idx:
                    d[ui, idx[v]] = dv

    def _y_col(i: int, j: int) -> int:
        return n + i * n + j

    z_col = n + n * n

    t0 = time.perf_counter()

    h = highs.Highs()
    h.silent()
    h.setOptionValue("time_limit", time_limit)

    # --- Variables ---
    for j in range(n):  # x_j binary
        h.addVar(0.0, 1.0)
        h.changeColIntegrality(j, highs.HighsVarType.kInteger)
    for _ in range(n * n):  # y_ij continuous [0,1]
        h.addVar(0.0, 1.0)
    h.addVar(0.0, 1e30)  # z

    # --- Objective: minimise  α·(1 - Σw·x/w_ref) + (1-α)·z/diam ---
    h.changeObjectiveSense(highs.ObjSense.kMinimize)
    for j in range(n):
        h.changeColCost(j, -alpha * float(w[j]) / w_ref)
    h.changeColCost(z_col, (1.0 - alpha) / diam)

    # --- Cardinality: Σ x_j ≤ k ---
    h.addRow(-1e30, float(k), n, list(range(n)), [1.0] * n)

    # --- Assignment: Σ_j y_ij == 1  ∀i ---
    for i in range(n):
        cols = [_y_col(i, j) for j in range(n)]
        h.addRow(1.0, 1.0, n, cols, [1.0] * n)

    # --- Linking: y_ij ≤ x_j  →  y_ij - x_j ≤ 0  ∀i,j ---
    for i in range(n):
        for j in range(n):
            h.addRow(-1e30, 0.0, 2, [_y_col(i, j), j], [1.0, -1.0])

    # --- Max coverage: Σ_j d_ij·y_ij - M·x_i - z ≤ 0  ∀i ---
    for i in range(n):
        cols = [_y_col(i, j) for j in range(n)] + [i, z_col]
        vals = [float(d[i, j]) for j in range(n)] + [-float(bigM), -1.0]
        h.addRow(-1e30, 0.0, len(cols), cols, vals)

    h.run()
    elapsed = time.perf_counter() - t0

    sol = h.getSolution()
    if not sol.value_valid:
        raise RuntimeError("HiGHS MinUC1Cost: no feasible solution")

    xv = sol.col_value
    selected = [nodes[j] for j in range(n) if xv[j] > 0.5]
    sel_w = sum(float(w[j]) for j in range(n) if xv[j] > 0.5)
    z_val = xv[z_col]
    cost = alpha * (1.0 - sel_w / w_ref) + (1.0 - alpha) * z_val / diam

    log.info(
        "HiGHS MinUC1Cost: n=%d k=%d -> %d sensors, cost=%.4f in %.1fs",
        n, k, len(selected), cost, elapsed,
    )
    return selected, cost


def solve_min_normalized_cost_highs(
    G: nx.Graph,
    k: int,
    alpha: float = 0.5,
    time_limit: float = 600.0,
) -> tuple[list, float]:
    """Minimise normalised placement cost via HiGHS ILP — no independence.

    Cost(S) = α·(1 - Σw(S)/top_k) + (1-α)·mean_dist/diam

    Uses assignment variables y_ij.

    Column layout:
        [0..n)       x_j   binary
        [n..n+n²)    y_ij  continuous [0,1]

    Returns:
        ``(selected_nodes, cost_value)``
    """
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return [], 1.0

    idx = {nd: i for i, nd in enumerate(nodes)}
    w = np.array([float(G.nodes[nd].get("weight", 1.0)) for nd in nodes])
    top_k = float(np.sort(w)[::-1][:k].sum())
    if top_k <= 0:
        top_k = 1.0

    apsp, diam = _apsp_and_diameter(G)

    d = np.full((n, n), diam + 1, dtype=float)
    for u in nodes:
        ui = idx[u]
        d[ui, ui] = 0
        if u in apsp:
            for v, dv in apsp[u].items():
                if v in idx:
                    d[ui, idx[v]] = dv

    def _y_col(i: int, j: int) -> int:
        return n + i * n + j

    t0 = time.perf_counter()

    h = highs.Highs()
    h.silent()
    h.setOptionValue("time_limit", time_limit)

    for j in range(n):  # x_j binary
        h.addVar(0.0, 1.0)
        h.changeColIntegrality(j, highs.HighsVarType.kInteger)
    for _ in range(n * n):  # y_ij continuous [0,1]
        h.addVar(0.0, 1.0)

    # Objective: min  α·(1-Σw·x/top_k) + (1-α)/(n·diam) · Σ d_ij·y_ij
    h.changeObjectiveSense(highs.ObjSense.kMinimize)
    for j in range(n):
        h.changeColCost(j, -alpha * float(w[j]) / top_k)
    for i in range(n):
        for j in range(n):
            h.changeColCost(_y_col(i, j), (1.0 - alpha) * float(d[i, j]) / (n * diam))

    h.addRow(-1e30, float(k), n, list(range(n)), [1.0] * n)

    for i in range(n):
        cols = [_y_col(i, j) for j in range(n)]
        h.addRow(1.0, 1.0, n, cols, [1.0] * n)

    for i in range(n):
        for j in range(n):
            h.addRow(-1e30, 0.0, 2, [_y_col(i, j), j], [1.0, -1.0])

    h.run()
    elapsed = time.perf_counter() - t0

    sol = h.getSolution()
    if not sol.value_valid:
        raise RuntimeError("HiGHS MinNormCost: no feasible solution")

    xv = sol.col_value
    selected = [nodes[j] for j in range(n) if xv[j] > 0.5]
    sel_w = sum(float(w[j]) for j in range(n) if xv[j] > 0.5)
    total_dist = sum(
        float(d[i, j]) * xv[_y_col(i, j)]
        for i in range(n) for j in range(n)
    )
    cost = alpha * (1.0 - sel_w / top_k) + (1.0 - alpha) * total_dist / (n * diam)

    log.info(
        "HiGHS MinNormCost: n=%d k=%d -> %d sensors, cost=%.4f in %.1fs",
        n, k, len(selected), cost, elapsed,
    )
    return selected, cost

