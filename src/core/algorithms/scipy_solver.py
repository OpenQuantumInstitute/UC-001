from __future__ import annotations

import logging
import time

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import dok_matrix

log = logging.getLogger("scipy_solver")




def solve_osp_at_most_k_mwis(G: nx.Graph, k: int):
    """
    Solves the 'at most k'-MWIS problem for Optimal Sensor Placement 
    using the SciPy MILP solver.
    """
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    
    # 1. Objective Function Setup
    # SciPy's milp minimizes by default. To maximize the utility (weights), 
    # we negate the weights.
    weights = np.array([G.nodes[node].get('weight', 1.0) for node in nodes])
    c = -weights 

    # 2. Constraint Matrix Setup
    num_edges = G.number_of_edges()
    # Matrix A will have (num_edges + 1) rows and n columns
    A = dok_matrix((num_edges + 1, n), dtype=int)
    
    # Arrays to hold the lower and upper bounds for each constraint row
    lb_constraints = np.zeros(num_edges + 1)
    ub_constraints = np.zeros(num_edges + 1)
    
    # --- Constraint A: Independence (No adjacent sensors) ---
    # For every edge (u, v), x_u + x_v <= 1
    for row_idx, (u, v) in enumerate(G.edges()):
        A[row_idx, node_to_idx[u]] = 1
        A[row_idx, node_to_idx[v]] = 1
        lb_constraints[row_idx] = -np.inf  # -infinity
        ub_constraints[row_idx] = 1.0      # up to 1
        
    # --- Constraint B: Relaxed Cardinality (At most k sensors) ---
    # sum(x_i) <= k
    A[num_edges, :] = 1
    lb_constraints[num_edges] = -np.inf  # THIS IS THE KEY CHANGE: -infinity
    ub_constraints[num_edges] = k        # up to k

    # Convert dictionary-of-keys matrix to Compressed Sparse Row for the solver
    constraints = LinearConstraint(A.tocsr(), lb_constraints, ub_constraints)

    # 3. Variable Bounds and Integrality
    # Ensure all x_i are between 0 and 1
    bounds = Bounds(0, 1)
    # 1 indicates integer variables (making them binary 0/1 due to the bounds above)
    integrality = np.ones(n)

    # 4. Execute the HiGHS Solver
    res = milp(c=c, constraints=constraints, integrality=integrality, bounds=bounds)

    # 5. Process Results
    if res.success:
        # Extract the node indices where the solver decided to place a sensor (x_i = 1)
        # We use > 0.5 to account for floating-point precision in the solver
        selected_indices = np.where(res.x > 0.5)[0]
        selected_nodes = [nodes[i] for i in selected_indices]
        
        # Reverse the negation to get the true maximum weight
        max_weight = -res.fun
        return selected_nodes, max_weight
    else:
        raise RuntimeError(f"Solver failed: {res.message}")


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


def solve_min_uc1_cost_scipy(
    G: nx.Graph,
    k: int,
    w_ref: float,
    alpha: float = 0.5,
    time_limit: float = 600.0,
) -> tuple[list, float]:
    """Minimise UC1 cost via SciPy MILP — no independence constraint.

    Cost(S) = α·(1 - Σw(S)/w_ref) + (1-α)·max_{u∉S} min_{v∈S} d(u,v)/diam

    Uses assignment variables y_ij (continuous, integral at optimality).

    Variable layout [x_0..x_{n-1}, y_{0,0}..y_{n-1,n-1}, z]:
        x_j ∈ {0,1}  (n binary)
        y_ij ∈ [0,1]  (n² continuous)
        z ≥ 0         (1 continuous)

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
    bigM = float(diam + 1)

    d = np.full((n, n), bigM)
    for u in nodes:
        ui = idx[u]
        d[ui, ui] = 0.0
        if u in apsp:
            for v, dv in apsp[u].items():
                if v in idx:
                    d[ui, idx[v]] = float(dv)

    def _y_col(i: int, j: int) -> int:
        return n + i * n + j

    z_col = n + n * n
    ncols = n + n * n + 1
    # Rows: 1 cardinality + n assignment + n² linking + n max-coverage
    nrows = 1 + n + n * n + n

    t0 = time.perf_counter()

    # Objective: min  -α·Σw·x/w_ref + (1-α)/diam·z  (constant +α ignored)
    c_obj = np.zeros(ncols)
    for j in range(n):
        c_obj[j] = -alpha * float(w[j]) / w_ref
    c_obj[z_col] = (1.0 - alpha) / diam

    A = dok_matrix((nrows, ncols), dtype=float)
    lb = np.full(nrows, -np.inf)
    ub = np.full(nrows, np.inf)

    row = 0

    # Cardinality: Σ x_j ≤ k
    for j in range(n):
        A[row, j] = 1.0
    ub[row] = float(k)
    row += 1

    # Assignment: Σ_j y_ij == 1  ∀i
    for i in range(n):
        for j in range(n):
            A[row, _y_col(i, j)] = 1.0
        lb[row] = 1.0
        ub[row] = 1.0
        row += 1

    # Linking: y_ij - x_j ≤ 0  ∀i,j
    for i in range(n):
        for j in range(n):
            A[row, _y_col(i, j)] = 1.0
            A[row, j] = -1.0
            ub[row] = 0.0
            row += 1

    # Max coverage: Σ_j d_ij·y_ij - M·x_i - z ≤ 0  ∀i
    for i in range(n):
        for j in range(n):
            A[row, _y_col(i, j)] = float(d[i, j])
        A[row, i] = -bigM
        A[row, z_col] = -1.0
        ub[row] = 0.0
        row += 1

    constraints = LinearConstraint(A.tocsr(), lb, ub)

    lo = np.concatenate([np.zeros(n), np.zeros(n * n), [0.0]])
    hi = np.concatenate([np.ones(n), np.ones(n * n), [np.inf]])
    bounds = Bounds(lo, hi)

    integ = np.concatenate([np.ones(n), np.zeros(n * n), [0.0]])

    options = {"time_limit": time_limit}
    res = milp(c=c_obj, constraints=constraints, integrality=integ,
               bounds=bounds, options=options)
    elapsed = time.perf_counter() - t0

    if not res.success:
        raise RuntimeError(f"SciPy MinUC1Cost: {res.message}")

    xv = res.x
    selected = [nodes[j] for j in range(n) if xv[j] > 0.5]
    sel_w = sum(float(w[j]) for j in range(n) if xv[j] > 0.5)
    z_val = xv[z_col]
    cost = alpha * (1.0 - sel_w / w_ref) + (1.0 - alpha) * z_val / diam

    log.info(
        "SciPy MinUC1Cost: n=%d k=%d -> %d sensors, cost=%.4f in %.1fs",
        n, k, len(selected), cost, elapsed,
    )
    return selected, cost


def solve_min_normalized_cost_scipy(
    G: nx.Graph,
    k: int,
    alpha: float = 0.5,
    time_limit: float = 600.0,
) -> tuple[list, float]:
    """Minimise normalised placement cost via SciPy MILP — no independence.

    Cost(S) = α·(1 - Σw(S)/top_k) + (1-α)·mean_dist/diam

    Uses assignment variables y_ij.

    Variable layout [x_0..x_{n-1}, y_{0,0}..y_{n-1,n-1}].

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
        d[ui, ui] = 0.0
        if u in apsp:
            for v, dv in apsp[u].items():
                if v in idx:
                    d[ui, idx[v]] = float(dv)

    def _y_col(i: int, j: int) -> int:
        return n + i * n + j

    ncols = n + n * n
    # Rows: 1 cardinality + n assignment + n² linking
    nrows = 1 + n + n * n

    t0 = time.perf_counter()

    # Objective: min  -α·Σw·x/top_k + (1-α)/(n·diam)·Σ d_ij·y_ij
    c_obj = np.zeros(ncols)
    for j in range(n):
        c_obj[j] = -alpha * float(w[j]) / top_k
    for i in range(n):
        for j in range(n):
            c_obj[_y_col(i, j)] = (1.0 - alpha) * float(d[i, j]) / (n * diam)

    A = dok_matrix((nrows, ncols), dtype=float)
    lb = np.full(nrows, -np.inf)
    ub = np.full(nrows, np.inf)

    row = 0

    for j in range(n):
        A[row, j] = 1.0
    ub[row] = float(k)
    row += 1

    for i in range(n):
        for j in range(n):
            A[row, _y_col(i, j)] = 1.0
        lb[row] = 1.0
        ub[row] = 1.0
        row += 1

    for i in range(n):
        for j in range(n):
            A[row, _y_col(i, j)] = 1.0
            A[row, j] = -1.0
            ub[row] = 0.0
            row += 1

    constraints = LinearConstraint(A.tocsr(), lb, ub)

    lo = np.concatenate([np.zeros(n), np.zeros(n * n)])
    hi = np.concatenate([np.ones(n), np.ones(n * n)])
    bounds = Bounds(lo, hi)

    integ = np.concatenate([np.ones(n), np.zeros(n * n)])

    options = {"time_limit": time_limit}
    res = milp(c=c_obj, constraints=constraints, integrality=integ,
               bounds=bounds, options=options)
    elapsed = time.perf_counter() - t0

    if not res.success:
        raise RuntimeError(f"SciPy MinNormCost: {res.message}")

    xv = res.x
    selected = [nodes[j] for j in range(n) if xv[j] > 0.5]
    sel_w = sum(float(w[j]) for j in range(n) if xv[j] > 0.5)
    total_dist = sum(
        float(d[i, j]) * xv[_y_col(i, j)]
        for i in range(n) for j in range(n)
    )
    cost = alpha * (1.0 - sel_w / top_k) + (1.0 - alpha) * total_dist / (n * diam)

    log.info(
        "SciPy MinNormCost: n=%d k=%d -> %d sensors, cost=%.4f in %.1fs",
        n, k, len(selected), cost, elapsed,
    )
    return selected, cost

