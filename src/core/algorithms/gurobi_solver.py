"""ILP solver for Maximum Weight Independent Set (MWIS) using Gurobi.

Uses gurobipy as the backend solver. Requires a valid Gurobi licence
(the free academic/restricted-size licence works for graphs up to ~2000
variables).

Entry points:

    solve_mwis_gurobi(nx_graph, k=None, time_limit=300.0)
        Solve MWIS (or at-most-k MWIS) on a plain NetworkX graph.

    solve_min_uc1_cost_gurobi(nx_graph, k, w_ref, alpha, time_limit)
        Minimise UC1 cost (Eq. 8) — p-center-like placement.

    solve_min_normalized_cost_gurobi(nx_graph, k, alpha, time_limit)
        Minimise normalized placement cost — p-median-like placement.

Formulation (MWIS)::

    maximize  Σ w_i · x_i
    s.t.      x_u + x_v ≤ 1   ∀ (u,v) ∈ E   (independence)
              Σ x_i    ≤ k                    (cardinality; only if k given)
              x_i ∈ {0, 1}
"""
from __future__ import annotations

import logging
import time

import numpy as np
import networkx as nx

log = logging.getLogger("gurobi_solver")


def solve_mwis_gurobi(
    nx_graph: nx.Graph,
    k: int | None = None,
    time_limit: float = 300.0,
) -> tuple[list, float]:
    """Solve Maximum Weight Independent Set via Gurobi.

    Args:
        nx_graph: Graph with optional ``'weight'`` node attributes (default 1.0).
        k:        Maximum number of nodes to select (``None`` = unconstrained).
        time_limit: Solver time limit in seconds.

    Returns:
        ``(selected_nodes, total_weight)``

    Raises:
        RuntimeError: If Gurobi fails to produce an optimal/feasible solution.
        ImportError:  If gurobipy is not installed.
    """
    import gurobipy as gp  # deferred import
    from gurobipy import GRB

    nodes = list(nx_graph.nodes())
    if not nodes:
        return [], 0.0

    weights = {n: float(nx_graph.nodes[n].get("weight", 1.0)) for n in nodes}

    # Build model
    model = gp.Model("MWIS")
    model.Params.OutputFlag = 0  # suppress console output
    model.Params.TimeLimit = time_limit

    # Binary decision variables
    x = model.addVars(nodes, vtype=GRB.BINARY, name="x")

    # Objective: maximise total weight
    model.setObjective(
        gp.quicksum(weights[n] * x[n] for n in nodes),
        GRB.MAXIMIZE,
    )

    # Independence constraints
    for u, v in nx_graph.edges():
        model.addConstr(x[u] + x[v] <= 1)

    # Optional cardinality constraint
    if k is not None:
        model.addConstr(gp.quicksum(x[n] for n in nodes) <= k)

    t0 = time.perf_counter()
    model.optimize()
    elapsed = time.perf_counter() - t0

    status = model.Status
    log.info(
        "Gurobi solve: n=%d, edges=%d, k=%s -> status=%d in %.3fs",
        len(nodes), nx_graph.number_of_edges(), k, status, elapsed,
    )

    if status not in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
        raise RuntimeError(
            f"Gurobi returned non-optimal status {status} "
            f"for graph with {len(nodes)} nodes."
        )

    selected = [n for n in nodes if x[n].X > 0.5]
    total_weight = sum(weights[n] for n in selected)
    log.debug(
        "Gurobi solution: %d nodes selected, total_weight=%.4f",
        len(selected), total_weight,
    )
    return selected, total_weight


# ---------------------------------------------------------------------------
# Cost-function-minimising sensor placement (no independence constraint)
# ---------------------------------------------------------------------------


def _apsp_and_diameter(nx_graph: nx.Graph) -> tuple[dict, int]:
    """All-pairs shortest path lengths and diameter."""
    if nx.is_connected(nx_graph):
        apsp = dict(nx.all_pairs_shortest_path_length(nx_graph))
    else:
        lcc = max(nx.connected_components(nx_graph), key=len)
        apsp = dict(nx.all_pairs_shortest_path_length(nx_graph.subgraph(lcc)))
    diam = max((max(dd.values()) for dd in apsp.values()), default=1)
    return apsp, max(diam, 1)


def solve_min_uc1_cost_gurobi(
    nx_graph: nx.Graph,
    k: int,
    w_ref: float,
    alpha: float = 0.5,
    time_limit: float = 600.0,
) -> tuple[list, float]:
    """Minimise UC1 cost (Eq. 8) via Gurobi ILP — no independence constraint.

    Cost(S) = α·(1 - Σw(S)/w_ref) + (1-α)·max_{u∉S} min_{v∈S} d(u,v)/diam

    Uses assignment variables y_ij ∈ [0,1] (continuous, integral at optimality)
    to correctly model the min-distance from each node to its nearest sensor.

    Args:
        nx_graph: Graph with ``'weight'`` node attributes.
        k: Maximum number of sensors to place.
        w_ref: Weight reference (e.g. optimal MWIS weight).
        alpha: Weight / coverage trade-off.
        time_limit: Solver time limit (seconds).

    Returns:
        ``(selected_nodes, cost_value)``
    """
    import gurobipy as gp
    from gurobipy import GRB

    nodes = list(nx_graph.nodes())
    n = len(nodes)
    if n == 0:
        return [], 1.0

    idx = {nd: i for i, nd in enumerate(nodes)}
    w = np.array([float(nx_graph.nodes[nd].get("weight", 1.0)) for nd in nodes])

    apsp, diam = _apsp_and_diameter(nx_graph)
    bigM = diam + 1

    d = np.full((n, n), bigM, dtype=float)
    for u in nodes:
        ui = idx[u]
        d[ui, ui] = 0
        if u in apsp:
            for v, dist_val in apsp[u].items():
                if v in idx:
                    d[ui, idx[v]] = dist_val

    t0 = time.perf_counter()

    model = gp.Model("MinUC1Cost")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit

    x = model.addVars(n, vtype=GRB.BINARY, name="x")
    y = model.addVars(n, n, lb=0.0, ub=1.0, name="y")
    z = model.addVar(lb=0.0, name="z")

    # Cardinality
    model.addConstr(gp.quicksum(x[j] for j in range(n)) <= k)

    # Assignment: each node assigned to exactly one sensor
    for i in range(n):
        model.addConstr(gp.quicksum(y[i, j] for j in range(n)) == 1)

    # Linking: can only assign to open sensors
    for i in range(n):
        for j in range(n):
            model.addConstr(y[i, j] <= x[j])

    # Max coverage: z ≥ dist_to_sensor(i) for unselected nodes
    for i in range(n):
        model.addConstr(
            z >= gp.quicksum(d[i, j] * y[i, j] for j in range(n)) - bigM * x[i]
        )

    w_term = alpha * (1.0 - gp.quicksum(float(w[j]) * x[j] for j in range(n)) / w_ref)
    cov_term = (1.0 - alpha) * z / diam
    model.setObjective(w_term + cov_term, GRB.MINIMIZE)

    model.optimize()
    elapsed = time.perf_counter() - t0

    acceptable = (GRB.OPTIMAL, GRB.SUBOPTIMAL, GRB.TIME_LIMIT)
    if model.Status not in acceptable or model.SolCount == 0:
        raise RuntimeError(f"Gurobi MinUC1Cost: status {model.Status}")

    if model.Status == GRB.TIME_LIMIT:
        log.info(
            "Gurobi MinUC1Cost: time limit hit (%.1fs) — returning best incumbent",
            elapsed,
        )

    selected = [nodes[j] for j in range(n) if x[j].X > 0.5]
    log.info(
        "Gurobi MinUC1Cost: n=%d k=%d -> %d sensors, cost=%.4f in %.1fs",
        n, k, len(selected), model.ObjVal, elapsed,
    )
    return selected, float(model.ObjVal)


def solve_min_normalized_cost_gurobi(
    nx_graph: nx.Graph,
    k: int,
    alpha: float = 0.5,
    time_limit: float = 600.0,
) -> tuple[list, float]:
    """Minimise normalised placement cost via Gurobi ILP — no independence.

    Cost(S) = α·(1 - Σw(S)/top_k) + (1-α)·mean_dist/diam

    Uses assignment variables y_ij to model distance-to-nearest-sensor.

    Returns:
        ``(selected_nodes, cost_value)``
    """
    import gurobipy as gp
    from gurobipy import GRB

    nodes = list(nx_graph.nodes())
    n = len(nodes)
    if n == 0:
        return [], 1.0

    idx = {nd: i for i, nd in enumerate(nodes)}
    w = np.array([float(nx_graph.nodes[nd].get("weight", 1.0)) for nd in nodes])
    top_k = float(np.sort(w)[::-1][:k].sum())
    if top_k <= 0:
        top_k = 1.0

    apsp, diam = _apsp_and_diameter(nx_graph)

    d = np.full((n, n), diam + 1, dtype=float)
    for u in nodes:
        ui = idx[u]
        d[ui, ui] = 0
        if u in apsp:
            for v, dist_val in apsp[u].items():
                if v in idx:
                    d[ui, idx[v]] = dist_val

    t0 = time.perf_counter()

    model = gp.Model("MinNormCost")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit

    x = model.addVars(n, vtype=GRB.BINARY, name="x")
    y = model.addVars(n, n, lb=0.0, ub=1.0, name="y")

    model.addConstr(gp.quicksum(x[j] for j in range(n)) <= k)

    for i in range(n):
        model.addConstr(gp.quicksum(y[i, j] for j in range(n)) == 1)

    for i in range(n):
        for j in range(n):
            model.addConstr(y[i, j] <= x[j])

    w_term = alpha * (1.0 - gp.quicksum(float(w[j]) * x[j] for j in range(n)) / top_k)
    cov_term = (1.0 - alpha) / (n * diam) * gp.quicksum(
        d[i, j] * y[i, j] for i in range(n) for j in range(n)
    )
    model.setObjective(w_term + cov_term, GRB.MINIMIZE)

    model.optimize()
    elapsed = time.perf_counter() - t0

    acceptable = (GRB.OPTIMAL, GRB.SUBOPTIMAL, GRB.TIME_LIMIT)
    if model.Status not in acceptable or model.SolCount == 0:
        raise RuntimeError(f"Gurobi MinNormCost: status {model.Status}")

    if model.Status == GRB.TIME_LIMIT:
        log.info(
            "Gurobi MinNormCost: time limit hit (%.1fs) — returning best incumbent",
            elapsed,
        )

    selected = [nodes[j] for j in range(n) if x[j].X > 0.5]
    log.info(
        "Gurobi MinNormCost: n=%d k=%d -> %d sensors, cost=%.4f in %.1fs",
        n, k, len(selected), model.ObjVal, elapsed,
    )
    return selected, float(model.ObjVal)
