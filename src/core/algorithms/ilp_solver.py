"""ILP solver for Maximum Weight Independent Set (MWIS).

Uses PuLP with the CBC backend to solve MWIS on a NetworkX graph.

Formulation::

    maximize  Σ w_i · x_i
    s.t.      x_u + x_v ≤ 1   ∀ (u,v) ∈ E   (independence)
              Σ x_i    ≤ k                    (cardinality; only if k given)
              x_i ∈ {0, 1}

"""
from __future__ import annotations

import logging
import time

import networkx as nx

log = logging.getLogger("ilp_solver")


def solve_mwis_ilp(
    nx_graph: nx.Graph,
    k: int | None = None,
) -> tuple[list[int], float]:
    """Solve Maximum Weight Independent Set via PuLP/CBC.

    Args:
        nx_graph: Graph with ``'weight'`` node attributes.  Any node without a
                  weight attribute defaults to 1.0.
        k:        Maximum number of nodes to select (``None`` = unconstrained).

    Returns:
        ``(selected_nodes, total_weight)`` where ``selected_nodes`` is a list of
        node IDs with decision variable x_i = 1.

    Raises:
        RuntimeError: If CBC fails to produce an optimal solution.
        ImportError:  If PuLP is not installed.
    """
    import pulp  # deferred: optional dependency

    nodes = list(nx_graph.nodes())
    if not nodes:
        return [], 0.0

    weights = {n: float(nx_graph.nodes[n].get("weight", 1.0)) for n in nodes}

    # Sanitise variable names: PuLP requires alphanumeric names
    var_name: dict = {n: f"x_{i}" for i, n in enumerate(nodes)}

    prob = pulp.LpProblem("MWIS", pulp.LpMaximize)
    x = {n: pulp.LpVariable(var_name[n], cat="Binary") for n in nodes}

    # Objective
    prob += pulp.lpSum(weights[n] * x[n] for n in nodes), "objective"

    # Independence constraints: x_u + x_v <= 1 for every edge
    for idx, (u, v) in enumerate(nx_graph.edges()):
        prob += x[u] + x[v] <= 1, f"edge_{idx}"

    # Optional cardinality constraint: sum(x_i) <= k
    if k is not None:
        prob += pulp.lpSum(x[n] for n in nodes) <= k, "cardinality"

    t0 = time.perf_counter()
    solver = pulp.PULP_CBC_CMD(msg=0)
    prob.solve(solver)
    elapsed = time.perf_counter() - t0

    status = pulp.LpStatus[prob.status]
    log.info(
        "ILP solve: n=%d, edges=%d, k=%s -> status=%s in %.3fs",
        len(nodes), nx_graph.number_of_edges(), k, status, elapsed,
    )

    if status not in ("Optimal",):
        raise RuntimeError(
            f"ILP solver returned non-optimal status '{status}' "
            f"for graph with {len(nodes)} nodes."
        )

    selected = [
        n for n in nodes
        if pulp.value(x[n]) is not None and pulp.value(x[n]) > 0.5
    ]
    total_weight = sum(weights[n] for n in selected)
    log.debug(
        "ILP solution: %d nodes selected, total_weight=%.4f",
        len(selected), total_weight,
    )
    return selected, total_weight
