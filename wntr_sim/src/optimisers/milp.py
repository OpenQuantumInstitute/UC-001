"""Weighted maximum coverage MILP via PuLP/CBC."""
from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)

DEFAULT_TIME_LIMIT = 300  # seconds


def milp_placement(
    A_dict: dict[str, pd.DataFrame],
    k: int,
    bin_weights: dict[str, float] | None = None,
    candidate_nodes: list[str] | None = None,
    time_limit_sec: int = DEFAULT_TIME_LIMIT,
    verbose: bool = False,
) -> tuple[list[str], float]:
    """Weighted max-coverage MILP.

    Solves:
        max  Σ_b Σ_j  (w_b / W_total) * y_b[j]
        s.t. Σ_i x[i]           ≤ k
             y_b[j]  ≤ Σ_i A_b[i,j] * x[i]  ∀ b, j
             x, y ∈ {0, 1}

    Returns (placement_nodes, objective_value).
    """
    try:
        import pulp
    except ImportError as e:
        raise ImportError("PuLP required: pip install pulp") from e

    if bin_weights is None:
        bin_weights = {"tiny": 3.0, "small": 2.0, "medium": 1.0, "large": 0.5}

    any_A = next(iter(A_dict.values()))
    all_sensor_nodes = any_A.index.tolist()
    leak_nodes = any_A.columns.tolist()

    if candidate_nodes is not None:
        sensor_nodes = [n for n in candidate_nodes if n in set(all_sensor_nodes)]
    else:
        sensor_nodes = all_sensor_nodes

    total_w = sum(bin_weights.get(b, 1.0) for b in A_dict)
    n_leaks = len(leak_nodes)

    prob = pulp.LpProblem("WaterLeakSensorPlacement", pulp.LpMaximize)

    x = {i: pulp.LpVariable(f"x_{i}", cat="Binary") for i in sensor_nodes}
    y = {
        (b, j): pulp.LpVariable(f"y_{b}_{j}", cat="Binary")
        for b in A_dict
        for j in leak_nodes
    }

    # Objective: maximise weighted detection across bins
    prob += pulp.lpSum(
        (bin_weights.get(b, 1.0) / total_w / n_leaks) * y[(b, j)]
        for b in A_dict
        for j in leak_nodes
    )

    # Budget constraint
    prob += pulp.lpSum(x[i] for i in sensor_nodes) <= k

    # Coverage constraints: y[b,j] ≤ sum_{i: A_b[i,j]=1} x[i]
    for b, A in A_dict.items():
        for j in leak_nodes:
            covering = A.index[A[j] == 1].tolist()
            covering = [i for i in covering if i in set(sensor_nodes)]
            if not covering:
                prob += y[(b, j)] == 0
            else:
                prob += y[(b, j)] <= pulp.lpSum(x[i] for i in covering)

    solver = pulp.PULP_CBC_CMD(timeLimit=time_limit_sec, msg=1 if verbose else 0)
    prob.solve(solver)

    if verbose:
        log.info("MILP status: %s  objective: %.6f",
                 pulp.LpStatus[prob.status], pulp.value(prob.objective) or 0.0)

    placement = [
        i for i in sensor_nodes
        if pulp.value(x[i]) is not None and pulp.value(x[i]) > 0.5
    ]
    obj = float(pulp.value(prob.objective) or 0.0)

    log.info("MILP placement: k=%d  selected %d sensors  objective=%.4f",
             k, len(placement), obj)
    return placement, obj
