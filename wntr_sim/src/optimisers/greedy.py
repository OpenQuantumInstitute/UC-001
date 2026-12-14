"""Greedy submodular maximisation for weighted leak detection coverage."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def greedy_placement(
    A_dict: dict[str, pd.DataFrame],
    k: int,
    bin_weights: dict[str, float] | None = None,
    candidate_nodes: list[str] | None = None,
    verbose: bool = False,
) -> tuple[list[str], pd.Series]:
    """Greedy submodular maximisation (1 − 1/e approximation).

    Args:
        A_dict: Binary detectability matrices per bin (sensor × leak_node).
        k: Sensor budget.
        bin_weights: Per-bin importance weights.
        candidate_nodes: Restrict sensor placement to this subset.
        verbose: Log per-step info.

    Returns:
        placement: Ordered list of k selected node names.
        gains: pd.Series mapping each selected node to its marginal gain.
    """
    if bin_weights is None:
        bin_weights = {"tiny": 3.0, "small": 2.0, "medium": 1.0, "large": 0.5}

    any_A = next(iter(A_dict.values()))
    all_sensor_nodes = any_A.index.tolist()
    leak_nodes = any_A.columns.tolist()
    n_leaks = len(leak_nodes)

    if candidate_nodes is not None:
        sensor_pool = [n for n in candidate_nodes if n in set(all_sensor_nodes)]
    else:
        sensor_pool = all_sensor_nodes

    total_w = sum(bin_weights.get(b, 1.0) for b in A_dict)
    w_per_leak = 1.0 / n_leaks if n_leaks > 0 else 0.0

    # Preserve bin-specific structure instead of collapsing all bins into a
    # single weighted matrix. This keeps the greedy objective aligned with the
    # MILP objective and rewards sensors that complement each other across bins.
    A_by_bin = {b: A_dict[b].loc[sensor_pool] for b in A_dict}
    covered_by_bin: dict[str, np.ndarray] = {
        b: np.zeros(n_leaks, dtype=float) for b in A_dict
    }

    placement: list[str] = []
    gains_dict: dict[str, float] = {}
    placed_set: set[str] = set()

    for step in range(k):
        best_node: str | None = None
        best_gain = -np.inf

        for node in sensor_pool:
            if node in placed_set:
                continue

            gain = 0.0
            for bin_name, A_bin in A_by_bin.items():
                row = A_bin.loc[node].values.astype(float)
                new_cov = np.maximum(covered_by_bin[bin_name], row)
                gain += (
                    float(new_cov.sum() - covered_by_bin[bin_name].sum())
                    * w_per_leak
                    * (bin_weights.get(bin_name, 1.0) / total_w)
                )

            if gain > best_gain:
                best_gain = gain
                best_node = node

        if best_node is None or best_gain <= 0:
            log.info("  Greedy: early stop at step %d (no gain)", step + 1)
            break

        placement.append(best_node)
        gains_dict[best_node] = best_gain
        placed_set.add(best_node)

        for bin_name, A_bin in A_by_bin.items():
            row = A_bin.loc[best_node].values.astype(float)
            covered_by_bin[bin_name] = np.maximum(covered_by_bin[bin_name], row)

        if verbose:
            total_cov = 0.0
            for bin_name in A_by_bin:
                total_cov += (
                    float(covered_by_bin[bin_name].sum())
                    * w_per_leak
                    * (bin_weights.get(bin_name, 1.0) / total_w)
                )
            log.info("  Greedy step %d/%d: %s  gain=%.4f  total_cov=%.4f",
                     step + 1, k, best_node, best_gain, total_cov)

    total_cov = 0.0
    for bin_name in A_by_bin:
        total_cov += (
            float(covered_by_bin[bin_name].sum())
            * w_per_leak
            * (bin_weights.get(bin_name, 1.0) / total_w)
        )

    log.info("Greedy placement: k=%d  selected %d sensors  weighted_cov=%.4f",
             k, len(placement), total_cov)
    return placement, pd.Series(gains_dict)


def greedy_coverage_sweep(
    A_dict: dict[str, pd.DataFrame],
    k_max: int,
    bin_weights: dict[str, float] | None = None,
) -> list[dict]:
    """Sweep k from 1 to k_max and record weighted TP rate at each k.

    Returns list of {"k": int, "weighted_tp_rate": float, "placement": list}.
    """
    if bin_weights is None:
        bin_weights = {"tiny": 3.0, "small": 2.0, "medium": 1.0, "large": 0.5}

    any_A = next(iter(A_dict.values()))
    leak_nodes = any_A.columns.tolist()
    n_leaks = len(leak_nodes)
    total_w = sum(bin_weights.get(b, 1.0) for b in A_dict)

    records = []
    for k in range(1, k_max + 1):
        placement, _ = greedy_placement(A_dict, k, bin_weights=bin_weights, verbose=False)
        if not placement:
            records.append({"k": k, "weighted_tp_rate": 0.0, "placement": []})
            continue

        # Compute weighted TP rate for this placement
        total_tp_weighted = 0.0
        for b, A in A_dict.items():
            placed_rows = A.loc[[s for s in placement if s in A.index]]
            detected = placed_rows.any(axis=0).sum()
            total_tp_weighted += (detected / n_leaks) * (bin_weights.get(b, 1.0) / total_w)

        records.append({
            "k": k,
            "weighted_tp_rate": round(total_tp_weighted, 6),
            "placement": placement,
        })
        log.info("  Coverage sweep k=%d: weighted_tp_rate=%.4f", k, total_tp_weighted)

    return records
