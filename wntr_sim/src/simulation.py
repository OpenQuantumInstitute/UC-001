"""Evaluate sensor placements using the pre-computed S matrix and thresholds.

Detection model:
    A_b[i, j] = 1  iff  q_b * S[i, j] > τ(i)
    where q_b is the representative flow rate for bin b (m³/s).
    
    A placement P detects leak at j in bin b  iff  ∃ i ∈ P: A_b[i, j] = 1.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Must match sensitivity.py UNIT_LEAK_M3S — the probe flow used to build the S matrix
UNIT_LEAK_M3S = 0.001   # 1 L/s

# Representative flow rate for each bin (geometric mean of bin bounds) in m³/s
BIN_Q_REPRESENTATIVE: dict[str, float] = {
    "tiny":   np.sqrt(0.00005 * 0.0002),   # ~0.0001 m³/s = 0.1 L/s
    "small":  np.sqrt(0.0002 * 0.001),     # ~0.00045 m³/s ≈ 0.45 L/s
    "medium": np.sqrt(0.001 * 0.005),      # ~0.00224 m³/s ≈ 2.24 L/s
    "large":  np.sqrt(0.005 * 0.05),       # ~0.01581 m³/s ≈ 15.8 L/s
}


def resolve_bin_q(
    bin_q: dict[str, float | list[float] | tuple[float, float]] | None,
    representative_mode: str = "geomean",
) -> dict[str, float]:
    """Resolve configured bin ranges to one representative flow per bin.

    Supported modes:
      - "geomean": geometric mean of [low, high]
      - "upper":   upper end of the bin
      - "lower":   lower end of the bin

    If values are already numeric scalars they are passed through unchanged.
    """
    if bin_q is None:
        return dict(BIN_Q_REPRESENTATIVE)

    resolved: dict[str, float] = {}
    mode = str(representative_mode).lower()
    for bin_name, value in bin_q.items():
        if isinstance(value, (int, float, np.floating)):
            resolved[bin_name] = float(value)
            continue

        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(
                f"Invalid bin specification for {bin_name}: {value!r}. "
                "Expected scalar or [low, high]."
            )

        low = float(value[0])
        high = float(value[1])
        if low <= 0 or high <= 0 or high < low:
            raise ValueError(
                f"Invalid leak-bin bounds for {bin_name}: [{low}, {high}]"
            )

        if mode == "geomean":
            resolved[bin_name] = float(np.sqrt(low * high))
        elif mode == "upper":
            resolved[bin_name] = high
        elif mode == "lower":
            resolved[bin_name] = low
        else:
            raise ValueError(
                f"Unknown representative_mode={representative_mode!r}; "
                "use one of {'geomean', 'upper', 'lower'}."
            )

    return resolved


@dataclass
class PlacementEvalResult:
    """Result of evaluating one placement against S/τ."""
    source: str
    k: int
    k_mismatch: bool
    sensors: list[str]
    n_sensors: int
    n_junctions: int
    # Per-bin metrics
    tp_by_bin: dict[str, int] = field(default_factory=dict)     # true positives
    fn_by_bin: dict[str, int] = field(default_factory=dict)     # false negatives
    tp_rate_by_bin: dict[str, float] = field(default_factory=dict)
    weighted_tp_rate: float = 0.0
    # Metadata
    n_unobservable: int = 0
    n_invalid_sensors: int = 0


def build_detectability_matrices(
    S: pd.DataFrame,
    tau: pd.Series,
    unobservable_nodes: list[str],
    bin_q: dict[str, float] | None = None,
    representative_mode: str = "geomean",
) -> dict[str, pd.DataFrame]:
    """Build binary detectability matrix A_b[sensor, leak] for each bin b.
    
    Returns:
        dict: bin_name → DataFrame(sensor_nodes × observable_leak_nodes) ∈ {0, 1}
    """
    bin_q_resolved = resolve_bin_q(bin_q, representative_mode=representative_mode)

    unobs_set = set(unobservable_nodes)
    all_nodes = S.index.tolist()
    observable_leak = [n for n in S.columns if n not in unobs_set]

    tau_aligned = tau.reindex(all_nodes)

    A_dict: dict[str, pd.DataFrame] = {}
    for bin_name, q in bin_q_resolved.items():
        # S[i,j] = ΔP (mH₂O) for UNIT_LEAK_M3S probe; scale to actual q
        scale = q / UNIT_LEAK_M3S
        signal = S.loc[all_nodes, observable_leak] * scale
        A = signal.gt(tau_aligned, axis=0).astype(int)
        A_dict[bin_name] = A

    return A_dict


def find_unobservable_nodes(
    S: pd.DataFrame,
    min_signal: float = 1e-6,
) -> list[str]:
    """Nodes whose maximum signal across all sensors is below min_signal."""
    max_col = S.max(axis=0)
    return max_col[max_col < min_signal].index.tolist()


def evaluate_placement(
    placement_dict: dict,
    S: pd.DataFrame,
    tau: pd.Series,
    unobservable_nodes: list[str],
    bin_q: dict[str, float] | None = None,
    bin_weights: dict[str, float] | None = None,
    derived_k: int = 0,
    representative_mode: str = "geomean",
) -> PlacementEvalResult:
    """Evaluate one placement against S matrix and thresholds."""
    if bin_q is None:
        bin_q = BIN_Q_REPRESENTATIVE
    if bin_weights is None:
        bin_weights = {"tiny": 3.0, "small": 2.0, "medium": 1.0, "large": 0.5}

    source = placement_dict["source"]
    k_folder = placement_dict["k"]
    sensors = placement_dict["nodes"]
    k_mismatch = placement_dict.get("k_mismatch", False)

    all_junctions = S.index.tolist()
    n_junctions = len(all_junctions)

    # Validate sensors against junctions
    valid_sensors = [s for s in sensors if s in set(all_junctions)]
    n_invalid = len(sensors) - len(valid_sensors)
    if n_invalid:
        log.warning("  %s: %d sensors not in junction list (ignored)", source, n_invalid)

    A_dict = build_detectability_matrices(
        S, tau, unobservable_nodes, bin_q,
        representative_mode=representative_mode,
    )
    observable_leak = list(next(iter(A_dict.values())).columns)
    n_observable = len(observable_leak)

    # For each bin: count TP (detectable by at least one sensor in placement)
    tp_by_bin: dict[str, int] = {}
    fn_by_bin: dict[str, int] = {}
    tp_rate_by_bin: dict[str, float] = {}

    for bin_name, A in A_dict.items():
        placed_rows = A.loc[[s for s in valid_sensors if s in A.index]]
        # A leak node j is detected if any sensor row has A[sensor, j] = 1
        detected = placed_rows.any(axis=0)  # pd.Series over observable_leak
        tp = int(detected.sum())
        fn = n_observable - tp
        tp_by_bin[bin_name] = tp
        fn_by_bin[bin_name] = fn
        tp_rate_by_bin[bin_name] = tp / n_observable if n_observable > 0 else 0.0

    # Weighted TP rate
    total_w = sum(bin_weights.get(b, 1.0) for b in A_dict)
    weighted_tp = sum(
        tp_rate_by_bin[b] * bin_weights.get(b, 1.0)
        for b in A_dict
    ) / total_w

    return PlacementEvalResult(
        source=source,
        k=k_folder,
        k_mismatch=k_mismatch,
        sensors=valid_sensors,
        n_sensors=len(valid_sensors),
        n_junctions=n_junctions,
        tp_by_bin=tp_by_bin,
        fn_by_bin=fn_by_bin,
        tp_rate_by_bin=tp_rate_by_bin,
        weighted_tp_rate=weighted_tp,
        n_unobservable=len(unobservable_nodes),
        n_invalid_sensors=n_invalid,
    )
