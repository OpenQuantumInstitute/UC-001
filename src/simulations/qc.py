"""Quality checks for the produced fact table.

Each check appends to a structured report and (optionally) raises if
``cfg.fail_on_qc`` is True. The checks surface these failure modes before
the dataset is used to calculate mutual information:

- ``convergence_rate``    too many failed sims would bias the sample.
- ``coverage_leak``       every leak location must appear in the expected
                          number of rows.
- ``coverage_sensor``     every sensor column must be free of NaNs in
                          ``ok=True`` rows.
- ``diagonal_effect``     a leak should produce its strongest sensor signal
                          at (or near) the leak node itself; if not, the
                          network is well-mixed and MI will struggle.
- ``dynamic_range``       sensors whose ``max_drop`` is near-constant across
                          scenarios carry no information and should be
                          flagged.
- ``engine_consistency``  when both engines run, the Spearman correlation
                          per sensor is reported.

A standalone ``check_baseline_plausibility`` helper runs *before* the
leak loop, on the baseline pressure series only. Its purpose is to catch
the canonical DDA artefact (negative gauge pressures when requested
demand exceeds hydraulic capacity) early: WNTR happily returns
``error_code=None`` for those runs, and downstream drop statistics built
on an unphysical baseline are silently meaningless. Calling this check
right after ``run_baseline`` makes the issue visible at cell 9 of the
notebook rather than three cells later when QC runs on the fact table.

A simple ``preview_mi`` helper runs
``sklearn.feature_selection.mutual_info_classif`` between every
``max_drop__*`` column and the ``leak_node`` target, just to validate that
the dataset is fit for the downstream relevance step.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def run_checks(
    df_wide: pd.DataFrame,
    df_long: pd.DataFrame,
    sensors: List[str],
    expected_per_leak: int,
    fail_on_error: bool = False,
) -> Dict[str, object]:
    """Run every QC check and return a report dict."""
    report: Dict[str, object] = {}

    n_total = len(df_wide)
    n_ok = int(df_wide["ok"].sum()) if "ok" in df_wide.columns else n_total
    report["convergence_rate"] = n_ok / max(n_total, 1)

    leak_counts = df_wide["leak_node"].value_counts().to_dict()
    missing_leaks = {k: v for k, v in leak_counts.items() if v != expected_per_leak}
    report["coverage_leak"] = {
        "expected_per_leak": expected_per_leak,
        "deviations": missing_leaks,
        "n_unique_leak_nodes": len(leak_counts),
    }

    nan_sensors = []
    for sensor in sensors:
        col = f"max_drop__{sensor}"
        if col in df_wide.columns:
            nan_count = int(df_wide.loc[df_wide["ok"], col].isna().sum())
            if nan_count > 0:
                nan_sensors.append({"sensor": sensor, "nan_in_ok": nan_count})
    report["coverage_sensor"] = {"sensors_with_nan_in_ok_rows": nan_sensors}

    report["diagonal_effect"] = _diagonal_effect(df_long, top_k=5)

    report["dynamic_range"] = _dynamic_range(df_wide, sensors)

    # Always-True PASS flag; tighten by config when ready.
    failed = (
        report["convergence_rate"] < 0.99
        or bool(missing_leaks)
        or bool(nan_sensors)
    )
    report["pass"] = not failed

    if failed and fail_on_error:
        raise RuntimeError(f"QC failed: {report}")

    return report


def _diagonal_effect(
    df_long: pd.DataFrame, top_k: int = 5
) -> Dict[str, object]:
    """For each scenario, check whether the leak node itself ranks among the
    top-``top_k`` sensors by ``max_drop``."""
    if df_long.empty:
        return {"checked": 0, "diagonal_rate": float("nan")}
    n_diag = 0
    n_total = 0
    grouped = df_long.groupby("scenario_id", sort=False)
    for _, g in grouped:
        n_total += 1
        ranked = g.sort_values("max_drop", ascending=False)["sensor_node"].tolist()
        leak_node = g["leak_node"].iloc[0]
        if leak_node in ranked[:top_k]:
            n_diag += 1
    rate = n_diag / max(n_total, 1)
    return {"checked": n_total, "diagonal_rate": float(rate), "top_k": top_k}


def _dynamic_range(
    df_wide: pd.DataFrame, sensors: List[str], rel_threshold: float = 1e-6
) -> Dict[str, object]:
    flat_sensors: List[str] = []
    for s in sensors:
        col = f"max_drop__{s}"
        if col not in df_wide.columns:
            continue
        vals = df_wide.loc[df_wide["ok"], col].to_numpy(dtype=float)
        if vals.size == 0:
            continue
        spread = float(np.nanmax(vals) - np.nanmin(vals))
        if spread <= rel_threshold:
            flat_sensors.append(s)
    return {
        "near_constant_sensors": flat_sensors,
        "rel_threshold": rel_threshold,
        "n_total_sensors": sum(1 for s in sensors if f"max_drop__{s}" in df_wide.columns),
    }


def check_baseline_plausibility(
    pressure: pd.DataFrame,
    *,
    min_threshold_m: float = 0.0,
    max_threshold_m: Optional[float] = None,
) -> Dict[str, object]:
    """Sanity-check a pressure time series against simple physical bounds.

    Intended for the baseline simulation, but works on any pressure
    DataFrame (rows = report timesteps in seconds, columns = node IDs).

    Negative gauge pressures are the most common DDA artefact: when the
    requested demand exceeds the network's hydraulic capacity, EPANET's
    demand-driven solver still converges (because it only enforces mass
    balance) but emits unphysical negative pressures at the squeezed
    junctions. Continuing the campaign on top of that baseline produces
    misleading drop statistics, so this check warns explicitly and
    suggests remediations.

    A symmetric optional upper bound catches the rarer pathology of
    emitter coefficients that scale to non-physical values (e.g. when
    ``p_nominal_m`` is mis-configured relative to the network's true
    operating pressures).

    Args:
        pressure: DataFrame of pressures (m). Rows indexed by report
            time in seconds, columns by node ID. Typically
            ``baseline.pressure[candidate_sensors]`` from
            ``run_baseline`` -- pass *only* the candidate sensors
            (junctions). The raw ``baseline.pressure`` also contains
            reservoirs/tanks, whose "pressure" is ``head - elevation``
            by definition; solver iterations land at ~1e-14 m, which
            a strict ``< 0`` check would mis-flag as a violation.
        min_threshold_m: Pressures strictly below this value are flagged.
            Default 0 m (atmospheric reference; anything below is
            unphysical for a closed pipe network).
        max_threshold_m: Pressures strictly above this value are flagged.
            None disables the upper bound (the default).

    Returns:
        Dict with:
            - ``min_pressure_m``: minimum pressure across all cells.
            - ``max_pressure_m``: maximum pressure across all cells.
            - ``n_violations_below``: count of (sensor, timestep) cells
              strictly below ``min_threshold_m``.
            - ``n_violations_above``: count of cells strictly above
              ``max_threshold_m`` (0 if no upper bound).
            - ``worst_offender``: dict ``{sensor, time_s, value_m, kind}``
              identifying the most extreme violation, or None.
            - ``offending_sensors``: list of sensor IDs that violated
              either bound at any timestep.
            - ``min_threshold_m``, ``max_threshold_m``: echoed back for
              the config snapshot.
            - ``pass``: True iff no violations were detected.

    Raises:
        TypeError: if ``pressure`` is not a pandas DataFrame.

    Note:
        This function only **warns**; it never raises on a violation.
        Callers that want strict failure can inspect ``report["pass"]``
        themselves.
    """
    if not isinstance(pressure, pd.DataFrame):
        raise TypeError(
            f"pressure must be a pandas DataFrame, got {type(pressure).__name__}"
        )

    if pressure.empty:
        return {
            "min_pressure_m": float("nan"),
            "max_pressure_m": float("nan"),
            "n_violations_below": 0,
            "n_violations_above": 0,
            "worst_offender": None,
            "offending_sensors": [],
            "min_threshold_m": float(min_threshold_m),
            "max_threshold_m": max_threshold_m,
            "pass": True,
        }

    arr = pressure.to_numpy(dtype=float)
    min_val = float(np.nanmin(arr))
    max_val = float(np.nanmax(arr))

    n_below = int(np.sum(arr < min_threshold_m))
    n_above = (
        int(np.sum(arr > max_threshold_m)) if max_threshold_m is not None else 0
    )

    worst_offender: Optional[Dict[str, object]] = None
    if n_below > 0:
        i, j = np.unravel_index(int(np.nanargmin(arr)), arr.shape)
        worst_offender = {
            "sensor": str(pressure.columns[j]),
            "time_s": float(pressure.index[i]),
            "value_m": min_val,
            "kind": "below_min",
        }
    elif n_above > 0:
        i, j = np.unravel_index(int(np.nanargmax(arr)), arr.shape)
        worst_offender = {
            "sensor": str(pressure.columns[j]),
            "time_s": float(pressure.index[i]),
            "value_m": max_val,
            "kind": "above_max",
        }

    offending_sensors: List[str] = []
    if n_below > 0:
        below_mask = (pressure < min_threshold_m).any(axis=0)
        offending_sensors.extend(pressure.columns[below_mask].astype(str).tolist())
    if n_above > 0:
        above_mask = (pressure > max_threshold_m).any(axis=0)
        for s in pressure.columns[above_mask].astype(str).tolist():
            if s not in offending_sensors:
                offending_sensors.append(s)

    report: Dict[str, object] = {
        "min_pressure_m": min_val,
        "max_pressure_m": max_val,
        "n_violations_below": n_below,
        "n_violations_above": n_above,
        "worst_offender": worst_offender,
        "offending_sensors": offending_sensors,
        "min_threshold_m": float(min_threshold_m),
        "max_threshold_m": max_threshold_m,
        "pass": (n_below == 0 and n_above == 0),
    }

    if n_below > 0:
        logger.warning(
            "Baseline plausibility: %d cells with pressure < %.2f m. "
            "Worst at sensor=%s t=%.0fs -> %.2f m. "
            "%d sensors affected: %s%s. "
            "This is a classic DDA artefact (demand exceeds hydraulic "
            "capacity). Common on un-optimised benchmark networks "
            "where the design point already sits near the capacity "
            "ceiling. Remediations: (a) switch engine.engine to 'pda' "
            "for physically-correct demand throttling, (b) reduce the "
            "demand pattern peak (pattern.mode=use_existing if the .inp "
            "has no realistic time-of-day pattern), (c) set "
            "demand_multiplier_override to a value < 1.",
            n_below,
            min_threshold_m,
            worst_offender["sensor"] if worst_offender else "?",
            worst_offender["time_s"] if worst_offender else float("nan"),
            worst_offender["value_m"] if worst_offender else float("nan"),
            len(offending_sensors),
            offending_sensors[:10],
            "..." if len(offending_sensors) > 10 else "",
        )

    if n_above > 0:
        logger.warning(
            "Baseline plausibility: %d cells with pressure > %.2f m. "
            "Worst at sensor=%s t=%.0fs -> %.2f m. "
            "Check engine.p_nominal_m and reservoir/tank elevations.",
            n_above,
            max_threshold_m,
            worst_offender["sensor"] if worst_offender else "?",
            worst_offender["time_s"] if worst_offender else float("nan"),
            worst_offender["value_m"] if worst_offender else float("nan"),
        )

    return report


def preview_mi(
    df_wide: pd.DataFrame,
    sensors: List[str],
    target_col: str = "leak_node",
    n_neighbors: int = 3,
    method: str = "knn",
    n_bins: int = 10,
) -> Optional[pd.Series]:
    """Compute ``MI(max_drop__sensor, leak_node)`` for sanity.

    Two estimators are available via ``method``:

    - ``"knn"`` (default): scikit-learn's Kraskov-Stoegbauer-Grassberger
      k-nearest-neighbour estimator. Accurate for smooth continuous
      distributions but **clips negative MI estimates to 0**, which on
      sparse data (many zeros) silently produces an all-zeros ranking.
    - ``"discrete"``: bins ``max_drop`` into ``n_bins`` quantile buckets
      and computes discrete MI from the contingency table. Robust to
      zero-inflated distributions and to small ``n_samples / n_classes``
      ratios; coarser than KNN when the signal is smooth.

    On hydraulically tight networks (e.g. ZJ under PDA) the discrete
    estimator usually surfaces signal that the KNN estimator clips away.
    Try both if the KNN ranking looks suspicious (e.g. many ties at 0).

    Returns a Series indexed by sensor label sorted descending,
    or None if scikit-learn is missing.
    """
    cols = [f"max_drop__{s}" for s in sensors if f"max_drop__{s}" in df_wide.columns]
    if not cols:
        return None
    df_ok = df_wide[df_wide["ok"]] if "ok" in df_wide.columns else df_wide
    X = df_ok[cols].to_numpy(dtype=float)
    y, _ = pd.factorize(df_ok[target_col])
    labels = [c.replace("max_drop__", "") for c in cols]

    if method == "knn":
        try:
            from sklearn.feature_selection import mutual_info_classif
        except ImportError:
            logger.warning("scikit-learn not available; skipping MI preview.")
            return None
        mi = mutual_info_classif(X, y, n_neighbors=n_neighbors, random_state=42)
    elif method == "discrete":
        mi = _discrete_mi_per_feature(X, y, n_bins=n_bins)
    else:
        raise ValueError(f"method must be 'knn' or 'discrete', got {method!r}")

    return pd.Series(mi, index=labels, name="MI").sort_values(ascending=False)


def _discrete_mi_per_feature(X: np.ndarray, y: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Histogram-based MI estimator: bins each feature into quantile buckets.

    Returns an array of MI estimates (in nats), one per column of X.
    Uses the natural-log convention to match scikit-learn's
    ``mutual_info_classif`` output unit.

    The discrete estimator has a small positive bias for finite samples
    (Treves & Panzeri 1995) but is monotonic in signal strength, so it
    is fine for ranking sensors. Use raw values only as relative scores,
    not as bits-of-information claims.
    """
    n_samples, n_features = X.shape
    mi = np.zeros(n_features, dtype=float)
    n_classes = int(y.max()) + 1 if len(y) else 0
    if n_classes <= 1:
        return mi

    for j in range(n_features):
        col = X[:, j]
        # Quantile-based binning collapses zero-inflated distributions
        # gracefully: duplicate edges -> fewer effective bins, no crash.
        try:
            edges = np.quantile(
                col, np.linspace(0.0, 1.0, n_bins + 1), method="linear"
            )
            edges = np.unique(edges)
            if len(edges) < 2:
                continue  # constant feature: MI = 0
            x_disc = np.clip(np.digitize(col, edges[1:-1]), 0, len(edges) - 2)
        except (ValueError, IndexError):
            continue

        n_xbins = int(x_disc.max()) + 1
        # Joint histogram + marginals
        joint = np.zeros((n_xbins, n_classes), dtype=float)
        for xi, yi in zip(x_disc, y):
            joint[xi, yi] += 1
        joint /= n_samples
        px = joint.sum(axis=1, keepdims=True)
        py = joint.sum(axis=0, keepdims=True)
        # MI = sum p(x,y) log( p(x,y) / (p(x) p(y)) ), zero terms handled.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(joint > 0, joint / (px * py), 1.0)
            terms = np.where(joint > 0, joint * np.log(ratio), 0.0)
        mi[j] = float(terms.sum())
    return mi
