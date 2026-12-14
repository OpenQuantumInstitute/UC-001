"""Demand pattern detection and synthetic diurnal injection."""
from __future__ import annotations
import json
import logging
import warnings
from pathlib import Path
import wntr

log = logging.getLogger(__name__)

# 24-hour residential diurnal multipliers (hourly, index = hour)
RESIDENTIAL_DIURNAL_24H = [
    0.30, 0.25, 0.22, 0.20, 0.22, 0.35,   # 00-05
    0.60, 1.10, 1.25, 1.15, 1.00, 0.90,   # 06-11
    0.85, 0.80, 0.82, 0.88, 0.95, 1.10,   # 12-17
    1.20, 1.15, 1.05, 0.90, 0.70, 0.45,   # 18-23
]

SYNTHETIC_PATTERN_NAME = "synthetic_diurnal"
CONSTANT_PATTERN_NAMES = {"1", "", None}  # EPANET default constant patterns

def check_demand_patterns(wn: wntr.network.WaterNetworkModel) -> dict:
    """Inspect network for real (non-constant) demand patterns."""
    all_patterns = list(wn.pattern_name_list)
    # Filter out known constant/default patterns
    non_const = [p for p in all_patterns if p not in CONSTANT_PATTERN_NAMES]

    junctions_total = len(wn.junction_name_list)
    junctions_with_real_pattern = 0

    for jname in wn.junction_name_list:
        j = wn.get_node(jname)
        for dts in j.demand_timeseries_list:
            pname = dts.pattern_name
            if pname is not None and pname not in CONSTANT_PATTERN_NAMES:
                junctions_with_real_pattern += 1
                break

    has_patterns = bool(non_const) and (
        junctions_with_real_pattern >= 0.5 * junctions_total
    )
    recommendation = "use_existing" if has_patterns else "inject_synthetic"

    result = {
        "has_patterns": has_patterns,
        "n_patterns": len(all_patterns),
        "pattern_names": all_patterns,
        "junctions_with_pattern": junctions_with_real_pattern,
        "junctions_total": junctions_total,
        "recommendation": recommendation,
    }
    log.info(
        "Demand check: has_real_patterns=%s  (%d/%d junctions have non-const pattern). "
        "Recommendation: %s",
        has_patterns, junctions_with_real_pattern, junctions_total, recommendation,
    )
    return result


def inject_synthetic_diurnal(
    wn: wntr.network.WaterNetworkModel,
    pattern_name: str = SYNTHETIC_PATTERN_NAME,
    profile: list[float] | None = None,
) -> wntr.network.WaterNetworkModel:
    """Add synthetic diurnal pattern and assign to all junctions.

    Modifies wn in-place. Sets sim duration to 86400s, hydraulic timestep 3600s.
    Returns the same (modified) wn for chaining.

    NOTE: Does NOT modify the original .inp file.
    """
    if profile is None:
        profile = RESIDENTIAL_DIURNAL_24H

    # Add the pattern (WNTR 1.4 API: add_pattern(name, pattern=None))
    wn.add_pattern(pattern_name, profile)

    # Assign to every junction that has only constant default demands
    assigned = 0
    for jname in wn.junction_name_list:
        j = wn.get_node(jname)
        for dts in j.demand_timeseries_list:
            if dts.pattern_name in CONSTANT_PATTERN_NAMES:
                dts.pattern_name = pattern_name
                assigned += 1
                break  # one demand series per junction is typical

    # Set 24h hydraulic simulation parameters
    wn.options.time.duration = 86400       # 24 hours
    wn.options.time.hydraulic_timestep = 3600   # 1 hour
    wn.options.time.report_timestep = 3600

    log.info(
        "Injected synthetic diurnal pattern '%s' to %d junctions. "
        "Sim set to 24h × 1h timestep.",
        pattern_name, assigned,
    )
    return wn


def validate_pressure_swing(
    pressure_df,   # pd.DataFrame: timesteps × junctions
    min_swing_m: float = 0.5,
) -> None:
    """Warn if max pressure swing across junctions is below threshold."""
    swing = pressure_df.max(axis=0) - pressure_df.min(axis=0)
    max_swing = float(swing.max())
    if max_swing < min_swing_m:
        warnings.warn(
            f"Max pressure swing {max_swing:.3f} mH₂O < {min_swing_m} mH₂O — "
            "demand patterns may have negligible effect. "
            "Check reservoir head vs. junction elevations.",
            stacklevel=2,
        )
    else:
        log.info("Pressure swing OK: max swing = %.3f mH₂O", max_swing)


def save_demand_check(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info("Saved demand_check.json → %s", path)


def load_demand_check(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
