"""Demand-noise injection for the null distribution and replicates.

Using a single demand multiplier per simulation removes hour-to-hour
variation. The default models that variation explicitly when estimating
the no-leak response.

This module supports three modes:

- ``per_sim``: legacy; one multiplier per junction per simulation.
- ``per_hour`` (default): an independent multiplier per junction per hour,
  applied through the demand pattern.
- ``per_hour_correlated``: a common-mode AR(0) draw plus per-node residual,
  preserving network-level demand variability while keeping local
  independence. ``correlation`` controls the variance share of the common mode.

References
----------
- Buchberger & Wells 1996, "Intensity, duration, and frequency of residential
  water demands": justifies hour-by-hour variability.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import wntr

from simulations.config import NoiseConfig

logger = logging.getLogger(__name__)


def apply_demand_noise(
    wn: wntr.network.WaterNetworkModel,
    ncfg: NoiseConfig,
    base_pattern: np.ndarray,
    base_values: dict,
    rng: np.random.Generator,
    pattern_name_prefix: str = "noisy",
) -> Optional[str]:
    """Apply demand noise to the network in-place.

    Two complementary mechanisms are used depending on ``mode``:

    - ``per_sim``: scales every junction's *base demand* by a single
      Gaussian factor (junction-independent draws). The diurnal pattern
      remains unchanged.
    - ``per_hour`` / ``per_hour_correlated``: installs a *per-junction*
      noisy pattern by multiplying the base pattern hour by hour with
      Gaussian factors. Each junction's first demand entry is re-pointed
      to its own noisy pattern.

    Args:
        wn: Network to mutate in place.
        ncfg: Noise configuration.
        base_pattern: 1-D array of pattern multipliers (24 entries for the
            default diurnal). Used as the noise-free reference.
        base_values: ``junction -> base_value`` snapshot (taken before any
            noise is applied; needed because ``per_sim`` multiplies in place
            and the noise must be re-derivable across replicates).
        rng: Seeded numpy generator.
        pattern_name_prefix: Prefix used when registering per-junction noisy
            patterns; must be unique across simulator calls.

    Returns:
        The pattern-name prefix actually used (for cleanup), or ``None`` if
        ``ncfg.enabled`` is False.
    """
    if not ncfg.enabled or ncfg.sigma <= 0:
        return None

    if ncfg.mode == "per_sim":
        _apply_per_sim(wn, ncfg, base_values, rng)
        return None

    if ncfg.mode in ("per_hour", "per_hour_correlated"):
        return _apply_per_hour(
            wn, ncfg, base_pattern, rng,
            correlated=(ncfg.mode == "per_hour_correlated"),
            pattern_name_prefix=pattern_name_prefix,
        )

    raise ValueError(f"unknown noise mode: {ncfg.mode!r}")


def restore_base_demand(
    wn: wntr.network.WaterNetworkModel, base_values: dict
) -> None:
    """Restore the per-junction first-demand-entry ``base_value`` to its
    original level.

    Use this after ``per_sim`` noise to reset the state between replicates.
    """
    for jname, junction in wn.junctions():
        if junction.demand_timeseries_list and jname in base_values:
            junction.demand_timeseries_list[0].base_value = base_values[jname]


def clear_noisy_patterns(
    wn: wntr.network.WaterNetworkModel, prefix: Optional[str]
) -> None:
    """Remove every per-junction noisy pattern installed by ``per_hour``
    modes, leaving the network in a clean state for the next replicate."""
    if not prefix:
        return
    to_remove = [p for p in wn.pattern_name_list if p.startswith(prefix + "__")]
    for p in to_remove:
        try:
            wn.remove_pattern(p)
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not remove pattern %s: %s", p, exc)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _apply_per_sim(
    wn: wntr.network.WaterNetworkModel,
    ncfg: NoiseConfig,
    base_values: dict,
    rng: np.random.Generator,
) -> None:
    for jname, junction in wn.junctions():
        if not junction.demand_timeseries_list:
            continue
        factor = max(rng.normal(1.0, ncfg.sigma), ncfg.min_factor)
        junction.demand_timeseries_list[0].base_value = (
            base_values.get(jname, junction.demand_timeseries_list[0].base_value)
            * factor
        )


def _apply_per_hour(
    wn: wntr.network.WaterNetworkModel,
    ncfg: NoiseConfig,
    base_pattern: np.ndarray,
    rng: np.random.Generator,
    correlated: bool,
    pattern_name_prefix: str,
) -> str:
    base = np.asarray(base_pattern, dtype=float)
    if base.ndim != 1:
        raise ValueError("base_pattern must be a 1-D vector")
    n_hours = len(base)

    if correlated:
        common = rng.normal(1.0, ncfg.sigma * np.sqrt(ncfg.correlation), size=n_hours)
        residual_sigma = ncfg.sigma * np.sqrt(max(1.0 - ncfg.correlation, 0.0))
    else:
        common = None
        residual_sigma = ncfg.sigma

    for jname, junction in wn.junctions():
        if not junction.demand_timeseries_list:
            continue
        per_hour = rng.normal(1.0, residual_sigma, size=n_hours)
        if correlated and common is not None:
            per_hour = per_hour * common
        per_hour = np.maximum(per_hour, ncfg.min_factor)
        noisy = base * per_hour
        pname = f"{pattern_name_prefix}__{jname}"
        if pname in wn.pattern_name_list:
            wn.remove_pattern(pname)
        wn.add_pattern(pname, noisy.tolist())
        for ts in junction.demand_timeseries_list:
            ts.pattern_name = pname

    return pattern_name_prefix
