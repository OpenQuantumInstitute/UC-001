"""WNTR network loading, options normalisation, and pattern installation.

This module normalises hydraulic options before running leak scenarios.

- ``emitter_exponent`` is set **explicitly** instead of inheriting whatever
  the ``.inp`` file declares (or the WNTR default, which has changed across
  versions).
- ``demand_multiplier`` is **read and logged** at startup and may be
  explicitly overridden through the config.
- Demand patterns are installed against **all** entries of
  ``demand_timeseries_list`` by default, not only ``[0]`` -- multi-category
  junctions otherwise keep their original pattern on the non-first entries
  and the two halves of the simulation become inconsistent.

References
----------
- WNTR hydraulics overview: https://usepa.github.io/WNTR/hydraulics.html
- WNTR options reference: https://usepa.github.io/WNTR/options.html
- WNTR water network model API:
  https://usepa.github.io/WNTR/apidoc/wntr.network.model.WaterNetworkModel.html
- EPANET 2.2 manual, sec. 11.1 (hydraulics) and 11.5 (patterns).
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import wntr

from simulations.config import CampaignConfig, PatternConfig, DEFAULT_DIURNAL_24H

logger = logging.getLogger(__name__)


def load_and_normalize(cfg: CampaignConfig) -> wntr.network.WaterNetworkModel:
    """Load an EPANET ``.inp`` and apply campaign-wide options.

    The following are explicitly set or recorded:

    - ``options.time.duration`` from ``cfg.time.duration_hours``.
    - ``options.time.hydraulic_timestep`` from ``cfg.time.hydraulic_timestep_s``.
    - ``options.time.pattern_timestep`` (same as hydraulic timestep).
    - ``options.time.report_timestep`` from ``cfg.time.report_timestep_s``.
    - ``options.hydraulic.emitter_exponent`` from ``cfg.engine.emitter_exponent``.
    - ``options.hydraulic.demand_multiplier`` is logged; if
      ``cfg.demand_multiplier_override`` is set, it is overridden.

    Args:
        cfg: Validated campaign configuration.

    Returns:
        A ``WaterNetworkModel`` ready for baseline or leak simulations.
    """
    inp_path = Path(cfg.inp_path)
    logger.info("Loading EPANET network from %s", inp_path)
    wn = wntr.network.WaterNetworkModel(str(inp_path))

    wn.options.time.duration = cfg.time.duration_hours * 3600
    wn.options.time.hydraulic_timestep = cfg.time.hydraulic_timestep_s
    wn.options.time.pattern_timestep = cfg.time.hydraulic_timestep_s
    wn.options.time.report_timestep = cfg.time.report_timestep_s

    wn.options.hydraulic.emitter_exponent = cfg.engine.emitter_exponent

    surface_options(wn, override_dm=cfg.demand_multiplier_override)

    apply_pattern(wn, cfg.pattern)

    n_j = len(wn.junction_name_list)
    n_r = len(wn.reservoir_name_list)
    n_t = len(wn.tank_name_list)
    n_l = wn.num_links
    logger.info(
        "Network ready: %d junctions, %d reservoirs, %d tanks, %d links",
        n_j, n_r, n_t, n_l,
    )
    if n_r + n_t == 0:
        raise ValueError(
            "Network has no reservoir nor tank; cannot run a steady simulation."
        )
    return wn


def resolve_base_pattern_values(
    wn: wntr.network.WaterNetworkModel,
    pcfg: PatternConfig,
) -> Tuple[np.ndarray, str]:
    """Return the 1-D demand multiplier vector used for per-hour noise.

    When ``mode='use_existing'``, the configured ``pattern_name`` may not
    match any pattern registered on the network (the file's default id
    may be ``"1"`` while the YAML still says ``"diurnal"``). Falling back to the
    generic ``DEFAULT_DIURNAL_24H`` profile in that case can desynchronise
    noise from the baseline and break PDA calibration on large networks.

    Resolution order:

    1. ``pcfg.pattern_name`` if present on ``wn``.
    2. ``wn.options.hydraulic.pattern`` (EPANET default pattern id).
    3. Most common ``pattern_name`` among junction demand entries.
    4. ``pcfg.values`` or ``DEFAULT_DIURNAL_24H`` (with a warning).

    Args:
        wn: Loaded network (after :func:`apply_pattern` when applicable).
        pcfg: Pattern sub-config from the campaign YAML.

    Returns:
        ``(multipliers, resolved_pattern_name)`` as a float array and the
        name actually used.

    Raises:
        ValueError: If no pattern can be resolved.
    """
    candidates: List[str] = []
    if pcfg.pattern_name:
        candidates.append(str(pcfg.pattern_name))

    default_pat = getattr(wn.options.hydraulic, "pattern", None)
    if default_pat is not None:
        candidates.append(str(default_pat))

    counts: Counter = Counter()
    for _, junction in wn.junctions():
        for ts in junction.demand_timeseries_list:
            if ts.pattern_name:
                counts[str(ts.pattern_name)] += 1
    if counts:
        candidates.append(counts.most_common(1)[0][0])

    seen: set = set()
    for name in candidates:
        if not name or name in seen:
            continue
        seen.add(name)
        if name in wn.pattern_name_list:
            mult = np.asarray(wn.get_pattern(name).multipliers, dtype=float)
            if mult.ndim != 1 or len(mult) == 0:
                continue
            if name != pcfg.pattern_name:
                logger.warning(
                    "pattern.pattern_name=%r not on network; using %r "
                    "(%d multipliers) for demand noise.",
                    pcfg.pattern_name,
                    name,
                    len(mult),
                )
            return mult, name

    if pcfg.values:
        mult = np.asarray(pcfg.values, dtype=float)
        logger.warning(
            "No network pattern matched; using pattern.values from config "
            "(%d multipliers).",
            len(mult),
        )
        return mult, pcfg.pattern_name or "config_values"

    logger.warning(
        "No network pattern matched and pattern.values is empty; falling "
        "back to DEFAULT_DIURNAL_24H. For use_existing networks, set "
        "pattern.pattern_name to the default id stored in the .inp."
    )
    return np.asarray(DEFAULT_DIURNAL_24H, dtype=float), "DEFAULT_DIURNAL_24H"


def surface_options(
    wn: wntr.network.WaterNetworkModel,
    override_dm: Optional[float] = None,
) -> Dict[str, float]:
    """Log and optionally override key hydraulic options.

    Returns a dict containing the effective values for downstream snapshotting.
    """
    h = wn.options.hydraulic
    dm = float(getattr(h, "demand_multiplier", 1.0))
    ee = float(getattr(h, "emitter_exponent", 0.5))
    headloss = getattr(h, "headloss", "H-W")

    if override_dm is not None:
        logger.info(
            "Overriding demand_multiplier: %.4f -> %.4f (from config)", dm, override_dm
        )
        h.demand_multiplier = float(override_dm)
        dm = float(override_dm)
    else:
        logger.info("demand_multiplier from .inp = %.4f (used as-is)", dm)

    logger.info("emitter_exponent (after override) = %.4f", ee)
    logger.info("headloss formula = %s", headloss)

    return {"demand_multiplier": dm, "emitter_exponent": ee, "headloss": str(headloss)}


def apply_pattern(
    wn: wntr.network.WaterNetworkModel,
    pcfg: PatternConfig,
) -> None:
    """Install a demand pattern according to the configured mode.

    Three modes:

    - ``use_existing``: do nothing; whatever the .inp prescribes stays in place.
    - ``apply_diurnal_24h``: install ``pcfg.values`` (24 multipliers) and assign
      it to every junction demand entry (``all_categories``) or only the first
      one (``first_only``, legacy).
    - ``from_csv``: read a CSV file with one column of multipliers.

    Args:
        wn: The WNTR network model to mutate in place.
        pcfg: Pattern sub-config.
    """
    if pcfg.mode == "use_existing":
        logger.info("Pattern: keeping existing demand patterns from .inp")
        return

    if pcfg.mode == "from_csv":
        if pcfg.csv_path is None:
            raise ValueError("pattern.csv_path required for mode='from_csv'")
        values = _load_pattern_csv(pcfg.csv_path)
    else:
        if pcfg.values is None:
            raise ValueError("pattern.values must be set for apply_diurnal_24h")
        values = list(pcfg.values)

    if not values:
        raise ValueError("pattern values vector must be non-empty")

    name = pcfg.pattern_name
    if name in wn.pattern_name_list:
        wn.remove_pattern(name)
    wn.add_pattern(name, values)

    if pcfg.apply_to == "first_only":
        n_touched = _assign_pattern_first_only(wn, name)
    else:
        n_touched = _assign_pattern_all_categories(wn, name)

    logger.info(
        "Pattern '%s' (%d values) installed; %d demand entries re-patterned (mode=%s)",
        name, len(values), n_touched, pcfg.apply_to,
    )


def _load_pattern_csv(csv_path: str) -> List[float]:
    df = pd.read_csv(csv_path, header=None)
    if df.shape[1] != 1:
        raise ValueError(
            f"pattern CSV must have exactly one column, got {df.shape[1]}: {csv_path}"
        )
    values = df.iloc[:, 0].astype(float).tolist()
    return values


def _assign_pattern_first_only(
    wn: wntr.network.WaterNetworkModel, name: str
) -> int:
    n = 0
    for _, junction in wn.junctions():
        if junction.demand_timeseries_list:
            junction.demand_timeseries_list[0].pattern_name = name
            n += 1
    return n


def _assign_pattern_all_categories(
    wn: wntr.network.WaterNetworkModel, name: str
) -> int:
    n = 0
    for _, junction in wn.junctions():
        for ts in junction.demand_timeseries_list:
            ts.pattern_name = name
            n += 1
    return n


def reset_initial_state(wn: wntr.network.WaterNetworkModel) -> None:
    """Reset solver-side state between successive simulations on the same wn.

    WNTR mutates internal initial conditions during a run; reusing the same
    ``WaterNetworkModel`` for many leak scenarios is much faster than
    re-loading the ``.inp`` but requires this call between iterations.
    """
    if hasattr(wn, "reset_initial_values"):
        wn.reset_initial_values()
