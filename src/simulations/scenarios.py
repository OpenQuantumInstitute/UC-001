"""Build the leak-scenario table prior to any simulation.

A "scenario" is a triplet ``(leak_node, magnitude_lps, replicate_id)``. The
whole table is materialised deterministically (seeded) BEFORE any simulation
runs, so that:

1. the campaign is fully reproducible from ``random_seed`` alone,
2. runs can be resumed/sharded across processes by selecting subsets of rows,
3. quality-check coverage statistics know the expected denominator.

References
----------
- Peng, Long, Ding 2005 (mRMR): unbiased samples across the categorical target
  ``leak_node`` are critical to avoid biased relevance scores. We therefore
  default to a uniform Cartesian product over (location, magnitude) rather
  than to risk-weighted sampling.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import pandas as pd
import wntr

from simulations.config import CampaignConfig, MagnitudeConfig, ScenarioConfig

logger = logging.getLogger(__name__)


def build_scenario_table(
    wn: wntr.network.WaterNetworkModel,
    cfg: CampaignConfig,
) -> pd.DataFrame:
    """Enumerate every (leak_node, magnitude, replicate) scenario.

    Args:
        wn: The loaded network (used to resolve ``all_junctions``).
        cfg: The campaign configuration.

    Returns:
        A DataFrame with columns
        ``scenario_id, leak_node, leak_lps, replicate_id`` and an
        ``int64`` integer index.
    """
    scfg = cfg.scenarios

    if scfg.locations_mode == "all_junctions":
        locations = list(wn.junction_name_list)
    elif scfg.locations_mode == "list":
        unknown = [n for n in scfg.locations_list if n not in wn.junction_name_list]
        if unknown:
            raise ValueError(f"Unknown leak locations in config: {unknown}")
        locations = list(scfg.locations_list)
    else:
        raise ValueError(f"unknown locations_mode: {scfg.locations_mode!r}")

    magnitudes = _sample_magnitudes(scfg.magnitudes, cfg.random_seed)
    n_rep = max(scfg.replicates_per_scenario, 1)

    rows = []
    sid = 0
    for node in locations:
        for q in magnitudes:
            for r in range(n_rep):
                rows.append({
                    "scenario_id": sid,
                    "leak_node": node,
                    "leak_lps": float(q),
                    "replicate_id": int(r),
                })
                sid += 1

    df = pd.DataFrame(rows)
    df = df.astype({
        "scenario_id": "int64",
        "leak_node": "string",
        "leak_lps": "float64",
        "replicate_id": "int32",
    })
    logger.info(
        "Scenario table: %d rows | %d locations x %d magnitudes x %d replicates",
        len(df), len(locations), len(magnitudes), n_rep,
    )
    return df


def _sample_magnitudes(mcfg: MagnitudeConfig, seed: int) -> List[float]:
    if mcfg.mode == "grid":
        return [float(q) for q in mcfg.grid_lps]
    if mcfg.mode == "lognormal":
        rng = np.random.default_rng(seed + 1)
        samples = rng.lognormal(
            mean=np.log(mcfg.lognormal_median_lps),
            sigma=mcfg.lognormal_sigma,
            size=mcfg.lognormal_n,
        )
        lo, hi = mcfg.lognormal_clip_lps
        clipped = np.clip(samples, lo, hi)
        if np.any(clipped != samples):
            n_clip = int(np.sum(clipped != samples))
            logger.warning(
                "Lognormal magnitude clipping: %d/%d samples truncated to [%g, %g]",
                n_clip, len(samples), lo, hi,
            )
        return clipped.tolist()
    raise ValueError(f"unknown magnitude mode: {mcfg.mode!r}")
