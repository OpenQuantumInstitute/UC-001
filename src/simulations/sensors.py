"""Resolve the candidate sensor set for the campaign.

For mutual-information ranking downstream the safest default is
``all_junctions``: it lets the MI step rank sensors purely from data instead
of pre-selecting a placement (which would bias the relevance scores).

The optional ``from_results_json`` mode loads the placement file produced by
the project's sensor placement notebooks, picking the entry whose
``detuning_mode`` (``global``/``dmm``/``weighted``) matches the config.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

import wntr

from simulations.config import SensorConfig

logger = logging.getLogger(__name__)


def resolve_candidates(
    wn: wntr.network.WaterNetworkModel,
    scfg: SensorConfig,
    wdn_name: str,
) -> List[str]:
    """Return the ordered list of junction labels acting as candidate sensors.

    Args:
        wn: The loaded network (used to discover all junctions).
        scfg: Sensor sub-config.
        wdn_name: Network name (used to filter ``from_results_json``).

    Returns:
        Junction labels.
    """
    if scfg.mode == "all_junctions":
        sensors = list(wn.junction_name_list)
        logger.info("Sensor candidates: ALL %d junctions", len(sensors))
        return sensors

    if scfg.mode == "list":
        unknown = [s for s in scfg.sensors_list if s not in wn.junction_name_list]
        if unknown:
            raise ValueError(
                f"sensors.sensors_list contains unknown junctions: {unknown}"
            )
        logger.info("Sensor candidates: %d from config list", len(scfg.sensors_list))
        return list(scfg.sensors_list)

    if scfg.mode == "from_results_json":
        sensors = _load_from_results_json(
            scfg.results_json_path, wdn_name, scfg.results_json_mode
        )
        unknown = [s for s in sensors if s not in wn.junction_name_list]
        if unknown:
            raise ValueError(
                f"Sensors loaded from results.json are not in the network: {unknown}"
            )
        logger.info(
            "Sensor candidates: %d from results.json (network=%s, mode=%s)",
            len(sensors), wdn_name, scfg.results_json_mode,
        )
        return sensors

    raise ValueError(f"unknown sensors.mode: {scfg.mode!r}")


def _load_from_results_json(path: str, wdn_name: str, mode: str) -> List[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"sensors results.json not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    results = payload.get("results", payload)
    matches = [
        r for r in results
        if r.get("graph_name") == wdn_name and r.get("detuning_mode") == mode
    ]
    if not matches:
        raise ValueError(
            f"No results.json entry for graph_name={wdn_name!r}, detuning_mode={mode!r}"
        )
    if len(matches) > 1:
        logger.warning(
            "Multiple results.json entries match (%d); using the first.", len(matches)
        )
    entry = matches[0]
    sensor_labels = entry.get("final_sensor_labels") or entry.get("sensor_labels")
    if sensor_labels is None:
        # Fall back to converting final_sensors (rx indices) via the entry's mapping
        # if available, otherwise raise.
        raise ValueError(
            "results.json entry must contain 'final_sensor_labels' or 'sensor_labels'."
        )
    return [str(x) for x in sensor_labels]
