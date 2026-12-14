"""Leak injection primitives.

Two physical models are supported:

- **Emitter (DDA, default)** — adds the EPANET ``EMITTERS`` term
  ``Q = C * P^n`` at the leak junction. ``C`` is calibrated so that the leak
  delivers ``q_lps`` at the configured nominal pressure ``p_nominal_m``. The
  exponent ``n`` is the network-wide ``emitter_exponent`` option, which the
  setup module sets explicitly (do NOT rely on the ``.inp`` default).

  The emitter is always "on" for the entire simulation horizon; it is the
  fastest model because it uses the compiled EPANET solver.

- **PDA leak (WNTRSimulator)** — calls
  ``wn.get_node(name).add_leak(wn, area, discharge_coeff, start_time, end_time)``
  and runs WNTR's pressure-driven solver. This is the physically correct
  representation of orifice flow under varying pressure (and properly
  attenuates demand at very low pressures).

The solver does not silently substitute constant demand for a failed leak
simulation. Doing so would change the physics between scenarios. Callers
should mark such scenarios as failed.

References
----------
- WNTR leak modelling (orifice formula used by ``Junction.add_leak``):
  https://usepa.github.io/WNTR/hydraulics.html#leak-model
- WNTR Junction API (``add_leak(wn, area, discharge_coeff=0.75, start_time, end_time)``):
  https://usepa.github.io/WNTR/apidoc/wntr.network.elements.Junction.html
- EPANET 2.2 manual, sec. 3.4 (Emitters): the formula and units.
- van Zyl & Cassa 2014, "Modeling elastically deforming leaks": modern FAVAD
  derivation behind the choice of exponent 0.5 for orifice-like leaks.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import wntr

from simulations.config import CampaignConfig

logger = logging.getLogger(__name__)


def emitter_coefficient_for_lps(
    q_lps: float, p_nominal_m: float, exponent: float = 0.5
) -> float:
    """Compute the emitter coefficient ``C`` such that ``C * p_nominal^n = q``.

    Units: ``q_lps`` is litres per second, ``p_nominal_m`` is metres of head;
    the returned coefficient assumes EPANET's internal m3/s units and
    matches the convention used by WNTR (``Junction.emitter_coefficient``).
    """
    if q_lps <= 0 or p_nominal_m <= 0:
        raise ValueError("q_lps and p_nominal_m must be > 0")
    q_m3s = q_lps / 1000.0
    return q_m3s / (p_nominal_m ** exponent)


def set_emitter_leak(
    wn: wntr.network.WaterNetworkModel,
    node_name: str,
    q_lps: float,
    cfg: CampaignConfig,
) -> None:
    """Configure an emitter-based leak at ``node_name`` with target flow ``q_lps``.

    Args:
        wn: Network to mutate.
        node_name: Junction label.
        q_lps: Target leak rate at nominal pressure, in L/s.
        cfg: Campaign config (provides ``p_nominal_m`` and ``emitter_exponent``).
    """
    node = wn.get_node(node_name)
    c = emitter_coefficient_for_lps(
        q_lps=q_lps,
        p_nominal_m=cfg.engine.p_nominal_m,
        exponent=cfg.engine.emitter_exponent,
    )
    node.emitter_coefficient = c
    logger.debug(
        "Set emitter leak at %s: q=%.2f L/s, C=%.5g, n=%.2f, P_nom=%.1f m",
        node_name, q_lps, c, cfg.engine.emitter_exponent, cfg.engine.p_nominal_m,
    )


def clear_emitter_leak(
    wn: wntr.network.WaterNetworkModel, node_name: str
) -> None:
    """Reset the emitter coefficient at ``node_name`` to 0."""
    wn.get_node(node_name).emitter_coefficient = 0.0


def set_pda_leak(
    wn: wntr.network.WaterNetworkModel,
    node_name: str,
    q_lps: float,
    cfg: CampaignConfig,
) -> None:
    """Add a pressure-driven leak using WNTR's ``add_leak`` API.

    The orifice area is derived from a torricelli-style relation:

        Q = Cd * A * sqrt(2 * g * P_nominal)

    so that at ``p_nominal_m`` the leak delivers ``q_lps``. ``Cd`` comes from
    ``cfg.engine.pda_discharge_coeff`` (default 0.75).
    """
    g = 9.81
    cd = cfg.engine.pda_discharge_coeff
    p_nom = cfg.engine.p_nominal_m
    q_m3s = q_lps / 1000.0
    area = q_m3s / (cd * math.sqrt(2.0 * g * p_nom))

    end_t = cfg.engine.pda_leak_end_s
    if end_t is None:
        end_t = cfg.time.duration_hours * 3600

    node = wn.get_node(node_name)
    node.add_leak(
        wn,
        area=area,
        discharge_coeff=cd,
        start_time=cfg.engine.pda_leak_start_s,
        end_time=end_t,
    )
    logger.debug(
        "Set PDA leak at %s: q=%.2f L/s, area=%.5g m^2, Cd=%.2f, window=[%d, %d] s",
        node_name, q_lps, area, cd, cfg.engine.pda_leak_start_s, end_t,
    )


def clear_pda_leak(
    wn: wntr.network.WaterNetworkModel, node_name: str
) -> None:
    """Remove the leak from ``node_name`` (PDA mode)."""
    node = wn.get_node(node_name)
    if hasattr(node, "remove_leak"):
        try:
            node.remove_leak(wn)
        except Exception as exc:  # noqa: BLE001
            logger.debug("remove_leak failed for %s: %s", node_name, exc)
    else:  # pragma: no cover - older WNTR API
        node._leak = False
        node._leak_area = 0.0
        node._leak_discharge_coeff = 0.0


def clear_leak(
    wn: wntr.network.WaterNetworkModel, node_name: str, engine: str
) -> None:
    """Dispatch to the correct ``clear_*`` based on the engine in use."""
    if engine in ("dda", "both"):
        clear_emitter_leak(wn, node_name)
    if engine in ("pda", "both"):
        clear_pda_leak(wn, node_name)
