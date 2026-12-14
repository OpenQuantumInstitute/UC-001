"""Network loading and k derivation."""
from __future__ import annotations
import math
import logging
from pathlib import Path
import wntr

log = logging.getLogger(__name__)

def load_network(inp_path: str | Path) -> wntr.network.WaterNetworkModel:
    """Load EPANET .inp file. Raises FileNotFoundError if missing."""
    p = Path(inp_path)
    if not p.exists():
        raise FileNotFoundError(f"Network file not found: {p}")
    wn = wntr.network.WaterNetworkModel(str(p))
    log.info("Loaded network: %s  (N_junctions=%d, N_pipes=%d)",
             p.name, len(wn.junction_name_list), len(wn.pipe_name_list))
    return wn

def derive_k(wn: wntr.network.WaterNetworkModel, k_override: int | None = None) -> int:
    """k = floor(log(N_junctions)), or k_override if provided."""
    if k_override is not None:
        return int(k_override)
    N = len(wn.junction_name_list)
    k = math.floor(math.log(N))
    log.info("N=%d → k=floor(log(%d))=%d", N, N, k)
    return k

def network_summary(wn: wntr.network.WaterNetworkModel) -> dict:
    """Return basic network statistics."""
    return {
        "n_junctions": len(wn.junction_name_list),
        "n_pipes": len(wn.pipe_name_list),
        "n_reservoirs": len(wn.reservoir_name_list),
        "n_tanks": len(wn.tank_name_list),
        "n_pumps": len(wn.pump_name_list),
        "n_valves": len(wn.valve_name_list),
    }
