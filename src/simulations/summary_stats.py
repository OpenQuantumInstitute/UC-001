"""Per-(scenario, sensor) summary statistics of pressure-drop time series.

The peak alone discards timing and variability. Two sensors may see the
same peak at different times depending on their distance from a leak.

We therefore keep five statistics per sensor:

- ``max_drop``    peak signal in metres.
- ``mean_drop``   average over the simulation horizon (robust to single-step
                  outliers).
- ``std_drop``    temporal dispersion (steady leak vs transient differs).
- ``auc_drop``    sum of drops times timestep (integrated dose).
- ``t_argmax``    hour at which the peak occurs (helps MI infer propagation
                  time to localise the leak).

All five together still fit in a row-per-scenario fact table without forcing
the full ``(scenario, sensor, time)`` tensor onto disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from simulations.config import StatsConfig


@dataclass(frozen=True)
class SensorStats:
    """Container for the per-sensor summary statistics."""

    max_drop: float
    mean_drop: float
    std_drop: float
    auc_drop: float
    t_argmax: int

    def to_dict(self, prefix: str) -> Dict[str, float]:
        return {
            f"max_drop__{prefix}": self.max_drop,
            f"mean_drop__{prefix}": self.mean_drop,
            f"std_drop__{prefix}": self.std_drop,
            f"auc_drop__{prefix}": self.auc_drop,
            f"t_argmax__{prefix}": self.t_argmax,
        }


def compute_drop_series(
    pressure_base: pd.DataFrame,
    pressure_leak: pd.DataFrame,
    sensors: Iterable[str],
) -> pd.DataFrame:
    """Return the per-sensor pressure-drop time series.

    Drops are defined as ``base - leak``: a positive value means the leak
    *lowered* the pressure at the sensor. Time index is identical to the
    EPANET report timeline (seconds since simulation start).
    """
    sensors_present = [s for s in sensors if s in pressure_base.columns and s in pressure_leak.columns]
    if not sensors_present:
        raise ValueError("None of the requested sensors are present in both DataFrames.")
    return pressure_base[sensors_present] - pressure_leak[sensors_present]


def extract_stats(
    drop_ts: pd.Series,
    timestep_s: int,
) -> SensorStats:
    """Compute the five summary statistics from a 1-D drop time series.

    Args:
        drop_ts: Pressure-drop time series at a single sensor (m).
        timestep_s: Report timestep used by the simulator (seconds).

    Returns:
        A :class:`SensorStats` instance.
    """
    arr = drop_ts.to_numpy(dtype=float, na_value=0.0)
    if arr.size == 0:
        return SensorStats(0.0, 0.0, 0.0, 0.0, 0)
    return SensorStats(
        max_drop=float(np.max(arr)),
        mean_drop=float(np.mean(arr)),
        std_drop=float(np.std(arr, ddof=0)),
        auc_drop=float(np.sum(arr) * timestep_s / 3600.0),  # m*h
        t_argmax=int(np.argmax(arr)),
    )


def extract_row(
    drops: pd.DataFrame,
    timestep_s: int,
    stats_cfg: Optional[StatsConfig] = None,
) -> Dict[str, float]:
    """Flatten the per-sensor stats of one scenario into a single dict row.

    The returned dict's keys are namespaced with the sensor label so they can
    be concatenated horizontally to produce the wide fact table:

        {"max_drop__J1": 1.23, "mean_drop__J1": 0.41, ..., "t_argmax__J1": 8,
         "max_drop__J2": 0.87, ...}

    Args:
        drops: DataFrame of drop time series, columns = sensors.
        timestep_s: Report timestep (s).
        stats_cfg: Optional filter to keep only a subset of the five stats.

    Returns:
        Flat dict with one entry per (sensor, statistic).
    """
    cfg = stats_cfg or StatsConfig()
    flag = {
        "max_drop": cfg.max_drop,
        "mean_drop": cfg.mean_drop,
        "std_drop": cfg.std_drop,
        "auc_drop": cfg.auc_drop,
        "t_argmax": cfg.t_argmax,
    }
    out: Dict[str, float] = {}
    for sensor in drops.columns:
        stats = extract_stats(drops[sensor], timestep_s)
        for key, val in stats.to_dict(sensor).items():
            stat_name = key.split("__", 1)[0]
            if flag.get(stat_name, True):
                out[key] = val
    return out
