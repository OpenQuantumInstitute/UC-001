"""Feature pre-processing utilities for the sensor-ranking stage.

The wide fact table emitted by the simulation campaign stores, for each
scenario, one column per sensor and per summary statistic, named
``<stat>__<sensor_id>`` (see ``simulations.summary_stats``). For mutual
information / mRMR we want to add *derived* feature families on top of
these raw statistics without re-running the hydraulic simulation.

The first derived family we need is the **row-centered max drop**:

    max_drop_dev__<sensor> = max_drop__<sensor>  −  mean over sensors of max_drop in that row

Centering each row by its scenario mean removes the *magnitude* signal
(a 100 lps leak inflates every sensor's drop roughly uniformly), so the
remaining signal is the **spatial pattern** -- *which* sensors see more
drop than their peers -- which is what actually localises the leak.

Empirically this lifts mean ``MI(f_i ; leak_node)`` from a magnitude-
dominated 0.7--0.8 nats to ~1.1 nats with very low across-sensor
variance on the ZJ network.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


def list_stat_columns(df: pd.DataFrame, stat_prefix: str) -> List[str]:
    """List the columns of ``df`` belonging to a given statistic family.

    A statistic family is encoded as ``<stat_prefix>__<sensor_id>``
    (double underscore separator, see ``simulations.summary_stats``).

    Args:
        df: Wide fact table.
        stat_prefix: Statistic prefix, e.g. ``"max_drop"``.

    Returns:
        Sorted list of matching column names. Sort order follows the
        sensor id as a *string* so that numeric ids ("1", "2", "10") are
        ordered lexicographically -- consistent with how the simulation
        package writes them and how downstream NumPy operations index
        into ``df[cols].to_numpy()``.

    Raises:
        ValueError: If no columns match the prefix.
    """
    if not isinstance(stat_prefix, str) or not stat_prefix:
        raise ValueError("stat_prefix must be a non-empty string")

    needle = f"{stat_prefix}__"
    cols = sorted(c for c in df.columns if c.startswith(needle))
    if not cols:
        raise ValueError(
            f"No columns matching prefix '{stat_prefix}__' found in DataFrame. "
            f"Available prefixes: "
            f"{sorted({c.split('__')[0] for c in df.columns if '__' in c})}"
        )
    return cols


def sensor_ids_from_columns(cols: List[str]) -> List[str]:
    """Recover sensor ids from a list of ``<prefix>__<sensor_id>`` columns.

    Args:
        cols: Column names of the form ``<prefix>__<sensor_id>``.

    Returns:
        The sensor ids in the same order as ``cols``.

    Raises:
        ValueError: If any column does not contain the ``__`` separator.
    """
    out: List[str] = []
    for c in cols:
        if "__" not in c:
            raise ValueError(
                f"Column '{c}' does not follow the '<stat>__<sensor>' "
                "naming convention."
            )
        # Use split with maxsplit=1 so sensor ids containing "__" survive.
        out.append(c.split("__", 1)[1])
    return out


def add_row_centered_features(
    df: pd.DataFrame,
    source_prefix: str = "max_drop",
    new_prefix: str = "max_drop_dev",
    *,
    inplace: bool = False,
) -> pd.DataFrame:
    """Add row-centered features by subtracting each row's mean.

    For every column ``<source_prefix>__<sensor>`` we add a new column
    ``<new_prefix>__<sensor>`` containing the value minus the
    *row-wise* mean of all ``<source_prefix>__*`` columns. The row mean
    is computed once across all sensors of the same statistic family.

    Why row-wise? Each row is one scenario (= one leak). The row mean
    is roughly proportional to the leak magnitude (a stronger leak
    increases drops at every sensor). Subtracting it removes that
    nuisance dimension and isolates the spatial signature, which is
    what carries information about *where* the leak is.

    Args:
        df: Wide fact table containing ``<source_prefix>__*`` columns.
        source_prefix: Statistic family to center, e.g. ``"max_drop"``.
        new_prefix: Prefix for the new centered columns,
            e.g. ``"max_drop_dev"``.
        inplace: If True, mutate ``df`` in place and return it.
            If False (default), return a new DataFrame with the
            centered columns appended.

    Returns:
        DataFrame with the new ``<new_prefix>__<sensor>`` columns
        appended. Original columns are untouched.

    Raises:
        ValueError: If ``new_prefix == source_prefix`` (would overwrite
            the originals) or if no source columns are found.
    """
    if new_prefix == source_prefix:
        raise ValueError(
            "new_prefix must differ from source_prefix to avoid "
            "overwriting the original feature family."
        )

    source_cols = list_stat_columns(df, source_prefix)
    sensors = sensor_ids_from_columns(source_cols)

    # Compute the per-row mean across the whole sensor family, then subtract.
    # Broadcasting aligns columns; the result is renamed in one go.
    row_mean = df[source_cols].mean(axis=1)
    centered = df[source_cols].sub(row_mean, axis=0)
    centered.columns = [f"{new_prefix}__{s}" for s in sensors]

    # Concatenate in a single pass to avoid DataFrame fragmentation when
    # the original frame has many existing columns (pandas warns about
    # repeated `__setitem__` for wide tables).
    if inplace:
        for col in centered.columns:
            df[col] = centered[col].to_numpy()
        return df
    return pd.concat([df, centered], axis=1, copy=False)


def feature_matrix(
    df: pd.DataFrame,
    stat_prefix: str,
    *,
    dropna_rows: bool = True,
    return_sensor_ids: bool = True,
) -> Tuple[np.ndarray, List[str], Optional[np.ndarray]]:
    """Extract a clean feature matrix for one statistic family.

    Args:
        df: Wide fact table.
        stat_prefix: Statistic family, e.g. ``"max_drop_dev"``.
        dropna_rows: If True, drop rows where any feature is NaN. We
            return the row mask so callers can subset their target
            vector consistently.
        return_sensor_ids: If True, also return the sensor ids
            corresponding to the columns of ``X``.

    Returns:
        Tuple ``(X, sensor_ids, kept_row_mask)`` where:

        - ``X``  is a ``(n_kept_rows, n_sensors)`` ``float64`` array.
        - ``sensor_ids``  is a list of length ``n_sensors``.
        - ``kept_row_mask``  is a boolean array of length ``len(df)``
          marking the rows kept (or ``None`` if ``dropna_rows`` is
          False).
    """
    cols = list_stat_columns(df, stat_prefix)
    sub = df[cols]

    if dropna_rows:
        mask = ~sub.isna().any(axis=1).to_numpy()
        X = sub.to_numpy(dtype=np.float64, copy=True)[mask]
    else:
        mask = None
        X = sub.to_numpy(dtype=np.float64, copy=True)

    sensor_ids = sensor_ids_from_columns(cols) if return_sensor_ids else []
    return X, sensor_ids, mask
