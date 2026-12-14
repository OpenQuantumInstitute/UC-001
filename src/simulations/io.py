"""Fact-table I/O — wide-format parquet for MI, long-format for debugging.

Two artefacts per campaign run, saved under
``<output_path>/<wdn_name>/``:

- ``fact_table_wide.parquet``  primary input for the MI / dissimilarity step.
- ``fact_table_long.parquet``  one row per (scenario, sensor); useful for QC
                               plots and tidy-data tooling.

Both are written via ``pyarrow`` so columns keep their dtypes (booleans,
integers, floats) without CSV-style casting losses.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def save_facts(
    df_wide: pd.DataFrame,
    df_long: pd.DataFrame,
    output_dir: Path | str,
    wdn_name: str,
    config_snapshot: Optional[dict] = None,
) -> dict:
    """Write the wide & long fact tables and an optional config snapshot.

    Returns a dict of written paths for downstream logging.
    """
    out = Path(output_dir) / wdn_name
    out.mkdir(parents=True, exist_ok=True)

    wide_path = out / "fact_table_wide.parquet"
    long_path = out / "fact_table_long.parquet"

    df_wide.to_parquet(wide_path, index=False)
    df_long.to_parquet(long_path, index=False)

    snap_path: Optional[Path] = None
    if config_snapshot is not None:
        snap_path = out / "simulation_config.snapshot.json"
        with snap_path.open("w", encoding="utf-8") as fh:
            json.dump(config_snapshot, fh, indent=2, default=str)

    logger.info(
        "Wrote fact tables: %s (%d rows wide), %s (%d rows long)",
        wide_path, len(df_wide), long_path, len(df_long),
    )
    return {
        "wide": str(wide_path),
        "long": str(long_path),
        "snapshot": str(snap_path) if snap_path else None,
    }


def load_facts(output_dir: Path | str, wdn_name: str) -> dict:
    """Load both fact tables back into DataFrames."""
    out = Path(output_dir) / wdn_name
    return {
        "wide": pd.read_parquet(out / "fact_table_wide.parquet"),
        "long": pd.read_parquet(out / "fact_table_long.parquet"),
    }
