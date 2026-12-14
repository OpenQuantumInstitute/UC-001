"""Leak simulation campaign package.

Take any EPANET ``.inp`` file and a YAML configuration, run a controlled
hydraulic simulation campaign with leak injection, and produce a fact table
ready for downstream mutual-information / mRMR analysis.

The submodules are imported lazily to avoid cascading import failures when
optional heavy dependencies (e.g. WNTR) are missing in a given environment.

Typical use::

    from simulations.config import load_config
    from simulations.wn_setup import load_and_normalize
    from simulations.scenarios import build_scenario_table
    from simulations.run_campaign import run, run_baseline

Public submodules
-----------------
- ``config``         typed YAML loading and validation
- ``wn_setup``       network loading, options surfacing, pattern install
- ``sensors``        candidate sensor set resolution
- ``scenarios``      scenario table construction
- ``noise``          demand-noise injection
- ``leak_models``    emitter (DDA) and add_leak (PDA) primitives
- ``summary_stats``  per-(scenario, sensor) summary statistics
- ``calibration``    detection-threshold calibration via bootstrap
- ``run_campaign``   end-to-end loop
- ``qc``             quality checks and MI preview
- ``io``             fact-table parquet I/O
"""

__all__ = [
    "calibration",
    "config",
    "io",
    "leak_models",
    "noise",
    "qc",
    "run_campaign",
    "scenarios",
    "sensors",
    "summary_stats",
    "wn_setup",
]
