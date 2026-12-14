"""End-to-end campaign loop.

Responsibilities:

- Run a single noise-free **baseline** simulation and store the pressure
  time series.
- For each row of the scenario table, apply optional demand noise, inject
  the leak, run the simulator (DDA, PDA, or both), extract per-sensor
  summary statistics, and append a row to the fact table.
- Catch simulator errors per scenario without aborting the campaign; the
  failing row is kept with ``ok=False`` and the error message so it can be
  inspected later. There is **no silent fallback** to a constant-demand
  pseudo-leak.

Design rationale
----------------
To avoid parsing the model for every leak scenario, the loop reuses a single
``WaterNetworkModel`` and calls ``wn.reset_initial_values()`` between runs.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import wntr
from tqdm.auto import tqdm

from simulations.config import CampaignConfig, EngineConfig
from simulations.leak_models import (
    clear_emitter_leak,
    clear_pda_leak,
    set_emitter_leak,
    set_pda_leak,
)
from simulations.noise import (
    apply_demand_noise,
    clear_noisy_patterns,
    restore_base_demand,
)
from simulations.summary_stats import compute_drop_series, extract_row
from simulations.wn_setup import reset_initial_state

logger = logging.getLogger(__name__)

ProgressMode = Literal["tqdm", "log", "print", "none"]


@dataclass
class _CampaignProgress:
    """Live progress reporting for the scenario loop.

    ``tqdm`` updates in place (best for Jupyter); ``log`` / ``print`` emit
    a line every ``log_interval`` scenarios; ``none`` disables all output.
    """

    n_total: int
    mode: ProgressMode = "tqdm"
    log_interval: int = 100
    _pbar: Optional[tqdm] = None
    t_start: float = 0.0

    def __post_init__(self) -> None:
        self.log_interval = max(int(self.log_interval), 1)
        self.t_start = time.time()
        if self.mode == "tqdm":
            self._pbar = tqdm(
                total=self.n_total,
                desc="Campaign",
                unit="sim",
                dynamic_ncols=True,
                mininterval=0.3,
            )

    def update(self, i: int, n_ok: int, n_fail: int) -> None:
        """Report progress after completing scenario ``i`` (1-based)."""
        if self.mode == "none":
            return

        dt = time.time() - self.t_start
        rate = i / max(dt, 1e-9)
        eta = (self.n_total - i) / max(rate, 1e-9)
        pct = 100.0 * i / self.n_total

        if self._pbar is not None:
            self._pbar.update(1)
            self._pbar.set_postfix(
                ok=n_ok,
                fail=n_fail,
                rate=f"{rate:.1f}/s",
                refresh=False,
            )

        if self.mode in ("log", "print") and (
            i % self.log_interval == 0 or i == self.n_total
        ):
            msg = (
                f"Progress {i}/{self.n_total} ({pct:.1f}%) | "
                f"ok={n_ok} fail={n_fail} | {rate:.1f} sims/s | ETA {eta:.0f}s"
            )
            logger.info(msg)
            if self.mode == "print":
                print(msg, flush=True)

    def close(self) -> None:
        if self._pbar is not None:
            self._pbar.close()


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

@dataclass
class BaselineResult:
    """What we keep from the no-leak reference simulation."""

    pressure: pd.DataFrame                # rows = time [s], cols = nodes
    timestep_s: int
    sensor_labels: List[str]
    duration_s: int
    error_code: Optional[int]
    warning_code: Optional[int]


def run_baseline(
    wn: wntr.network.WaterNetworkModel,
    sensors: Sequence[str],
    cfg: CampaignConfig,
) -> BaselineResult:
    """Run one noise-free, leak-free simulation and return the pressure series.

    The engine used here MUST match the engine used by the leak loop --
    otherwise drops = baseline - leak would mix two different physical
    models in the same subtraction. For ``engine='both'`` we default to
    DDA and warn; a clean ``engine='both'`` workflow needs two baselines
    (one per engine), which is a future enhancement.
    """
    baseline_engine = cfg.engine.engine
    if baseline_engine == "both":
        logger.warning(
            "engine='both' uses DDA for the baseline. PDA leak drops will be "
            "subtracted from a DDA baseline (model mixing). For accurate PDA "
            "results, run a separate campaign with engine='pda'."
        )
        baseline_engine = "dda"
    logger.info(
        "Running baseline simulation (engine=%s, no leak, no noise).",
        baseline_engine,
    )
    sim = _make_simulator(wn, engine=baseline_engine, engine_cfg=cfg.engine)
    results = sim.run_sim()
    pressure = results.node["pressure"]
    err = _safe_attr(results, "error_code")
    warn = _safe_attr(results, "warning_code")
    if err:
        logger.warning("Baseline simulation reported error_code=%s", err)
    if warn:
        logger.info("Baseline simulation reported warning_code=%s", warn)
    return BaselineResult(
        pressure=pressure,
        timestep_s=cfg.time.report_timestep_s,
        sensor_labels=list(sensors),
        duration_s=cfg.time.duration_hours * 3600,
        error_code=err,
        warning_code=warn,
    )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(
    wn: wntr.network.WaterNetworkModel,
    cfg: CampaignConfig,
    scenarios_df: pd.DataFrame,
    baseline: BaselineResult,
    base_pattern_values: np.ndarray,
    progress: int = 100,
    progress_mode: ProgressMode = "tqdm",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Iterate over the scenario table and return (wide, long) fact tables.

    Args:
        wn: A loaded network already configured by :func:`wn_setup.load_and_normalize`.
        cfg: The validated campaign configuration.
        scenarios_df: Output of :func:`scenarios.build_scenario_table`.
        baseline: Result of :func:`run_baseline`.
        base_pattern_values: The (noise-free) pattern multipliers, used as
            the noise reference for ``per_hour`` modes.
        progress: For ``progress_mode='log'`` or ``'print'``, emit a line
            every ``progress`` scenarios. Ignored for ``'tqdm'`` (updates
            every scenario) and ``'none'``.
        progress_mode: How to surface progress:

            - ``'tqdm'`` (default): live bar with %%, rate, ok/fail counts.
            - ``'log'``: ``logger.info`` every ``progress`` scenarios
              (requires logging configured, e.g. ``basicConfig``).
            - ``'print'``: same text as ``'log'`` but via ``print(flush=True)``
              so Jupyter shows lines without logging setup.
            - ``'none'``: silent (useful in tests).

    Returns:
        ``(df_wide, df_long)`` — see :mod:`simulations.io` for the schema.
    """
    rng = np.random.default_rng(cfg.random_seed + 7)
    sensors = baseline.sensor_labels
    pattern_name = cfg.pattern.pattern_name
    base_values = _snapshot_base_values(wn)
    original_pattern_per_junction = _snapshot_pattern_assignment(wn)

    engines: List[str] = (
        ["dda"] if cfg.engine.engine == "dda"
        else ["pda"] if cfg.engine.engine == "pda"
        else ["dda", "pda"]
    )

    wide_rows: List[Dict] = []
    long_rows: List[Dict] = []
    n_total = len(scenarios_df)
    n_ok = 0
    n_fail = 0

    reporter = _CampaignProgress(
        n_total,
        mode=progress_mode,
        log_interval=progress,
    )
    logger.info(
        "Starting campaign: %d scenarios (progress_mode=%s).",
        n_total,
        progress_mode,
    )

    for i, scen in enumerate(scenarios_df.itertuples(index=False), start=1):
        leak_node = scen.leak_node
        q_lps = float(scen.leak_lps)
        rep = int(scen.replicate_id)
        rep_seed = rng.integers(0, 2**31 - 1)
        rep_rng = np.random.default_rng(rep_seed)

        noise_prefix: Optional[str] = None
        if cfg.noise.enabled and (rep > 0 or cfg.noise.mode != "per_sim"):
            noise_prefix = apply_demand_noise(
                wn=wn,
                ncfg=cfg.noise,
                base_pattern=base_pattern_values,
                base_values=base_values,
                rng=rep_rng,
                pattern_name_prefix=f"noisy_s{int(scen.scenario_id)}",
            )

        scenario_drops: Optional[pd.DataFrame] = None
        ok_overall = True
        err_msg: Optional[str] = None
        warn_code: Optional[int] = None
        per_engine_drops: Dict[str, Optional[pd.DataFrame]] = {}

        for eng in engines:
            try:
                if eng == "dda":
                    set_emitter_leak(wn, leak_node, q_lps, cfg)
                else:
                    set_pda_leak(wn, leak_node, q_lps, cfg)
                sim = _make_simulator(wn, engine=eng, engine_cfg=cfg.engine)
                results = sim.run_sim()
                pressure = results.node["pressure"]
                drops = compute_drop_series(baseline.pressure, pressure, sensors)
                per_engine_drops[eng] = drops
                warn_code = _safe_attr(results, "warning_code") or warn_code
            except Exception as exc:  # noqa: BLE001
                ok_overall = False
                err_msg = f"{type(exc).__name__}: {exc}"
                per_engine_drops[eng] = None
                logger.warning(
                    "Scenario %d failed on engine=%s (node=%s, q=%.2f L/s): %s",
                    int(scen.scenario_id), eng, leak_node, q_lps, err_msg,
                )
            finally:
                if eng == "dda":
                    clear_emitter_leak(wn, leak_node)
                else:
                    clear_pda_leak(wn, leak_node)

        # Use DDA drops by default for the long table; both go to the wide
        # table with engine-suffixed columns when engine == 'both'.
        primary_eng = engines[0]
        scenario_drops = per_engine_drops.get(primary_eng)

        wide = {
            "scenario_id": int(scen.scenario_id),
            "leak_node": str(leak_node),
            "leak_lps": q_lps,
            "replicate_id": rep,
            "ok": ok_overall and scenario_drops is not None,
            "error_msg": err_msg or "",
            "warning_code": int(warn_code) if warn_code is not None else -1,
        }

        if scenario_drops is not None:
            for eng, dr in per_engine_drops.items():
                if dr is None:
                    continue
                row = extract_row(
                    dr, cfg.time.report_timestep_s, stats_cfg=cfg.stats
                )
                if cfg.engine.engine == "both":
                    row = {f"{k}__{eng}": v for k, v in row.items()}
                wide.update(row)
            n_ok += 1
            for sensor in scenario_drops.columns:
                long_rows.append({
                    "scenario_id": int(scen.scenario_id),
                    "leak_node": str(leak_node),
                    "leak_lps": q_lps,
                    "replicate_id": rep,
                    "sensor_node": str(sensor),
                    "max_drop": float(scenario_drops[sensor].max()),
                    "mean_drop": float(scenario_drops[sensor].mean()),
                    "std_drop": float(scenario_drops[sensor].std(ddof=0)),
                    "auc_drop": float(scenario_drops[sensor].sum())
                                * cfg.time.report_timestep_s / 3600.0,
                    "t_argmax": int(scenario_drops[sensor].to_numpy().argmax()),
                })
        else:
            n_fail += 1

        wide_rows.append(wide)

        # Per-replicate cleanup so the next iteration starts from a clean
        # slate. Restore pattern assignments BEFORE deleting the noisy
        # patterns, so the network is never in a state where a junction
        # references a dangling pattern name.
        if noise_prefix:
            _restore_pattern_assignment(wn, original_pattern_per_junction)
            clear_noisy_patterns(wn, noise_prefix)
        if cfg.noise.enabled and cfg.noise.mode == "per_sim":
            restore_base_demand(wn, base_values)
        reset_initial_state(wn)

        reporter.update(i, n_ok, n_fail)

    reporter.close()

    df_wide = pd.DataFrame(wide_rows)
    df_long = pd.DataFrame(long_rows) if long_rows else _empty_long()

    logger.info(
        "Campaign complete: %d scenarios, %d ok, %d failed.", n_total, n_ok, n_fail,
    )
    return df_wide, df_long


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_simulator(
    wn: wntr.network.WaterNetworkModel,
    engine: str,
    engine_cfg: Optional[EngineConfig] = None,
):
    """Instantiate the right WNTR simulator for the engine.

    In recent WNTR (>= 1.x) the ``mode`` kwarg of ``WNTRSimulator`` is
    deprecated; the demand model is selected via
    ``wn.options.hydraulic.demand_model``. We therefore mutate the option
    before constructing the simulator so the call stays version-stable.

    EPANET 2.2.0 (default of ``EpanetSimulator``) also respects
    ``demand_model``, so we set it explicitly here too.

    For PDA, we additionally set ``required_pressure`` and
    ``minimum_pressure`` from ``engine_cfg``. WNTR's library defaults
    (``required_pressure=0.07 m``) make PDA numerically indistinguishable
    from DDA because junctions always receive their full demand whenever
    pressure exceeds 0.07 m. Setting both thresholds explicitly is what
    turns PDA "on" in a meaningful way.

    Reference: https://usepa.github.io/WNTR/apidoc/wntr.sim.core.WNTRSimulator.html
    """
    if engine == "dda":
        wn.options.hydraulic.demand_model = "DD"
        return wntr.sim.EpanetSimulator(wn)
    if engine == "pda":
        wn.options.hydraulic.demand_model = "PDD"
        if engine_cfg is not None:
            wn.options.hydraulic.required_pressure = float(engine_cfg.pda_required_pressure_m)
            wn.options.hydraulic.minimum_pressure = float(engine_cfg.pda_minimum_pressure_m)
        return wntr.sim.WNTRSimulator(wn)
    raise ValueError(f"unknown engine: {engine!r}")


def _safe_attr(results, name: str) -> Optional[int]:
    """Read ``results.error_code`` / ``results.warning_code`` if present."""
    val = getattr(results, name, None)
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _snapshot_base_values(wn: wntr.network.WaterNetworkModel) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for jname, junction in wn.junctions():
        if junction.demand_timeseries_list:
            out[jname] = float(junction.demand_timeseries_list[0].base_value)
    return out


def _snapshot_pattern_assignment(
    wn: wntr.network.WaterNetworkModel,
) -> Dict[str, List[Optional[str]]]:
    out: Dict[str, List[Optional[str]]] = {}
    for jname, junction in wn.junctions():
        out[jname] = [ts.pattern_name for ts in junction.demand_timeseries_list]
    return out


def _restore_pattern_assignment(
    wn: wntr.network.WaterNetworkModel,
    snapshot: Dict[str, List[Optional[str]]],
) -> None:
    for jname, junction in wn.junctions():
        names = snapshot.get(jname, [])
        for ts, name in zip(junction.demand_timeseries_list, names):
            ts.pattern_name = name


def _empty_long() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "scenario_id", "leak_node", "leak_lps", "replicate_id",
            "sensor_node", "max_drop", "mean_drop", "std_drop",
            "auc_drop", "t_argmax",
        ]
    )
