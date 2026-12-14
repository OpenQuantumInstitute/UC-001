"""Typed configuration for the leak simulation campaign.

Every knob exposed by :mod:`simulations` is declared here as a dataclass with
defaults, allowed values and a short documentation string. ``load_config``
parses a YAML file and returns a fully validated :class:`CampaignConfig`.

Design rationale
----------------
Both prior notebooks (``0__wntr_simulation`` and ``5__sensor_leak_detection``)
hard-coded magic numbers (P_NOMINAL, DEMAND_SIGMA, N_NOISE_SIMS, the 6% leak
factor, …) which made comparisons across networks ambiguous. By centralising
the knobs in a typed object we:

1. fail fast on typos and out-of-range values,
2. snapshot the exact configuration alongside the produced fact table, and
3. allow the same notebook to run on any EPANET ``.inp`` without code edits.

References
----------
- WNTR options reference: https://usepa.github.io/WNTR/options.html
- WNTR hydraulics overview: https://usepa.github.io/WNTR/hydraulics.html
- EPANET 2.2 user manual, section 11.1 (hydraulic options).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import yaml

logger = logging.getLogger(__name__)


EngineType = Literal["dda", "pda", "both"]
PatternMode = Literal["use_existing", "apply_diurnal_24h", "from_csv"]
PatternApply = Literal["first_only", "all_categories"]
NoiseMode = Literal["per_sim", "per_hour", "per_hour_correlated"]
SensorMode = Literal["all_junctions", "list", "from_results_json"]
LocationMode = Literal["all_junctions", "list"]
MagnitudeMode = Literal["grid", "lognormal"]


# Default 24h residential demand pattern reused across notebooks 0 and 5.
DEFAULT_DIURNAL_24H: Tuple[float, ...] = (
    0.40, 0.35, 0.30, 0.28, 0.30, 0.45,
    0.80, 1.30, 1.60, 1.40, 1.10, 0.95,
    0.90, 0.85, 0.80, 0.85, 1.00, 1.15,
    1.50, 1.55, 1.30, 1.00, 0.70, 0.50,
)


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

@dataclass
class EngineConfig:
    """Hydraulic engine and leak-physics parameters."""

    engine: EngineType = "dda"
    emitter_exponent: float = 0.5
    p_nominal_m: float = 30.0
    pda_discharge_coeff: float = 0.75
    pda_leak_start_s: int = 0
    pda_leak_end_s: Optional[int] = None  # None => whole simulation
    # PDA thresholds. WNTR's defaults (required_pressure=0.07 m,
    # minimum_pressure=0 m) make PDA degenerate to DDA -- the junction
    # always receives full demand whenever pressure > 0.07 m, so leaks
    # never trigger throttling. We default to the conventional urban
    # design pressure (30 m) for required, 0 m for minimum.
    # Reference: https://usepa.github.io/WNTR/hydraulics.html#pressure-dependent-demand-simulation
    pda_required_pressure_m: float = 30.0
    pda_minimum_pressure_m: float = 0.0

    def validate(self) -> None:
        if self.engine not in ("dda", "pda", "both"):
            raise ValueError(f"engine must be one of dda/pda/both, got {self.engine!r}")
        if not (0.0 < self.emitter_exponent <= 2.0):
            raise ValueError(
                f"emitter_exponent must be in (0, 2], got {self.emitter_exponent}"
            )
        if self.p_nominal_m <= 0:
            raise ValueError(f"p_nominal_m must be > 0, got {self.p_nominal_m}")
        if not (0.0 < self.pda_discharge_coeff <= 1.0):
            raise ValueError(
                f"pda_discharge_coeff must be in (0, 1], got {self.pda_discharge_coeff}"
            )
        if self.pda_minimum_pressure_m < 0:
            raise ValueError(
                f"pda_minimum_pressure_m must be >= 0, got {self.pda_minimum_pressure_m}"
            )
        if self.pda_required_pressure_m <= self.pda_minimum_pressure_m:
            raise ValueError(
                f"pda_required_pressure_m ({self.pda_required_pressure_m}) must be > "
                f"pda_minimum_pressure_m ({self.pda_minimum_pressure_m})"
            )


@dataclass
class PatternConfig:
    """Demand-pattern installation policy."""

    mode: PatternMode = "apply_diurnal_24h"
    apply_to: PatternApply = "all_categories"
    csv_path: Optional[str] = None
    pattern_name: str = "diurnal"
    values: Optional[List[float]] = None  # filled in by load_config if mode != csv

    def validate(self) -> None:
        if self.mode not in ("use_existing", "apply_diurnal_24h", "from_csv"):
            raise ValueError(f"pattern.mode invalid: {self.mode!r}")
        if self.apply_to not in ("first_only", "all_categories"):
            raise ValueError(f"pattern.apply_to invalid: {self.apply_to!r}")
        if self.mode == "from_csv" and not self.csv_path:
            raise ValueError("pattern.csv_path required when mode == 'from_csv'")


@dataclass
class TimeConfig:
    """Time discretisation."""

    duration_hours: int = 24
    hydraulic_timestep_s: int = 3600
    report_timestep_s: int = 3600

    def validate(self) -> None:
        if self.duration_hours <= 0:
            raise ValueError(f"duration_hours must be > 0, got {self.duration_hours}")
        if self.hydraulic_timestep_s <= 0:
            raise ValueError("hydraulic_timestep_s must be > 0")
        if self.report_timestep_s <= 0:
            raise ValueError("report_timestep_s must be > 0")
        total_s = self.duration_hours * 3600
        if total_s % self.hydraulic_timestep_s != 0:
            logger.warning(
                "duration_hours (%d) not a multiple of hydraulic_timestep_s (%d); "
                "EPANET will round down.",
                self.duration_hours,
                self.hydraulic_timestep_s,
            )


@dataclass
class MagnitudeConfig:
    """Leak magnitude sampling policy."""

    mode: MagnitudeMode = "grid"
    grid_lps: List[float] = field(default_factory=lambda: [10.0, 25.0, 50.0, 75.0, 100.0])
    lognormal_median_lps: float = 50.0
    lognormal_sigma: float = 0.8
    lognormal_n: int = 50
    lognormal_clip_lps: Tuple[float, float] = (5.0, 150.0)

    def validate(self) -> None:
        if self.mode not in ("grid", "lognormal"):
            raise ValueError(f"magnitudes.mode invalid: {self.mode!r}")
        if self.mode == "grid" and not self.grid_lps:
            raise ValueError("magnitudes.grid_lps must be non-empty when mode='grid'")
        if any(q <= 0 for q in self.grid_lps):
            raise ValueError("all grid leak magnitudes must be > 0 L/s")
        if self.mode == "lognormal":
            if self.lognormal_median_lps <= 0:
                raise ValueError("lognormal_median_lps must be > 0")
            if self.lognormal_sigma <= 0:
                raise ValueError("lognormal_sigma must be > 0")
            if self.lognormal_n <= 0:
                raise ValueError("lognormal_n must be > 0")
            lo, hi = self.lognormal_clip_lps
            if not (0 < lo < hi):
                raise ValueError("lognormal_clip_lps must satisfy 0 < lo < hi")


@dataclass
class ScenarioConfig:
    """Scenario enumeration."""

    locations_mode: LocationMode = "all_junctions"
    locations_list: List[str] = field(default_factory=list)
    magnitudes: MagnitudeConfig = field(default_factory=MagnitudeConfig)
    replicates_per_scenario: int = 0
    leak_window_hours: Optional[Tuple[int, int]] = None  # None => full duration

    def validate(self) -> None:
        if self.locations_mode not in ("all_junctions", "list"):
            raise ValueError(f"scenarios.locations_mode invalid: {self.locations_mode!r}")
        if self.locations_mode == "list" and not self.locations_list:
            raise ValueError(
                "scenarios.locations_list must be non-empty when locations_mode='list'"
            )
        if self.replicates_per_scenario < 0:
            raise ValueError("replicates_per_scenario must be >= 0")
        self.magnitudes.validate()


@dataclass
class NoiseConfig:
    """Demand-noise injection policy."""

    enabled: bool = True
    sigma: float = 0.15
    mode: NoiseMode = "per_hour"
    correlation: float = 0.0
    min_factor: float = 0.1

    def validate(self) -> None:
        if self.mode not in ("per_sim", "per_hour", "per_hour_correlated"):
            raise ValueError(f"noise.mode invalid: {self.mode!r}")
        if self.sigma < 0:
            raise ValueError("noise.sigma must be >= 0")
        if not (0.0 <= self.correlation <= 1.0):
            raise ValueError("noise.correlation must be in [0, 1]")
        if self.min_factor <= 0:
            raise ValueError("noise.min_factor must be > 0")


@dataclass
class SensorConfig:
    """Sensor candidate set."""

    mode: SensorMode = "all_junctions"
    sensors_list: List[str] = field(default_factory=list)
    results_json_path: Optional[str] = None
    results_json_mode: Optional[str] = None  # e.g. 'global', 'dmm', 'weighted'

    def validate(self) -> None:
        if self.mode not in ("all_junctions", "list", "from_results_json"):
            raise ValueError(f"sensors.mode invalid: {self.mode!r}")
        if self.mode == "list" and not self.sensors_list:
            raise ValueError("sensors.sensors_list required when mode='list'")
        if self.mode == "from_results_json":
            if not self.results_json_path:
                raise ValueError("sensors.results_json_path required when mode='from_results_json'")
            if not self.results_json_mode:
                raise ValueError("sensors.results_json_mode required when mode='from_results_json'")


@dataclass
class CalibrationConfig:
    """Threshold calibration policy (P-percentile of no-leak max-drop)."""

    enabled: bool = True
    n_sims: int = 200
    percentile: float = 95.0
    bootstrap_iters: int = 1000

    def validate(self) -> None:
        if self.n_sims <= 0:
            raise ValueError("calibration.n_sims must be > 0")
        if not (0.0 < self.percentile < 100.0):
            raise ValueError("calibration.percentile must be in (0, 100)")
        if self.bootstrap_iters < 0:
            raise ValueError("calibration.bootstrap_iters must be >= 0")


@dataclass
class StatsConfig:
    """Which summary statistics to compute per (scenario, sensor)."""

    max_drop: bool = True
    mean_drop: bool = True
    std_drop: bool = True
    auc_drop: bool = True
    t_argmax: bool = True

    def validate(self) -> None:
        if not any(asdict(self).values()):
            raise ValueError("at least one summary statistic must be enabled")


@dataclass
class CampaignConfig:
    """Top-level configuration for one leak-simulation campaign.

    Loaded from YAML via :func:`load_config`. All sub-configs are validated on
    construction.
    """

    wdn_name: str = "default"
    inp_path: str = ""
    output_path: str = ""
    random_seed: int = 42
    log_level: str = "INFO"

    engine: EngineConfig = field(default_factory=EngineConfig)
    pattern: PatternConfig = field(default_factory=PatternConfig)
    time: TimeConfig = field(default_factory=TimeConfig)
    scenarios: ScenarioConfig = field(default_factory=ScenarioConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    stats: StatsConfig = field(default_factory=StatsConfig)

    demand_multiplier_override: Optional[float] = None
    fail_on_qc: bool = False

    def validate(self) -> None:
        """Run all sub-config validators and check cross-field consistency."""
        if not self.inp_path:
            raise ValueError("inp_path must be set")
        if not Path(self.inp_path).exists():
            raise FileNotFoundError(f"inp_path does not exist: {self.inp_path}")
        if not self.output_path:
            raise ValueError("output_path must be set")
        self.engine.validate()
        self.pattern.validate()
        self.time.validate()
        self.scenarios.validate()
        self.noise.validate()
        self.sensors.validate()
        self.calibration.validate()
        self.stats.validate()
        if self.demand_multiplier_override is not None and self.demand_multiplier_override <= 0:
            raise ValueError("demand_multiplier_override must be > 0 when set")

    def to_dict(self) -> Dict[str, Any]:
        """Plain dict snapshot (suitable for YAML dump alongside results)."""
        return asdict(self)


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------

def _build_subconfig(cls, raw: Optional[Dict[str, Any]]):
    """Instantiate a dataclass from a (possibly None or partial) dict."""
    if raw is None:
        return cls()
    # Nested MagnitudeConfig inside ScenarioConfig.
    if cls is ScenarioConfig and "magnitudes" in raw:
        raw = dict(raw)
        raw["magnitudes"] = _build_subconfig(MagnitudeConfig, raw["magnitudes"])
    known = {f for f in cls.__dataclass_fields__}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown keys in {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def load_config(yaml_path: Union[str, Path]) -> CampaignConfig:
    """Load and validate a campaign configuration YAML.

    Args:
        yaml_path: Path to the YAML file.

    Returns:
        A fully-validated :class:`CampaignConfig`.

    Raises:
        FileNotFoundError: If ``yaml_path`` or ``inp_path`` does not exist.
        ValueError: On any schema or value error in the YAML.
    """
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"config YAML not found: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    
    yaml_dir = yaml_path.parent

    top_keys = {
        "wdn_name", "inp_path", "output_path", "random_seed", "log_level",
        "engine", "pattern", "time", "scenarios", "noise", "sensors",
        "calibration", "stats", "demand_multiplier_override", "fail_on_qc",
    }
    unknown = set(raw) - top_keys
    if unknown:
        raise ValueError(f"unknown top-level keys in {yaml_path}: {sorted(unknown)}")

    raw_inp = raw.get("inp_path", "")
    if raw_inp and not Path(raw_inp).is_absolute():
        raw["inp_path"] = str((yaml_dir.parent / raw_inp).resolve())

    raw_out = raw.get("output_path", "")
    if raw_out and not Path(raw_out).is_absolute():
        raw["output_path"] = str((yaml_dir.parent / raw_out).resolve())

    cfg = CampaignConfig(
        wdn_name=raw.get("wdn_name", "default"),
        inp_path=raw.get("inp_path", ""),
        output_path=raw.get("output_path", ""),
        random_seed=int(raw.get("random_seed", 42)),
        log_level=raw.get("log_level", "INFO"),
        engine=_build_subconfig(EngineConfig, raw.get("engine")),
        pattern=_build_subconfig(PatternConfig, raw.get("pattern")),
        time=_build_subconfig(TimeConfig, raw.get("time")),
        scenarios=_build_subconfig(ScenarioConfig, raw.get("scenarios")),
        noise=_build_subconfig(NoiseConfig, raw.get("noise")),
        sensors=_build_subconfig(SensorConfig, raw.get("sensors")),
        calibration=_build_subconfig(CalibrationConfig, raw.get("calibration")),
        stats=_build_subconfig(StatsConfig, raw.get("stats")),
        demand_multiplier_override=raw.get("demand_multiplier_override"),
        fail_on_qc=bool(raw.get("fail_on_qc", False)),
    )

    if cfg.pattern.mode == "apply_diurnal_24h" and cfg.pattern.values is None:
        cfg.pattern.values = list(DEFAULT_DIURNAL_24H)

    cfg.validate()
    return cfg


def snapshot_config(cfg: CampaignConfig, out_path: Union[str, Path]) -> Path:
    """Write the resolved config (including injected defaults) next to results.

    Returns the path written.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)
    return out_path
