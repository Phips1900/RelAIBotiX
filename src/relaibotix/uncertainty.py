"""Uncertainty analysis of the reliability estimates.

Two steps:

``run_uncertainty``
    Varies the inputs of one configuration (one labeled recording set and one
    robot configuration) and stores the resulting measures:

    * sampling: bootstrap over the executions,
    * torque reference: the torque at which a joint counts as fully loaded,
      as a fraction of its torque limit,
    * component data: lognormal draws of the baseline failure probabilities
      with error factor ``EF`` (95th percentile / median), either with one
      shared factor for all joints or independent factors.

``compare_runs``
    Compares two such runs and reports, for P_F and MTTF, whether the
    difference is resolved by the bootstrap and keeps its direction under the
    torque reference and the component data. A comparison is robust if it is
    resolved, keeps its direction for every torque reference and every shared
    draw, and for at least 95 % of the independent draws.

The component draws are paired between runs: both runs use the same seed and
the same component list, so draw ``i`` applies the same factors to both.
Model-form variants (Markov order, load-life term) replace parts of the model
rather than its inputs and are not part of this module.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .behavioral import BehavioralAnalyzer, BehavioralResult
from .reliability import RobotConfig, analyze_reliability

MEASURES = ("p_sys", "mttf_h", "mean_duration_s", "hazard_rate_per_s")
METRICS = (("P_F", "p_sys"), ("MTTF", "mttf_h"))
Z_95 = 1.645


@dataclass(frozen=True)
class UncertaintySettings:
    resamples: int = 1000
    draws: int = 400
    error_factor: float = 3.0
    torque_fractions: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5, 1.0)
    seed: int = 1
    exposure_model: str = "additive_normalized"
    independent_threshold: float = 0.95

    def to_json(self) -> dict[str, object]:
        return dataclasses.asdict(self)


@dataclass
class UncertaintyRun:
    point: dict[str, float]
    bootstrap: pd.DataFrame
    torque_reference: pd.DataFrame
    component_draws: dict[str, pd.DataFrame]
    settings: UncertaintySettings
    components: list[str]
    metadata: dict[str, object] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        intervals = {}
        for name in MEASURES:
            low, high = np.percentile(self.bootstrap[name], [2.5, 97.5])
            intervals[name] = {
                "point": self.point[name],
                "low": float(low),
                "high": float(high),
                "relative_half_width": float((high - low) / 2 / self.point[name]),
            }
        return {
            "settings": self.settings.to_json(),
            "components": self.components,
            "executions": self.metadata.get("executions"),
            "intervals": intervals,
            "metadata": self.metadata,
        }

    def write(self, output: Path) -> None:
        output.mkdir(parents=True, exist_ok=True)
        self.bootstrap.to_csv(output / "bootstrap.csv", index=False)
        self.torque_reference.to_csv(output / "torque_reference.csv", index=False)
        for mode, frame in self.component_draws.items():
            frame.to_csv(output / f"component_draws_{mode}.csv", index=False)
        (output / "uncertainty.json").write_text(json.dumps(self.summary(), indent=2) + "\n")

    @classmethod
    def read(cls, directory: Path) -> UncertaintyRun:
        summary = json.loads((directory / "uncertainty.json").read_text())
        raw = dict(summary["settings"])
        raw["torque_fractions"] = tuple(raw["torque_fractions"])
        return cls(
            point={name: value["point"] for name, value in summary["intervals"].items()},
            bootstrap=pd.read_csv(directory / "bootstrap.csv"),
            torque_reference=pd.read_csv(directory / "torque_reference.csv"),
            component_draws={
                mode: pd.read_csv(directory / f"component_draws_{mode}.csv")
                for mode in ("shared", "independent")
            },
            settings=UncertaintySettings(**raw),
            components=list(summary["components"]),
            metadata=dict(summary.get("metadata", {})),
        )


# ---------------------------------------------------------------- measures


def rebuild(behavior: BehavioralResult, segments: pd.DataFrame, metrics: pd.DataFrame,
            base: pd.DataFrame | None = None) -> BehavioralResult:
    """Return a behavioral result whose summaries are recomputed from the given rows."""

    replacement = dict(
        segments=segments,
        joint_metrics=metrics,
        skill_summary=BehavioralAnalyzer._summarize_skills(segments),
        joint_summary=BehavioralAnalyzer._summarize_joints(metrics),
    )
    if base is not None and not base.empty:
        replacement.update(base_metrics=base, base_summary=BehavioralAnalyzer._summarize_base(base))
    return dataclasses.replace(behavior, **replacement)


def measures(behavior: BehavioralResult, config: RobotConfig,
             exposure_model: str = "additive_normalized") -> dict[str, float]:
    result = analyze_reliability(behavior, config, exposure_model=exposure_model)
    probability = float(result.dtmc_solution.failure_probability)
    duration = float(behavior.segments["duration"].sum()) / behavior.segments["episode_key"].nunique()
    return {
        "p_sys": probability,
        "mttf_h": float(result.repeated_run_mttf.hours),
        "mean_duration_s": duration,
        "hazard_rate_per_s": probability / duration,
    }


# ---------------------------------------------------------------- layers


def bootstrap(behavior: BehavioralResult, config: RobotConfig, resamples: int, seed: int,
              exposure_model: str = "additive_normalized") -> pd.DataFrame:
    """Resample the executions with replacement and recompute the measures."""

    tables = {"segments": behavior.segments, "joint_metrics": behavior.joint_metrics}
    if not behavior.base_metrics.empty and "episode_key" in behavior.base_metrics:
        tables["base_metrics"] = behavior.base_metrics
    tables = {name: frame.reset_index(drop=True) for name, frame in tables.items()}
    groups = {name: frame.groupby("episode_key").indices for name, frame in tables.items()}
    keys = np.array(sorted(tables["segments"]["episode_key"].unique()))
    rng = np.random.default_rng(seed)
    rows = []
    for draw in range(resamples):
        chosen = rng.choice(keys, size=keys.size, replace=True)
        resampled = {}
        for name, frame in tables.items():
            parts = [groups[name].get(key, np.empty(0, dtype=int)) for key in chosen]
            index = np.concatenate(parts)
            copy = frame.iloc[index].copy()
            position = np.repeat(np.arange(chosen.size), [part.size for part in parts])
            copy["episode_key"] = [f"{chosen[i]}__b{i}" for i in position]
            if "episode_id" in copy:
                copy["episode_id"] = position
            resampled[name] = copy.reset_index(drop=True)
        rebuilt = rebuild(behavior, resampled["segments"], resampled["joint_metrics"],
                          resampled.get("base_metrics"))
        rows.append({"resample": draw, **measures(rebuilt, config, exposure_model)})
    return pd.DataFrame(rows)


def with_torque_fraction(config: RobotConfig, fraction: float) -> RobotConfig:
    """Set the torque reference of every component to ``fraction`` of its torque limit."""

    base = config.exposure_assumptions.normalized_product_reference_fraction
    components = {}
    for name, component in config.components.items():
        references = dict(component.exposure_references)
        if "effort" in references:
            references["effort"] *= fraction / base
        components[name] = dataclasses.replace(component, exposure_references=references)
    return dataclasses.replace(config, components=components)


def torque_reference_sweep(analyze: Callable[[RobotConfig], BehavioralResult], config: RobotConfig,
                           fractions: Sequence[float],
                           exposure_model: str = "additive_normalized") -> pd.DataFrame:
    rows = []
    for fraction in fractions:
        varied = with_torque_fraction(config, fraction)
        rows.append({"torque_fraction": fraction, **measures(analyze(varied), varied, exposure_model)})
    return pd.DataFrame(rows)


def draw_factors(rng: np.random.Generator, components: Sequence[str], mode: str,
                 error_factor: float) -> dict[str, float]:
    """Lognormal factors with median 1 and 95th percentile ``error_factor``."""

    sigma = np.log(error_factor) / Z_95
    joint_factor = float(np.exp(rng.normal(0.0, sigma)))
    return {
        name: joint_factor if (mode == "shared" and name.startswith("joint_"))
        else float(np.exp(rng.normal(0.0, sigma)))
        for name in components
    }


def component_draws(behavior: BehavioralResult, config: RobotConfig, draws: int, mode: str,
                    error_factor: float, seed: int,
                    exposure_model: str = "additive_normalized") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(config.components)
    rows = []
    for draw in range(draws):
        factors = draw_factors(rng, names, mode, error_factor)
        components = {
            name: dataclasses.replace(component,
                                      failure_probability=component.failure_probability * factors[name])
            for name, component in config.components.items()
        }
        varied = dataclasses.replace(config, components=components)
        result = analyze_reliability(behavior, varied, exposure_model=exposure_model)
        rows.append({"draw": draw, "p_sys": float(result.dtmc_solution.failure_probability),
                     "mttf_h": float(result.repeated_run_mttf.hours)})
    return pd.DataFrame(rows)


def run_uncertainty(analyze: Callable[[RobotConfig], BehavioralResult], config: RobotConfig,
                    settings: UncertaintySettings = UncertaintySettings(),
                    progress: Callable[[str], None] | None = None,
                    bootstrap_seed: int | None = None) -> UncertaintyRun:
    """Run all layers for one configuration.

    ``analyze`` maps a robot configuration to the behavioral result of the
    recordings; it is called again for every torque reference. The executions
    of two configurations are independent samples, so each run draws its own
    bootstrap seed unless one is given; it is stored for reproducibility. The
    component draws use ``settings.seed`` so that they are paired between runs.
    """

    say = progress or (lambda message: None)
    behavior = analyze(config)
    point = measures(behavior, config, settings.exposure_model)
    say(f"Point estimate: P_F = {point['p_sys']:.4g}, MTTF = {point['mttf_h']:.6g} h")
    say(f"Bootstrap over executions ({settings.resamples} resamples)")
    if bootstrap_seed is None:
        bootstrap_seed = int(np.random.SeedSequence().generate_state(1)[0])
    sampled = bootstrap(behavior, config, settings.resamples, bootstrap_seed, settings.exposure_model)
    say(f"Torque reference ({len(settings.torque_fractions)} values)")
    sweep = torque_reference_sweep(analyze, config, settings.torque_fractions, settings.exposure_model)
    draws = {}
    for offset, mode in enumerate(("shared", "independent")):
        say(f"Component data, {mode} ({settings.draws} draws, EF {settings.error_factor:g})")
        draws[mode] = component_draws(behavior, config, settings.draws, mode, settings.error_factor,
                                      settings.seed + 1 + offset, settings.exposure_model)
    return UncertaintyRun(
        point=point,
        bootstrap=sampled,
        torque_reference=sweep,
        component_draws=draws,
        settings=settings,
        components=list(config.components),
        metadata={"executions": int(behavior.segments["episode_key"].nunique()),
                  "bootstrap_seed": bootstrap_seed},
    )


# ---------------------------------------------------------------- comparison


def _keep(ratios: Sequence[float] | pd.Series, direction: float) -> float:
    values = np.asarray(ratios, dtype=float)
    return float((np.sign(values - 1.0) == direction).mean()) if values.size else float("nan")


def compare_runs(a: UncertaintyRun, b: UncertaintyRun) -> pd.DataFrame:
    """Compare configuration ``a`` with ``b``; ratios are a / b."""

    if a.components != b.components:
        raise ValueError("The runs use different components; component draws cannot be paired.")
    for name in ("draws", "error_factor", "seed"):
        if getattr(a.settings, name) != getattr(b.settings, name):
            raise ValueError(f"The runs use different settings ({name}); rerun with the same values.")
    threshold = a.settings.independent_threshold
    rows = []
    for label, column in METRICS:
        ratio = a.point[column] / b.point[column]
        direction = float(np.sign(ratio - 1.0))
        count = min(len(a.bootstrap), len(b.bootstrap))
        boot = a.bootstrap[column].to_numpy()[:count] / b.bootstrap[column].to_numpy()[:count]
        low, high = np.percentile(boot, [2.5, 97.5])
        sweep = (a.torque_reference.set_index("torque_fraction")[column]
                 / b.torque_reference.set_index("torque_fraction")[column]).dropna()
        row = {
            "metric": label,
            "a": a.point[column],
            "b": b.point[column],
            "ratio": ratio,
            "bootstrap_low": float(low),
            "bootstrap_high": float(high),
            "resolved": bool(low > 1.0 or high < 1.0),
            "torque_reference_keep": _keep(sweep, direction),
        }
        for mode in ("shared", "independent"):
            row[f"component_{mode}_keep"] = _keep(
                a.component_draws[mode][column] / b.component_draws[mode][column], direction)
        row["robust"] = bool(
            row["resolved"]
            and row["torque_reference_keep"] == 1.0
            and row["component_shared_keep"] == 1.0
            and row["component_independent_keep"] >= threshold
        )
        rows.append(row)
    return pd.DataFrame(rows)
