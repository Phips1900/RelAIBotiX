"""Bridge behavioral exposure to per-skill reliability models."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import re

import pandas as pd

from relaibotix.behavioral.results import BehavioralResult

from .config import RobotConfig
from .dtmc import DTMCModel, DTMCSolution, RepeatedRunMTTF, solve_dtmc, solve_repeated_run_mttf
from .fault_tree import FaultTreeModel, bdd_probability, bottom_up_probability


@dataclass(frozen=True)
class ReliabilityResult:
    component_failures: pd.DataFrame
    fault_trees: dict[str, FaultTreeModel]
    skill_probabilities: pd.DataFrame
    dtmc: DTMCModel
    dtmc_solution: DTMCSolution
    repeated_run_mttf: RepeatedRunMTTF
    exposure_assumptions: dict[str, object]
    failure_probability_source: str
    behavior_thresholds_verified: bool | None
    exposure_model: str
    # Only filled when a component configures an optional failure mechanism.
    mechanism_failures: pd.DataFrame = field(default_factory=pd.DataFrame)

    def write_json(self, output_path: str | Path) -> Path:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        optional: dict[str, object] = {}
        if not self.mechanism_failures.empty:
            optional["mechanism_failures"] = json.loads(
                self.mechanism_failures.to_json(orient="records")
            )
        payload = {
            **optional,
            "exposure_model": self.exposure_model,
            "exposure_assumptions": self.exposure_assumptions,
            "failure_probability_source": self.failure_probability_source,
            "behavior_thresholds_verified": self.behavior_thresholds_verified,
            "component_failures": json.loads(self.component_failures.to_json(orient="records")),
            "skill_probabilities": json.loads(self.skill_probabilities.to_json(orient="records")),
            "fault_trees": {
                skill: {
                    "top_event": tree.top_event,
                    "basic_events": dict(tree.basic_events),
                    "gates": {
                        name: {"operator": gate.operator, "children": list(gate.children)}
                        for name, gate in tree.gates.items()
                    },
                }
                for skill, tree in self.fault_trees.items()
            },
            "dtmc": {
                "states": list(self.dtmc.states),
                "absorbing_states": list(self.dtmc.absorbing_states),
                "transitions": self.dtmc.transitions,
                "absorption_probabilities": self.dtmc_solution.absorption_probabilities,
                "failure_probability": self.dtmc_solution.failure_probability,
                "completion_without_modeled_failure_probability": (
                    self.dtmc_solution.completion_without_modeled_failure_probability
                ),
                "expected_steps": self.dtmc_solution.expected_steps,
            },
            "repeated_run_mttf": {
                "method": self.repeated_run_mttf.method,
                "seconds": self.repeated_run_mttf.seconds,
                "hours": self.repeated_run_mttf.hours,
                "state_time_seconds": dict(self.repeated_run_mttf.state_time_seconds),
            },
        }
        destination.write_text(json.dumps(payload, indent=2) + "\n")
        return destination


def _canonical_component(name: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    match = re.fullmatch(r"joint_(\d+)", value)
    return f"j{match.group(1)}" if match else value


def _hazard_rate(probability: float, basis: str) -> float:
    seconds = {"per_second": 1.0, "per_minute": 60.0, "per_hour": 3600.0}
    if basis not in seconds:
        raise ValueError(
            "failure_probability_basis must be per_second, per_minute, or per_hour."
        )
    if probability >= 1.0:
        return math.inf
    return -math.log1p(-probability) / seconds[basis]


def _matching_usage(joint_summary: pd.DataFrame, skill_id: int, sources: tuple[str, ...]) -> pd.DataFrame:
    if joint_summary.empty or not sources:
        return joint_summary.iloc[0:0]
    rows = joint_summary[joint_summary["skill_id"].astype(int) == int(skill_id)].copy()
    canonical_sources = {_canonical_component(source) for source in sources}

    def matches(joint: object) -> bool:
        canonical = _canonical_component(str(joint))
        return canonical in canonical_sources or (
            "gripper" in canonical_sources and "gripper" in canonical
        )

    return rows[rows["joint"].map(matches)]


def _distance_exposure(
    distance: float,
    thresholds: tuple[float, float] | None,
    multipliers: tuple[float, float, float],
) -> tuple[str, float]:
    """Classify mean travel per skill occurrence without dataset normalization."""

    if thresholds is None or not math.isfinite(distance):
        return "not_configured", 1.0
    medium, high = thresholds
    if distance < medium:
        return "low", multipliers[0]
    if distance < high:
        return "medium", multipliers[1]
    return "high", multipliers[2]


def _continuous_exposure_factor(
    value: float,
    thresholds: tuple[float, float] | None,
    multipliers: tuple[float, float, float],
) -> float:
    """Interpolate between three exposure anchors and cap above the last one."""

    if thresholds is None or not math.isfinite(value):
        return 1.0
    medium, high = thresholds
    value = max(0.0, value)
    if value <= medium:
        fraction = value / medium if medium > 0.0 else 1.0
        return multipliers[0] + fraction * (multipliers[1] - multipliers[0])
    if value <= high:
        fraction = (value - medium) / (high - medium)
        return multipliers[1] + fraction * (multipliers[2] - multipliers[1])
    return multipliers[2]


def analyze_reliability(
    behavior: BehavioralResult,
    config: RobotConfig,
    *,
    exposure_model: str = "additive_normalized",
) -> ReliabilityResult:
    """Create and solve one component fault tree for every observed skill."""

    if exposure_model not in {
        "bands", "continuous", "normalized_product", "torque_distance",
        "additive_normalized",
    }:
        raise ValueError(
            "Exposure model must be 'bands', 'continuous', 'normalized_product', "
            "'torque_distance', or 'additive_normalized'."
        )
    assumptions = config.exposure_assumptions
    expected_thresholds = {
        key: value
        for key, value in assumptions.as_dict().items()
        if key in {
            "position_step",
            "velocity_active",
            "effort_active",
            "velocity_bands",
            "effort_bands",
        }
    }
    recorded_thresholds = behavior.metadata.get("behavioral_thresholds")
    thresholds_verified: bool | None = None
    if recorded_thresholds is not None:
        thresholds_verified = recorded_thresholds == expected_thresholds
        if not thresholds_verified:
            raise ValueError(
                "Behavioral results used different exposure thresholds. "
                "Run the behavior command again with the same robot configuration."
            )
    expected_references = {
        name: dict(component.exposure_references)
        for name, component in config.components.items()
        if component.exposure_references
    }
    recorded_references = behavior.metadata.get("component_exposure_references", {})
    if recorded_references != expected_references:
        raise ValueError(
            "Behavioral results used different component exposure references. "
            "Run the behavior command again with the same robot configuration."
        )
    combined_column = f"combined_weighted_time_{exposure_model}"
    if not behavior.joint_summary.empty and combined_column not in behavior.joint_summary.columns:
        raise ValueError(
            "Behavioral results do not contain interval-aligned combined exposure. "
            "Run the behavior command again with the current implementation."
        )
    if exposure_model == "continuous":
        expected_multipliers = {
            "velocity": list(assumptions.velocity_multipliers),
            "effort": list(assumptions.effort_multipliers),
        }
        if behavior.metadata.get("continuous_exposure_multipliers") != expected_multipliers:
            raise ValueError(
                "Behavioral results do not contain continuous exposure values for the "
                "configured multipliers. Run the behavior command again with the same "
                "robot configuration."
            )
        required_continuous = {
            "velocity_weighted_time_continuous",
            "effort_weighted_time_continuous",
        }
        if not required_continuous.issubset(behavior.joint_summary.columns):
            raise ValueError(
                "Behavioral results do not contain continuous weighted-time columns. "
                "Run the behavior command again."
            )
    normalized_metadata = behavior.metadata.get("normalized_product", {})
    if exposure_model == "normalized_product":
        expected_normalized = {
            "reference_fraction": assumptions.normalized_product_reference_fraction,
            "window_seconds": assumptions.normalized_product_window_seconds,
        }
        if not isinstance(normalized_metadata, dict) or any(
            normalized_metadata.get(name) != value
            for name, value in expected_normalized.items()
        ):
            raise ValueError(
                "Behavioral results do not contain normalized-product exposure for "
                "the configured reference fraction and window duration. Run the "
                "behavior command again with the same robot configuration."
            )
    torque_distance_metadata = behavior.metadata.get("torque_distance", {})
    if exposure_model == "torque_distance":
        if (
            not isinstance(torque_distance_metadata, dict)
            or torque_distance_metadata.get("reference_fraction")
            != assumptions.normalized_product_reference_fraction
        ):
            raise ValueError(
                "Behavioral results do not contain torque-distance exposure for "
                "the configured reference fraction. Run the behavior command again "
                "with the same robot configuration."
            )
    additive_metadata = behavior.metadata.get("additive_normalized", {})
    if exposure_model == "additive_normalized":
        if (
            not isinstance(additive_metadata, dict)
            or additive_metadata.get("reference_fraction")
            != assumptions.normalized_product_reference_fraction
            or additive_metadata.get("centering") != "none"
        ):
            raise ValueError(
                "Behavioral results do not contain uncentered additive-normalized "
                "exposure for the configured reference fraction. Run the behavior "
                "command again with the same robot configuration."
            )
    fatigue_parameters = config.gear_fatigue_parameters
    if fatigue_parameters:
        recorded_fatigue = behavior.metadata.get("gear_fatigue", {})
        recorded_parameters = (
            recorded_fatigue.get("parameters") if isinstance(recorded_fatigue, dict) else None
        )
        if recorded_parameters != fatigue_parameters or (
            "gear_fatigue_exposure" not in behavior.joint_summary.columns
        ):
            raise ValueError(
                "Behavioral results do not contain gear-fatigue exposure for the configured "
                "rated torque, rated speed, and exponent. Run the behavior command again "
                "with the same robot configuration."
            )
    mechanism_rows: list[dict[str, object]] = []
    required_skill_columns = {"skill_id", "skill", "n_segments", "total_duration"}
    if not required_skill_columns.issubset(behavior.skill_summary.columns):
        missing = sorted(required_skill_columns - set(behavior.skill_summary.columns))
        raise ValueError(f"Behavior skill summary is missing columns: {missing}")

    component_rows: list[dict[str, object]] = []
    fault_trees: dict[str, FaultTreeModel] = {}
    skill_rows: list[dict[str, object]] = []
    for skill_row in behavior.skill_summary.itertuples(index=False):
        skill_id = int(skill_row.skill_id)
        skill = str(skill_row.skill)
        occurrences = max(1, int(skill_row.n_segments))
        average_duration = float(skill_row.total_duration) / occurrences
        probabilities: dict[str, float] = {}

        for name, component in config.components.items():
            usage = _matching_usage(behavior.joint_summary, skill_id, component.behavior_sources)
            velocity_times = tuple(
                float(usage.get(column, pd.Series(dtype=float)).sum()) / occurrences
                for column in ("velocity_time_low", "velocity_time_medium", "velocity_time_high")
            )
            effort_times = tuple(
                float(usage.get(column, pd.Series(dtype=float)).sum()) / occurrences
                for column in ("effort_time_low", "effort_time_medium", "effort_time_high")
            )
            average_active = (
                float(usage.get("total_active_time", pd.Series(dtype=float)).sum()) / occurrences
                if not usage.empty
                else 0.0
            )
            average_distance = (
                float(usage.get("total_traveled_distance", pd.Series(dtype=float)).sum())
                / occurrences
                if not usage.empty
                else 0.0
            )
            average_distance_utilization = (
                float(
                    usage.get(
                        "total_traveled_distance_utilization", pd.Series(dtype=float)
                    ).sum()
                )
                / occurrences
                if not usage.empty and "distance" in component.exposure_references
                else float("nan")
            )

            normalized_dimensions = (
                normalized_metadata.get("available_dimensions", {}).get(name, [])
                if isinstance(normalized_metadata, dict)
                else []
            )
            torque_distance_components = (
                torque_distance_metadata.get("available_components", [])
                if isinstance(torque_distance_metadata, dict)
                else []
            )
            additive_dimensions = (
                additive_metadata.get("available_dimensions", {}).get(name, [])
                if isinstance(additive_metadata, dict)
                and isinstance(additive_metadata.get("available_dimensions"), dict)
                else []
            )
            # Accept behavioral files produced by the first additive-model
            # implementation, where availability was recorded only as a list.
            if (
                not additive_dimensions
                and isinstance(additive_metadata, dict)
                and name in additive_metadata.get("available_components", [])
            ):
                additive_dimensions = ["effort", "motion"]
            if component.exposure == "skill_time":
                base_exposure = average_duration
                weighted_velocity_exposure = average_duration
                effort_factor = 1.0
                combined_weighted_exposure = average_duration
            elif exposure_model == "normalized_product" and normalized_dimensions:
                base_exposure = average_duration
                weighted_velocity_exposure = (
                    float(usage["normalized_velocity_weighted_time"].sum())
                    / occurrences
                    if not usage.empty
                    else 0.0
                )
                weighted_effort_exposure = (
                    float(usage["normalized_effort_weighted_time"].sum())
                    / occurrences
                    if not usage.empty
                    else 0.0
                )
                combined_weighted_exposure = (
                    float(usage[combined_column].sum()) / occurrences
                    if not usage.empty
                    else 0.0
                )
                effort_factor = (
                    weighted_effort_exposure / base_exposure
                    if base_exposure > 0.0
                    else 1.0
                )
            elif exposure_model == "normalized_product":
                # Components without the references needed by the normalized
                # product retain their measured active-time exposure.
                base_exposure = average_active
                weighted_velocity_exposure = average_active
                effort_factor = 1.0
                combined_weighted_exposure = average_active
            elif exposure_model == "torque_distance" and name in torque_distance_components:
                base_exposure = average_duration
                combined_weighted_exposure = (
                    float(usage[combined_column].sum()) / occurrences
                    if not usage.empty
                    else 0.0
                )
                weighted_velocity_exposure = combined_weighted_exposure
                effort_factor = 1.0
            elif exposure_model == "torque_distance":
                base_exposure = average_active
                weighted_velocity_exposure = average_active
                effort_factor = 1.0
                combined_weighted_exposure = average_active
            elif exposure_model == "additive_normalized" and additive_dimensions:
                base_exposure = average_active
                torque_exposure = (
                    float(usage["additive_normalized_torque_exposure"].sum())
                    / occurrences
                    if not usage.empty
                    else 0.0
                )
                motion_exposure = (
                    float(usage["additive_normalized_motion_exposure"].sum())
                    / occurrences
                    if not usage.empty
                    else 0.0
                )
                weighted_velocity_exposure = base_exposure + motion_exposure
                effort_factor = (
                    (base_exposure + torque_exposure) / base_exposure
                    if base_exposure > 0.0
                    else 1.0
                )
                combined_weighted_exposure = (
                    float(usage[combined_column].sum()) / occurrences
                    if not usage.empty
                    else 0.0
                )
            elif exposure_model == "additive_normalized":
                base_exposure = average_active
                weighted_velocity_exposure = average_active
                effort_factor = 1.0
                combined_weighted_exposure = average_active
            else:
                base_exposure = average_active
                velocity_total = sum(velocity_times)
                if exposure_model == "bands":
                    weighted_velocity_exposure = average_active + sum(
                        duration * (multiplier - 1.0)
                        for duration, multiplier in zip(
                            velocity_times, assumptions.velocity_multipliers
                        )
                    )
                else:
                    signal_weighted_velocity = (
                        float(usage["velocity_weighted_time_continuous"].sum())
                        / occurrences
                        if not usage.empty
                        else 0.0
                    )
                    weighted_velocity_exposure = (
                        average_active + signal_weighted_velocity - velocity_total
                    )

                effort_total = sum(effort_times)
                if exposure_model == "bands":
                    effort_weighted_exposure = average_active + sum(
                        duration * (multiplier - 1.0)
                        for duration, multiplier in zip(
                            effort_times, assumptions.effort_multipliers
                        )
                    )
                else:
                    signal_weighted_effort = (
                        float(usage["effort_weighted_time_continuous"].sum())
                        / occurrences
                        if not usage.empty
                        else 0.0
                    )
                    effort_weighted_exposure = (
                        average_active + signal_weighted_effort - effort_total
                    )
                effort_factor = (
                    effort_weighted_exposure / base_exposure
                    if base_exposure > 0.0
                    else 1.0
                )
                combined_weighted_exposure = (
                    float(usage[combined_column].sum()) / occurrences
                    if not usage.empty
                    else 0.0
                )
            velocity_factor = (
                weighted_velocity_exposure / base_exposure
                if base_exposure > 0.0
                else 1.0
            )
            if exposure_model == "torque_distance" and name in torque_distance_components:
                distance_band = "torque_distance"
                distance_factor = (
                    combined_weighted_exposure / base_exposure
                    if base_exposure > 0.0
                    else 1.0
                )
                effective_exposure = combined_weighted_exposure
            elif exposure_model == "additive_normalized":
                distance_band = (
                    "additive_normalized"
                    if additive_dimensions
                    else "active_time_fallback"
                )
                distance_factor = (
                    combined_weighted_exposure / base_exposure
                    if base_exposure > 0.0
                    else 1.0
                )
                effective_exposure = combined_weighted_exposure
            elif exposure_model == "normalized_product" and normalized_dimensions:
                normalized_distance_exposure = (
                    float(usage["normalized_distance_weighted_time"].sum())
                    / occurrences
                    if not usage.empty
                    else 0.0
                )
                distance_band = "normalized_product"
                distance_factor = (
                    normalized_distance_exposure / base_exposure
                    if base_exposure > 0.0
                    else 1.0
                )
                effective_exposure = combined_weighted_exposure
            else:
                distance_band, distance_factor = _distance_exposure(
                    (
                        average_distance_utilization
                        if "distance" in component.exposure_references
                        else average_distance
                    ),
                    component.distance_thresholds,
                    assumptions.distance_multipliers,
                )
                effective_exposure = combined_weighted_exposure * distance_factor
            if exposure_model == "continuous":
                distance_factor = _continuous_exposure_factor(
                    (
                        average_distance_utilization
                        if "distance" in component.exposure_references
                        else average_distance
                    ),
                    component.distance_thresholds,
                    assumptions.distance_multipliers,
                )
                effective_exposure = combined_weighted_exposure * distance_factor
            rate = _hazard_rate(component.failure_probability, config.probability_basis)
            hazard = rate * effective_exposure
            probability = 1.0 if math.isinf(hazard) else -math.expm1(-hazard)
            probabilities[name] = probability
            fatigue = component.gear_fatigue
            if fatigue is not None and fatigue.share > 0.0:
                # Split the nominal rate between operating time and gear fatigue.
                fatigue_exposure = (
                    float(usage["gear_fatigue_exposure"].sum(min_count=1)) / occurrences
                    if not usage.empty
                    else 0.0
                )
                if not math.isfinite(fatigue_exposure):
                    fatigue_exposure = 0.0
                time_hazard = (1.0 - fatigue.share) * rate * effective_exposure
                fatigue_hazard = (
                    fatigue.share * rate * fatigue_exposure / fatigue.reference_rate
                )
                time_probability = (
                    1.0 if math.isinf(time_hazard) else -math.expm1(-time_hazard)
                )
                fatigue_probability = (
                    1.0 if math.isinf(fatigue_hazard) else -math.expm1(-fatigue_hazard)
                )
                probabilities[name] = {
                    "operating_time": time_probability,
                    "gear_fatigue": fatigue_probability,
                }
                hazard = time_hazard + fatigue_hazard
                probability = 1.0 - (1.0 - time_probability) * (1.0 - fatigue_probability)
                mechanism_rows.append({
                    "skill_id": skill_id,
                    "skill": skill,
                    "component": name,
                    "share_gear_fatigue": fatigue.share,
                    "rated_torque": fatigue.rated_torque,
                    "rated_speed": fatigue.rated_speed,
                    "exponent": fatigue.exponent,
                    "reference_rate": fatigue.reference_rate,
                    "operating_time_exposure": effective_exposure,
                    "gear_fatigue_exposure": fatigue_exposure,
                    "operating_time_hazard": time_hazard,
                    "gear_fatigue_hazard": fatigue_hazard,
                    "operating_time_probability": time_probability,
                    "gear_fatigue_probability": fatigue_probability,
                    "gear_fatigue_hazard_fraction": (
                        fatigue_hazard / hazard if hazard > 0.0 else 0.0
                    ),
                })
            component_rows.append({
                "skill_id": skill_id,
                "skill": skill,
                "component": name,
                "exposure_mode": component.exposure,
                "exposure_model": exposure_model,
                "average_skill_duration": average_duration,
                "average_active_time": average_active,
                "average_traveled_distance": average_distance,
                "average_traveled_distance_utilization": average_distance_utilization,
                "distance_unit": component.distance_unit,
                "distance_medium_threshold": (
                    component.distance_thresholds[0]
                    if component.distance_thresholds is not None
                    else None
                ),
                "distance_high_threshold": (
                    component.distance_thresholds[1]
                    if component.distance_thresholds is not None
                    else None
                ),
                "distance_band": distance_band,
                "distance_factor": distance_factor,
                "normalized_product_dimensions": "/".join(normalized_dimensions),
                "normalized_product_reference_fraction": (
                    assumptions.normalized_product_reference_fraction
                ),
                "normalized_product_window_seconds": (
                    assumptions.normalized_product_window_seconds
                ),
                "velocity_multipliers": "/".join(map(str, assumptions.velocity_multipliers)),
                "effort_multipliers": "/".join(map(str, assumptions.effort_multipliers)),
                "distance_multipliers": "/".join(map(str, assumptions.distance_multipliers)),
                "assumption_source": assumptions.source,
                "velocity_time_low": velocity_times[0],
                "velocity_time_medium": velocity_times[1],
                "velocity_time_high": velocity_times[2],
                "base_exposure": base_exposure,
                "weighted_velocity_exposure": weighted_velocity_exposure,
                "velocity_factor": velocity_factor,
                "effort_factor": effort_factor,
                "combined_weighted_exposure": combined_weighted_exposure,
                "effective_exposure": effective_exposure,
                "base_failure_probability": component.failure_probability,
                "failure_probability_source": config.probability_source,
                "probability_basis": config.probability_basis,
                "hazard_rate_per_second": rate,
                "hazard": hazard,
                "failure_probability": probability,
            })

        top_event = f"skill_{skill_id}_failure"
        tree = config.build_fault_tree(
            component_probabilities=probabilities,
            top_event=top_event,
        )
        fault_trees[skill] = tree
        bottom_up = bottom_up_probability(tree)
        bdd = bdd_probability(tree)
        skill_rows.append({
            "skill_id": skill_id,
            "skill": skill,
            "bottom_up_probability": bottom_up,
            "bdd_probability": bdd.probability,
            "bdd_nodes": bdd.node_count,
            "solver_difference": bottom_up - bdd.probability,
        })

    skill_probabilities = pd.DataFrame(skill_rows)
    dtmc = _build_dtmc(behavior.segments, skill_probabilities)
    dtmc_solution = solve_dtmc(dtmc)
    state_time_seconds = {
        f"skill_{int(row.skill_id)}": float(row.total_duration) / max(1, int(row.n_segments))
        for row in behavior.skill_summary.itertuples(index=False)
    }
    repeated_run_mttf = solve_repeated_run_mttf(dtmc, state_time_seconds)
    return ReliabilityResult(
        component_failures=pd.DataFrame(component_rows),
        fault_trees=fault_trees,
        skill_probabilities=skill_probabilities,
        dtmc=dtmc,
        dtmc_solution=dtmc_solution,
        repeated_run_mttf=repeated_run_mttf,
        exposure_assumptions=assumptions.as_dict(),
        failure_probability_source=config.probability_source,
        behavior_thresholds_verified=thresholds_verified,
        exposure_model=exposure_model,
        mechanism_failures=pd.DataFrame(mechanism_rows),
    )


def analyze_component_sensitivity(
    behavior: BehavioralResult,
    config: RobotConfig,
    *,
    factor: float = 10.0,
    baseline: ReliabilityResult | None = None,
    exposure_model: str | None = None,
) -> pd.DataFrame:
    """Rank one-at-a-time component perturbations by system-level influence."""

    if not math.isfinite(factor) or factor <= 0.0 or factor == 1.0:
        raise ValueError("Sensitivity factor must be positive and different from one.")
    selected_exposure_model = exposure_model or (
        baseline.exposure_model if baseline is not None else "additive_normalized"
    )
    baseline_result = baseline or analyze_reliability(
        behavior,
        config,
        exposure_model=selected_exposure_model,
    )
    if baseline_result.exposure_model != selected_exposure_model:
        raise ValueError("Sensitivity exposure model does not match the baseline result.")
    baseline_probability = baseline_result.dtmc_solution.failure_probability
    rows: list[dict[str, object]] = []

    for name, component in config.components.items():
        perturbed_probability = min(1.0, component.failure_probability * factor)
        perturbed_components = dict(config.components)
        perturbed_components[name] = replace(
            component,
            failure_probability=perturbed_probability,
        )
        perturbed_config = replace(config, components=perturbed_components)
        result = analyze_reliability(
            behavior,
            perturbed_config,
            exposure_model=selected_exposure_model,
        )
        system_probability = result.dtmc_solution.failure_probability
        absolute_change = system_probability - baseline_probability
        relative_change = (
            system_probability / baseline_probability
            if baseline_probability > 0.0
            else math.inf
        )
        rows.append({
            "component": name,
            "requested_factor": factor,
            "applied_factor": (
                perturbed_probability / component.failure_probability
                if component.failure_probability > 0.0
                else 1.0
            ),
            "base_component_failure_probability": component.failure_probability,
            "perturbed_component_failure_probability": perturbed_probability,
            "baseline_system_failure_probability": baseline_probability,
            "perturbed_system_failure_probability": system_probability,
            "absolute_system_probability_change": absolute_change,
            "system_probability_ratio": relative_change,
        })

    sensitivity = pd.DataFrame(rows).sort_values(
        ["absolute_system_probability_change", "component"],
        ascending=[False, True],
        ignore_index=True,
    )
    sensitivity.insert(0, "influence_rank", range(1, len(sensitivity) + 1))
    return sensitivity


def _build_dtmc(segments: pd.DataFrame, skill_probabilities: pd.DataFrame) -> DTMCModel:
    required = {"episode_key", "skill_id", "start_index"}
    if not required.issubset(segments.columns):
        missing = sorted(required - set(segments.columns))
        raise ValueError(f"Behavior segments are missing columns: {missing}")
    ordered_skills = [int(value) for value in skill_probabilities["skill_id"]]
    skill_states = {skill_id: f"skill_{skill_id}" for skill_id in ordered_skills}
    failure_states = {skill_id: f"skill_{skill_id}_failure" for skill_id in ordered_skills}
    start_counts = {skill_id: 0 for skill_id in ordered_skills}
    exits = {skill_id: {} for skill_id in ordered_skills}

    for _, episode in segments.sort_values(["episode_key", "start_index"]).groupby(
        "episode_key", sort=False
    ):
        sequence = [int(value) for value in episode["skill_id"]]
        if not sequence:
            continue
        start_counts[sequence[0]] += 1
        for index, skill_id in enumerate(sequence):
            destination = skill_states[sequence[index + 1]] if index + 1 < len(sequence) else "done"
            exits[skill_id][destination] = exits[skill_id].get(destination, 0) + 1

    episode_count = sum(start_counts.values())
    if episode_count == 0:
        raise ValueError("Behavior segments contain no episodes.")
    transitions: dict[str, dict[str, float]] = {
        "start": {
            skill_states[skill_id]: count / episode_count
            for skill_id, count in start_counts.items()
            if count
        }
    }
    probability_by_skill = {
        int(row.skill_id): float(row.bdd_probability)
        for row in skill_probabilities.itertuples(index=False)
    }
    for skill_id in ordered_skills:
        probability = probability_by_skill[skill_id]
        survival = 1.0 - probability
        counts = exits[skill_id] or {"done": 1}
        total = sum(counts.values())
        row = {failure_states[skill_id]: probability}
        for destination, count in counts.items():
            row[destination] = row.get(destination, 0.0) + survival * count / total
        transitions[skill_states[skill_id]] = row

    absorbing = (*failure_states.values(), "done")
    transitions.update({state: {state: 1.0} for state in absorbing})
    return DTMCModel(
        states=("start", *skill_states.values()),
        absorbing_states=absorbing,
        transitions=transitions,
    )
