"""Command-line interface for RelAIBotiX."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from typing import Sequence

from .behavioral import BehavioralAnalyzer
from .behavioral.results import BehavioralResult
from .data import convert_h5, inspect_h5, select_h5_episodes, validate_h5


def _print_summary(path: str | Path) -> None:
    summary = inspect_h5(path)
    print(f"File: {summary.path}")
    print(f"Layout: {summary.layout}")
    print(f"Schema version: {summary.schema_version or 'legacy'}")
    print(f"Episodes: {summary.episodes}")
    print(f"Samples: {summary.samples}")
    print(f"Features: {summary.features}")
    print(f"Skill labels: {summary.skill_labels or 'not available'}")
    print("Feature names:")
    for name in summary.feature_names:
        print(f"  - {name}")


def _print_validation(path: str | Path, config_path: str | Path | None = None) -> bool:
    config = None
    if config_path is not None:
        from .reliability import load_robot_config

        config = load_robot_config(config_path)
    report = validate_h5(path, config=config)
    state = "VALID" if report.valid else "INVALID"
    print(f"{state}: {report.path}")
    if report.summary is not None:
        print(
            f"  {report.summary.layout}, {report.summary.episodes} episodes, "
            f"{report.summary.samples} samples, {report.summary.features} features"
        )
    for issue in report.issues:
        print(f"  {issue.level.upper()} [{issue.code}] {issue.location}: {issue.message}")
    return report.valid


def _h5_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="relaibotix h5", description="Inspect, validate, or convert HDF5 input.")
    commands = parser.add_subparsers(dest="h5_command", required=True)

    inspect_parser = commands.add_parser("inspect", help="Show the structure of an HDF5 input.")
    inspect_parser.add_argument("input", type=Path)

    validate_parser = commands.add_parser("validate", help="Validate an HDF5 input without changing it.")
    validate_parser.add_argument("input", type=Path)
    validate_parser.add_argument(
        "--config",
        type=Path,
        help="Also verify that the HDF5 features satisfy a robot configuration.",
    )

    convert_parser = commands.add_parser("convert", help="Write a canonical RelAIBotiX HDF5 copy.")
    convert_parser.add_argument("input", type=Path)
    convert_parser.add_argument("output", type=Path)
    convert_parser.add_argument("--overwrite", action="store_true")

    select_parser = commands.add_parser(
        "select",
        help="Write a canonical copy with explicitly excluded episodes removed.",
    )
    select_parser.add_argument("input", type=Path)
    select_parser.add_argument("output", type=Path)
    select_parser.add_argument(
        "--exclude-episode",
        action="append",
        default=[],
        metavar="KEY",
        help="Episode group key to exclude; repeat for multiple episodes.",
    )
    select_parser.add_argument(
        "--drop-feature",
        action="append",
        default=[],
        metavar="NAME",
        help="Unavailable or unused feature column to remove; repeat as needed.",
    )
    select_parser.add_argument("--overwrite", action="store_true")

    rosbag_parser = commands.add_parser(
        "from-rosbag",
        help="Convert ROS 1 or ROS 2 bags into a RelAIBotiX HDF5 input (needs the 'ros' extra).",
    )
    rosbag_parser.add_argument("mapping", type=Path, help="JSON mapping of topics and controller phases.")
    rosbag_parser.add_argument("output", type=Path)
    rosbag_parser.add_argument("bags", type=Path, nargs="+")
    rosbag_parser.add_argument("--rate", type=float, default=None, help="Resample to this rate in Hz.")
    rosbag_parser.add_argument("--overwrite", action="store_true")
    return parser


def _run_h5(arguments: Sequence[str]) -> int:
    args = _h5_parser().parse_args(arguments)
    if args.h5_command == "inspect":
        _print_summary(args.input)
        return 0
    if args.h5_command == "validate":
        return 0 if _print_validation(args.input, args.config) else 1

    if args.h5_command == "from-rosbag":
        from .data.rosbag import convert_rosbags

        output = convert_rosbags(args.mapping, args.bags, args.output, rate_hz=args.rate, overwrite=args.overwrite)
        print(f"Converted {len(args.bags)} bag(s) -> {output}")
        return 0 if _print_validation(output) else 1

    if args.h5_command == "select":
        output = select_h5_episodes(
            args.input,
            args.output,
            exclude_episode_keys=args.exclude_episode,
            drop_feature_names=args.drop_feature,
            overwrite=args.overwrite,
        )
        print(
            f"Selected: {args.input} -> {output} "
            f"({len(args.exclude_episode)} episodes excluded)"
        )
        return 0 if _print_validation(output) else 1

    output = convert_h5(args.input, args.output, overwrite=args.overwrite)
    print(f"Converted: {args.input} -> {output}")
    return 0 if _print_validation(output) else 1


def _config_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relaibotix config",
        description="Validate a RelAIBotiX robot configuration.",
    )
    commands = parser.add_subparsers(dest="config_command", required=True)
    validate_parser = commands.add_parser("validate", help="Validate a robot JSON file.")
    validate_parser.add_argument("input", type=Path)
    return parser


def _run_config(arguments: Sequence[str]) -> int:
    from .reliability import load_robot_config

    args = _config_parser().parse_args(arguments)
    config = load_robot_config(args.input)
    print(f"VALID: {args.input}")
    print(f"  Robot: {config.name} ({config.robot_id})")
    print(f"  Components: {len(config.components)}")
    print(f"  Measured components: {config.measured_component_count}")
    print(f"  Failure probability source: {config.probability_source}")
    print(f"  Exposure assumption source: {config.exposure_assumptions.source}")
    return 0


def _behavior_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relaibotix behavior",
        description="Calculate behavioral metrics from a labeled canonical HDF5 file.",
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        help="Robot configuration containing expert-provided exposure assumptions.",
    )
    parser.add_argument(
        "--skill-labels",
        default=None,
        help=(
            "Override the skill-label dataset. By default, filtered predictions, "
            "raw predictions, then ground truth are tried in that order."
        ),
    )
    parser.add_argument(
        "--successful-only",
        action="store_true",
        help=(
            "Analyze only canonical episodes whose task_success attribute is true. "
            "Fails if the attribute is missing."
        ),
    )
    parser.add_argument(
        "--end-after-skill",
        help="End each mission after the final occurrence of this skill name or ID.",
    )
    parser.add_argument(
        "--exclude-missing-end-skill",
        action="store_true",
        help=(
            "Explicitly exclude episodes missing --end-after-skill. By default, "
            "a missing terminal skill is an error."
        ),
    )
    parser.add_argument(
        "--keep-missing-end-skill",
        action="store_true",
        help=(
            "Keep the complete episode when --end-after-skill is absent, while "
            "still trimming episodes where the terminal skill is detected."
        ),
    )
    return parser


def _run_behavior(arguments: Sequence[str]) -> int:
    args = _behavior_parser().parse_args(arguments)
    analyzer = BehavioralAnalyzer()
    if args.config is not None:
        from .experiments import configured_analyzer
        from .reliability import load_robot_config

        # Same construction as the experiment runner, so multipliers and
        # reference fractions from the configuration are never ignored.
        analyzer = configured_analyzer(load_robot_config(args.config))
    result = analyzer.analyze_h5(
        args.input,
        skill_labels_dataset=args.skill_labels,
        successful_only=args.successful_only,
        end_after_skill=args.end_after_skill,
        exclude_missing_end_skill=args.exclude_missing_end_skill,
        keep_missing_end_skill=args.keep_missing_end_skill,
    )
    result.write_csv(args.output)
    result.write_json(args.output / "behavior.json")
    print(f"Behavioral analysis: {len(result.segments)} segments")
    print(f"Results: {args.output}")
    return 0


def _skills_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relaibotix skills infer",
        description="Run a pretrained skill detector on a canonical HDF5 file.",
    )
    parser.add_argument("input", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--checkpoint", type=Path, help="Use an explicit checkpoint path.")
    selection.add_argument("--detector", help="Use a detector ID from the checkpoint registry.")
    parser.add_argument("--case-study", help="Limit automatic selection to one case study.")
    parser.add_argument("--task", help="Limit automatic selection to one task-specific detector.")
    parser.add_argument("--registry", type=Path, help="Use a custom checkpoint registry JSON.")
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        help="Directory containing the registered checkpoint subdirectories.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--modality",
        choices=("auto", "timeseries", "camera", "hybrid"),
        default="auto",
    )
    parser.add_argument("--lerobot-root", type=Path)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument(
        "--minimum-skill-frames",
        type=int,
        help="Override the detector's calibrated minimum segment length.",
    )
    parser.add_argument(
        "--input-profile",
        choices=("auto", "none", "real-franka"),
        help=(
            "Input adaptation for time-series inference. Registry selections use "
            "their calibrated value; custom checkpoints default to auto."
        ),
    )
    parser.add_argument("--target-stride", type=int, default=1)
    return parser


def _skills_list_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relaibotix skills list",
        description="List registered pretrained skill detectors.",
    )
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--checkpoint-root", type=Path)
    return parser


def _run_skills(arguments: Sequence[str]) -> int:
    from .skilldetector import load_registry, resolve_checkpoint, select_detector

    if arguments and arguments[0] == "list":
        args = _skills_list_parser().parse_args(arguments[1:])
        registry = load_registry(args.registry)
        for detector in registry.detectors.values():
            try:
                checkpoint = resolve_checkpoint(detector, args.checkpoint_root)
                availability = str(checkpoint)
            except FileNotFoundError:
                availability = "checkpoint not installed"
            default = " [recommended]" if detector.recommended else ""
            task = f", task={detector.task}" if detector.task else ""
            input_profile = (
                f", input_profile={detector.input_profile}"
                if detector.input_profile != "none"
                else ""
            )
            print(
                f"{detector.detector_id}: {detector.case_study}, "
                f"{detector.modality}{default}{task}, "
                f"min_frames={detector.minimum_skill_frames}{input_profile} - {availability}"
            )
        return 0
    if not arguments or arguments[0] != "infer":
        raise SystemExit("Usage: relaibotix skills {list,infer} ...")
    args = _skills_parser().parse_args(arguments[1:])
    from .skilldetector import run_inference

    detector = None
    if args.checkpoint is not None:
        checkpoint = args.checkpoint
        modality = "timeseries" if args.modality == "auto" else args.modality
    else:
        registry = load_registry(args.registry)
        detector = select_detector(
            registry,
            args.input,
            detector_id=args.detector,
            case_study=args.case_study,
            task=args.task,
            modality=None if args.modality == "auto" else args.modality,
        )
        checkpoint = resolve_checkpoint(detector, args.checkpoint_root)
        modality = detector.modality
        print(f"Selected detector: {detector.detector_id}")

    minimum_skill_frames = (
        args.minimum_skill_frames
        if args.minimum_skill_frames is not None
        else detector.minimum_skill_frames if detector is not None else 5
    )
    input_profile = (
        args.input_profile
        if args.input_profile is not None
        else detector.input_profile if detector is not None else "auto"
    )

    result = run_inference(
        h5_path=args.input,
        checkpoint_path=checkpoint,
        output_h5=args.output,
        modality=modality,
        lerobot_root=args.lerobot_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        minimum_skill_frames=minimum_skill_frames,
        transition_profile=detector.transition_profile if detector is not None else "none",
        input_profile=input_profile,
        target_stride=args.target_stride,
    )
    print(
        f"Skill inference: {result.samples} samples across {result.episodes} episodes "
        f"-> {result.output_h5}"
    )
    return 0


def _reliability_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relaibotix reliability",
        description="Build per-skill fault trees from behavioral exposure.",
    )
    parser.add_argument("behavior", type=Path, help="behavior.json produced by the behavior command")
    parser.add_argument("--config", type=Path, required=True, help="Robot reliability JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exposure-model",
        choices=("bands", "continuous", "normalized_product", "torque_distance", "additive_normalized"),
        default="additive_normalized",
        help=(
            "Map observed motion with discrete bands, continuous interpolation, or "
            "a normalized product, torque-distance wear, or additive normalized exposure."
        ),
    )
    parser.add_argument("--prism", action="store_true", help="Verify models with PRISM")
    parser.add_argument("--prism-executable", default="prism")
    parser.add_argument("--storm", action="store_true", help="Verify the PRISM model with STORM")
    parser.add_argument("--storm-executable", default="storm")
    parser.add_argument(
        "--approximate-solvers",
        action="store_true",
        help="Use approximate external model checking instead of publication-grade exact mode.",
    )
    parser.add_argument(
        "--sensitivity",
        nargs="?",
        type=float,
        const=10.0,
        metavar="FACTOR",
        help="Perturb each component probability one at a time (default factor: 10).",
    )
    return parser


def _run_reliability(arguments: Sequence[str]) -> int:
    from .reliability import analyze_reliability, load_robot_config
    from .reliability.prism import write_prism_and_props, write_prism_no_done_and_props

    args = _reliability_parser().parse_args(arguments)
    behavior = BehavioralResult.read_json(args.behavior)
    config = load_robot_config(args.config)
    result = analyze_reliability(behavior, config, exposure_model=args.exposure_model)
    args.output.mkdir(parents=True, exist_ok=True)
    result.component_failures.to_csv(args.output / "component_failures.csv", index=False)
    result.skill_probabilities.to_csv(args.output / "skill_probabilities.csv", index=False)
    result.write_json(args.output / "reliability.json")
    if args.sensitivity is not None:
        from .reliability import analyze_component_sensitivity, write_sensitivity_spider_svg

        sensitivity = analyze_component_sensitivity(
            behavior,
            config,
            factor=args.sensitivity,
            baseline=result,
            exposure_model=args.exposure_model,
        )
        sensitivity.to_csv(args.output / "sensitivity.csv", index=False)
        (args.output / "sensitivity.json").write_text(
            sensitivity.to_json(orient="records", indent=2) + "\n"
        )
        if not sensitivity.empty:
            write_sensitivity_spider_svg(
                sensitivity,
                args.output / "sensitivity_spider.svg",
            )
            print(f"Most influential component: {sensitivity.iloc[0]['component']}")
    prism_path, properties_path = write_prism_and_props(result.dtmc, args.output / "model")
    repeated_path, repeated_properties = write_prism_no_done_and_props(
        result.dtmc,
        args.output / "model_repeated_runs",
        state_time_seconds=dict(result.repeated_run_mttf.state_time_seconds),
        start_state="start",
        precision=20,
    )
    exact = not args.approximate_solvers

    def verify(values, expected, solver_name):
        # Long-horizon rewards make the double-precision internal linear solve
        # mildly ill-conditioned. Exact external results still agree to at least
        # eight significant digits for the publication models.
        if len(values) < len(expected) or any(
            not math.isclose(actual, reference, rel_tol=2e-8, abs_tol=1e-12)
            for actual, reference in zip(values, expected)
        ):
            raise RuntimeError(f"{solver_name} and the internal solver disagree.")

    expected = (
        result.dtmc_solution.failure_probability,
        result.dtmc_solution.completion_without_modeled_failure_probability,
    )
    repeated_expected = (1.0, result.repeated_run_mttf.seconds)
    if args.prism:
        from .reliability import run_prism

        prism_result = run_prism(
            prism_path,
            properties_path,
            executable=args.prism_executable,
            exact=exact,
        )
        verify(prism_result.values[:2], expected, "PRISM")
        prism_result.write_json(args.output / "prism.json")
        prism_mttf = run_prism(
            repeated_path,
            repeated_properties,
            executable=args.prism_executable,
            exact=exact,
        )
        verify(prism_mttf.values, repeated_expected, "PRISM repeated-run MTTF")
        prism_mttf.write_json(args.output / "prism_mttf.json")
        print(f"PRISM verified {len(prism_result.values) + len(prism_mttf.values)} properties")
    if args.storm:
        from .reliability import run_storm

        storm_result = run_storm(
            prism_path,
            properties_path,
            executable=args.storm_executable,
            exact=exact,
        )
        verify(storm_result.values[:2], expected, "STORM")
        storm_result.write_json(args.output / "storm.json")
        storm_mttf = run_storm(
            repeated_path,
            repeated_properties,
            executable=args.storm_executable,
            exact=exact,
        )
        verify(storm_mttf.values, repeated_expected, "STORM repeated-run MTTF")
        storm_mttf.write_json(args.output / "storm_mttf.json")
        print(f"STORM verified {len(storm_result.values) + len(storm_mttf.values)} properties")
    print(f"Reliability analysis: {len(result.skill_probabilities)} skills")
    print(f"Exposure model: {result.exposure_model}")
    print(f"System failure probability: {result.dtmc_solution.failure_probability:.12g}")
    print(
        "Completion without modeled failure: "
        f"{result.dtmc_solution.completion_without_modeled_failure_probability:.12g}"
    )
    print(f"Repeated-run MTTF: {result.repeated_run_mttf.hours:.12g} h")
    print(f"Results: {args.output}")
    return 0


def _experiments_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relaibotix experiments",
        description="Reproduce a declared set of publication experiments.",
    )
    commands = parser.add_subparsers(dest="experiments_command", required=True)
    run_parser = commands.add_parser("run", help="Run every experiment in a manifest.")
    run_parser.add_argument("manifest", type=Path)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument(
        "--data-root",
        type=Path,
        help=(
            "Override the manifest data root. The RELAIBOTIX_DATA_ROOT environment "
            "variable provides the same portable override."
        ),
    )
    run_parser.add_argument("--prism", action="store_true")
    run_parser.add_argument("--prism-executable", default="prism")
    run_parser.add_argument("--storm", action="store_true")
    run_parser.add_argument("--storm-executable", default="storm")
    run_parser.add_argument("--approximate-solvers", action="store_true")
    run_parser.add_argument(
        "--exposure-model",
        choices=("bands", "continuous", "normalized_product", "torque_distance", "additive_normalized"),
        help="Override the exposure model declared by every manifest experiment.",
    )
    run_parser.add_argument(
        "--exclude-optional",
        action="store_true",
        help="Skip experiments whose manifest scope is 'optional'.",
    )
    return parser


def _run_experiments(arguments: Sequence[str]) -> int:
    from .experiments import (
        configured_analyzer,
        load_experiment_manifest,
        sha256_file,
        write_experiment_summary,
    )
    from .reliability import load_robot_config

    args = _experiments_parser().parse_args(arguments)
    manifest = load_experiment_manifest(args.manifest, data_root=args.data_root)
    if args.exposure_model is not None:
        manifest = replace(
            manifest,
            experiments=tuple(
                replace(experiment, exposure_model=args.exposure_model)
                for experiment in manifest.experiments
            ),
        )
    if args.exclude_optional:
        manifest = replace(
            manifest,
            experiments=tuple(
                experiment
                for experiment in manifest.experiments
                if experiment.scope != "optional"
            ),
        )
        if not manifest.experiments:
            raise ValueError("The manifest contains no non-optional experiments.")
    args.output.mkdir(parents=True, exist_ok=True)
    print(
        "Publication regression: using detector predictions already stored in the "
        "declared legacy HDF5 files."
    )
    for index, experiment in enumerate(manifest.experiments, start=1):
        print(
            f"[{index}/{len(manifest.experiments)}] "
            f"{experiment.setting} / {experiment.task} / {experiment.policy}"
        )
        if experiment.expected_input_sha256 is not None:
            actual_hash = sha256_file(experiment.input_h5)
            if actual_hash != experiment.expected_input_sha256:
                raise ValueError(
                    f"Input checksum mismatch for {experiment.experiment_id}: "
                    f"expected {experiment.expected_input_sha256}, got {actual_hash}."
                )
        if not _print_validation(experiment.input_h5, experiment.robot_config):
            raise ValueError(f"Invalid experiment input: {experiment.experiment_id}")
        config = load_robot_config(experiment.robot_config)
        result = configured_analyzer(config, experiment.skill_names).analyze_h5(
            experiment.input_h5,
            successful_only=experiment.episode_selection == "successful",
            end_after_skill=experiment.terminal_skill,
            exclude_missing_end_skill=experiment.exclude_missing_terminal,
            keep_missing_end_skill=experiment.keep_missing_terminal,
        )
        behavior_output = args.output / experiment.experiment_id / "behavior"
        result.write_csv(behavior_output)
        result.write_json(behavior_output / "behavior.json")

        reliability_arguments = [
            str(behavior_output / "behavior.json"),
            "--config",
            str(experiment.robot_config),
            "--output",
            str(args.output / experiment.experiment_id / "reliability"),
            "--sensitivity",
            "--exposure-model",
            experiment.exposure_model,
        ]
        if args.prism:
            reliability_arguments.extend(
                ("--prism", "--prism-executable", args.prism_executable)
            )
        if args.storm:
            reliability_arguments.extend(
                ("--storm", "--storm-executable", args.storm_executable)
            )
        if args.approximate_solvers:
            reliability_arguments.append("--approximate-solvers")
        _run_reliability(reliability_arguments)

    solver_metadata: dict[str, object] = {
        "internal": {
            "enabled": True,
            "method": "linear_system_double_precision",
        }
    }
    first_output = args.output / manifest.experiments[0].experiment_id / "reliability"
    for solver, enabled in (("prism", args.prism), ("storm", args.storm)):
        metadata: dict[str, object] = {"enabled": enabled}
        if enabled:
            result = json.loads((first_output / f"{solver}.json").read_text())
            metadata.update({
                "version": result["version"],
                "exact": result["exact"],
                "verified_experiments": len(manifest.experiments),
            })
        solver_metadata[solver] = metadata
    paths = write_experiment_summary(
        manifest,
        args.output,
        solver_metadata=solver_metadata,
    )
    print(f"Experiment set complete: {len(manifest.experiments)} experiments")
    print(f"Publication table: {paths[0]}")
    return 0


def _run_gui(arguments: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="relaibotix gui",
        description="Launch the native RelAIBotiX desktop interface.",
    )
    parser.parse_args(arguments)
    try:
        from .gui import launch_gui

        return launch_gui()
    except ModuleNotFoundError as error:
        if error.name == "PySide6":
            raise RuntimeError(
                "The native GUI requires the optional dependency: "
                "pip install 'relaibotix[gui]'"
            ) from error
        raise


def _pipeline_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relaibotix run",
        description="Run the complete RelAIBotiX analysis pipeline from one HDF5 input.",
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exposure-model",
        choices=("bands", "continuous", "normalized_product", "torque_distance", "additive_normalized"),
        default="additive_normalized",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--checkpoint", type=Path)
    selection.add_argument("--detector")
    parser.add_argument("--case-study")
    parser.add_argument("--task")
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument(
        "--modality",
        choices=("auto", "timeseries", "camera", "hybrid"),
        default="auto",
    )
    parser.add_argument("--lerobot-root", type=Path)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--minimum-skill-frames", type=int)
    parser.add_argument("--target-stride", type=int, default=1)
    parser.add_argument(
        "--labels-from-recording",
        "--legacy-existing-predictions",
        dest="legacy_existing_predictions",
        action="store_true",
        help=(
            "Use the skill labels stored in the HDF5 file instead of running a detector, for "
            "example labels published by a programmed or language-driven controller, or reviewed "
            "detector predictions of earlier experiments."
        ),
    )
    parser.add_argument(
        "--sensitivity",
        nargs="?",
        type=float,
        const=10.0,
        metavar="FACTOR",
    )
    parser.add_argument("--prism", action="store_true")
    parser.add_argument("--prism-executable", default="prism")
    parser.add_argument("--storm", action="store_true")
    parser.add_argument("--storm-executable", default="storm")
    parser.add_argument("--approximate-solvers", action="store_true")
    return parser


def _run_pipeline(arguments: Sequence[str]) -> int:
    args = _pipeline_parser().parse_args(arguments)
    if not _print_validation(args.input, args.config):
        return 1

    args.output.mkdir(parents=True, exist_ok=True)
    source = args.input
    if args.legacy_existing_predictions:
        if not inspect_h5(source).skill_labels:
            raise ValueError(
                "--labels-from-recording requires skill labels stored in the HDF5 file."
            )
        predicted = source
        print("Using the skill labels stored in the HDF5 file; no detector is run.")
    else:
        if inspect_h5(source).layout == "flat":
            source = args.output / "canonical.h5"
            if source.exists():
                raise FileExistsError(f"Pipeline output already exists: {source}")
            convert_h5(args.input, source)
            print(f"Canonical input: {source}")

        predicted = args.output / "predicted.h5"
        if predicted.exists():
            raise FileExistsError(f"Pipeline output already exists: {predicted}")
        skill_arguments = [
            "infer",
            str(source),
            "--output",
            str(predicted),
            "--modality",
            args.modality,
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--device",
            args.device,
            "--target-stride",
            str(args.target_stride),
        ]
        for option, value in (
            ("--checkpoint", args.checkpoint),
            ("--detector", args.detector),
            ("--case-study", args.case_study),
            ("--task", args.task),
            ("--registry", args.registry),
            ("--checkpoint-root", args.checkpoint_root),
            ("--lerobot-root", args.lerobot_root),
            ("--minimum-skill-frames", args.minimum_skill_frames),
        ):
            if value is not None:
                skill_arguments.extend((option, str(value)))
        _run_skills(skill_arguments)

        if not _print_validation(predicted, args.config):
            raise RuntimeError("Detector output failed HDF5 validation.")

    behavior_directory = args.output / "behavior"
    _run_behavior([
        str(predicted),
        "--config",
        str(args.config),
        "--output",
        str(behavior_directory),
    ])

    reliability_arguments = [
        str(behavior_directory / "behavior.json"),
        "--config",
        str(args.config),
        "--output",
        str(args.output / "reliability"),
        "--exposure-model",
        args.exposure_model,
    ]
    if args.sensitivity is not None:
        reliability_arguments.extend(("--sensitivity", str(args.sensitivity)))
    if args.prism:
        reliability_arguments.extend(("--prism", "--prism-executable", args.prism_executable))
    if args.storm:
        reliability_arguments.extend(("--storm", "--storm-executable", args.storm_executable))
    if args.approximate_solvers:
        reliability_arguments.append("--approximate-solvers")
    _run_reliability(reliability_arguments)
    print(f"Pipeline complete: {args.output}")
    return 0


def _uncertainty_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relaibotix uncertainty",
        description="Test the estimates against the number of executions and uncertain inputs.",
    )
    commands = parser.add_subparsers(dest="uncertainty_command", required=True)
    run_parser = commands.add_parser(
        "run", help="Bootstrap, torque reference, and component-data draws for one labeled recording set."
    )
    run_parser.add_argument("input", type=Path, help="Labeled canonical HDF5 file")
    run_parser.add_argument("--config", type=Path, required=True, help="Robot reliability JSON")
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--skill-labels", default=None, help="Skill-label dataset in the HDF5 file.")
    run_parser.add_argument("--successful-only", action="store_true")
    run_parser.add_argument("--end-after-skill")
    run_parser.add_argument("--keep-missing-end-skill", action="store_true")
    run_parser.add_argument("--exclude-missing-end-skill", action="store_true")
    run_parser.add_argument("--resamples", type=int, default=1000, help="Bootstrap resamples (default: 1000).")
    run_parser.add_argument("--draws", type=int, default=400, help="Component-data draws per mode (default: 400).")
    run_parser.add_argument(
        "--error-factor", type=float, default=3.0,
        help="Error factor of the lognormal component data, 95th percentile over median (default: 3).",
    )
    run_parser.add_argument(
        "--torque-fractions", default="0.1,0.2,0.3,0.5,1.0",
        help="Torque references as fractions of the torque limit (default: 0.1,0.2,0.3,0.5,1.0).",
    )
    run_parser.add_argument(
        "--seed", type=int, default=1,
        help="Seed of the component draws; use the same value for runs that will be compared.",
    )
    run_parser.add_argument("--bootstrap-seed", type=int, default=None)
    compare_parser = commands.add_parser("compare", help="Compare two uncertainty runs (ratios A / B).")
    compare_parser.add_argument("a", type=Path, help="Output directory of the first run")
    compare_parser.add_argument("b", type=Path, help="Output directory of the second run")
    compare_parser.add_argument("--output", type=Path, help="Write the comparison as CSV.")
    return parser


def _run_uncertainty(arguments: Sequence[str]) -> int:
    from .experiments import configured_analyzer
    from .reliability import load_robot_config
    from .uncertainty import UncertaintyRun, UncertaintySettings, compare_runs, run_uncertainty

    args = _uncertainty_parser().parse_args(arguments)
    if args.uncertainty_command == "compare":
        table = compare_runs(UncertaintyRun.read(args.a), UncertaintyRun.read(args.b))
        import pandas as pd

        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(table.to_string(index=False, float_format=lambda value: f"{value:.4g}"))
        for row in table.itertuples():
            verdict = "robust" if row.robust else "not robust"
            print(f"{row.metric}: A/B = {row.ratio:.3f} -> {verdict}")
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(args.output, index=False)
            print(f"Comparison: {args.output}")
        return 0

    config = load_robot_config(args.config)
    settings = UncertaintySettings(
        resamples=args.resamples,
        draws=args.draws,
        error_factor=args.error_factor,
        torque_fractions=tuple(float(value) for value in args.torque_fractions.split(",")),
        seed=args.seed,
    )

    def analyze(varied):
        return configured_analyzer(varied).analyze_h5(
            args.input,
            skill_labels_dataset=args.skill_labels,
            successful_only=args.successful_only,
            end_after_skill=args.end_after_skill,
            exclude_missing_end_skill=args.exclude_missing_end_skill,
            keep_missing_end_skill=args.keep_missing_end_skill,
        )

    run = run_uncertainty(analyze, config, settings, progress=print, bootstrap_seed=args.bootstrap_seed)
    run.metadata["input"] = str(args.input)
    run.metadata["config"] = str(args.config)
    run.write(args.output)
    for name, interval in run.summary()["intervals"].items():
        if name in ("p_sys", "mttf_h"):
            print(f"{name}: {interval['point']:.4g} [{interval['low']:.4g}, {interval['high']:.4g}]"
                  f" (+/-{100 * interval['relative_half_width']:.1f} %)")
    print(f"Results: {args.output}")
    return 0


def _top_level_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relaibotix",
        description="Validate data, run skill inference, and analyze robot behavior.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("h5", "config", "skills", "behavior", "reliability", "uncertainty", "experiments", "run", "gui"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        _top_level_parser().print_help()
        return 0
    if arguments and arguments[0] == "h5":
        return _run_h5(arguments[1:])
    if arguments and arguments[0] == "config":
        return _run_config(arguments[1:])
    if arguments and arguments[0] == "behavior":
        return _run_behavior(arguments[1:])
    if arguments and arguments[0] == "skills":
        return _run_skills(arguments[1:])
    if arguments and arguments[0] == "reliability":
        return _run_reliability(arguments[1:])
    if arguments and arguments[0] == "uncertainty":
        return _run_uncertainty(arguments[1:])
    if arguments and arguments[0] == "experiments":
        return _run_experiments(arguments[1:])
    if arguments and arguments[0] == "run":
        return _run_pipeline(arguments[1:])
    if arguments and arguments[0] == "gui":
        return _run_gui(arguments[1:])
    _top_level_parser().parse_args(arguments)
    return 0
