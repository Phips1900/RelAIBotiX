import json

import h5py
import numpy as np
import pytest

from relaibotix.cli import main
from relaibotix.experiments import configured_analyzer
from relaibotix.reliability import load_robot_config
from relaibotix.uncertainty import (
    UncertaintyRun,
    UncertaintySettings,
    compare_runs,
    draw_factors,
    run_uncertainty,
    with_torque_fraction,
)


def _write_config(path):
    path.write_text(json.dumps({
        "schema_version": "1.0",
        "robot": {"id": "test_robot", "name": "Test Robot", "type": "test"},
        "failure_probability_basis": "per_minute",
        "failure_probability_source": "test_source",
        "exposure_assumptions": {
            "source": "test_expert",
            "position_step": 0.001,
            "velocity_active": 0.03,
            "effort_active": 0.1,
            "velocity_bands": [0.5, 1.0],
            "effort_bands": [0.2, 0.6],
            "velocity_multipliers": [1.0, 1.5, 2.0],
            "effort_multipliers": [1.0, 1.5, 2.0],
            "distance_multipliers": [1.0, 1.5, 2.0],
        },
        "components": {
            "joint_1": {
                "type": "revolute_joint",
                "features": {"position": "joint_pos_1", "velocity": "joint_vel_1",
                             "effort": "joint_torque_1"},
                "exposure_references": {"velocity": 2.0, "effort": 10.0, "distance": 3.0},
                "failure_probability": 1e-6,
                "redundancy": {"copies": 1, "mode": "parallel"},
            },
            "joint_2": {
                "type": "revolute_joint",
                "features": {"position": "joint_pos_2", "velocity": "joint_vel_2",
                             "effort": "joint_torque_2"},
                "exposure_references": {"velocity": 2.0, "effort": 10.0, "distance": 3.0},
                "failure_probability": 1e-6,
                "redundancy": {"copies": 1, "mode": "parallel"},
            },
            "controller": {
                "type": "controller",
                "always_active": True,
                "failure_probability": 1e-6,
                "redundancy": {"copies": 1, "mode": "parallel"},
            },
        },
    }))


def _write_recordings(path, *, episodes=8, torque=2.0, seed=0):
    rng = np.random.default_rng(seed)
    names = ["joint_pos_1", "joint_vel_1", "joint_torque_1", "joint_pos_2", "joint_vel_2", "joint_torque_2"]
    with h5py.File(path, "w") as h5_file:
        data = h5_file.create_group("data")
        for index in range(episodes):
            lengths = rng.integers(8, 14, size=2)
            n = int(lengths.sum())
            t = np.arange(n) * 0.1
            velocity = 0.5 + 0.1 * rng.random(n)
            position = np.cumsum(velocity) * 0.1
            effort = torque * (1.0 + 0.2 * rng.random(n))
            features = np.column_stack([position, velocity, effort, position, velocity, 0.5 * effort])
            episode = data.create_group(f"demo_{index:06d}")
            dataset = episode.create_dataset("features", data=features)
            dataset.attrs["feature_names"] = names
            episode.create_dataset("timestamps/sim", data=t)
            episode.create_dataset("episode/index", data=np.full(n, index))
            episode.create_dataset("labels/skill_id", data=np.repeat([1, 2], lengths))


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "robot.json"
    _write_config(path)
    return path


SETTINGS = UncertaintySettings(resamples=20, draws=10, torque_fractions=(0.2, 0.3, 0.5))


def _run(h5, config, seed=5):
    robot = load_robot_config(config)
    return run_uncertainty(lambda varied: configured_analyzer(varied).analyze_h5(h5), robot, SETTINGS,
                           bootstrap_seed=seed)


def test_run_produces_all_layers(tmp_path, config):
    h5 = tmp_path / "a.h5"
    _write_recordings(h5)
    run = _run(h5, config)
    assert len(run.bootstrap) == 20 and len(run.torque_reference) == 3
    assert {mode: len(frame) for mode, frame in run.component_draws.items()} == {"shared": 10, "independent": 10}
    low, high = np.percentile(run.bootstrap["p_sys"], [2.5, 97.5])
    assert low <= run.point["p_sys"] * 1.05 and high >= run.point["p_sys"] * 0.95
    # A higher torque reference makes the same torque a smaller load.
    assert run.torque_reference["mttf_h"].is_monotonic_increasing
    nominal = run.torque_reference.set_index("torque_fraction").loc[0.3, "p_sys"]
    assert nominal == pytest.approx(run.point["p_sys"])
    run.write(tmp_path / "out")
    again = UncertaintyRun.read(tmp_path / "out")
    assert again.point == pytest.approx(run.point)
    assert again.settings == run.settings


def test_torque_fraction_scales_reference(config):
    robot = load_robot_config(config)
    varied = with_torque_fraction(robot, 0.6)
    assert varied.components["joint_1"].exposure_references["effort"] == pytest.approx(20.0)
    assert robot.components["joint_1"].exposure_references["effort"] == pytest.approx(10.0)


def test_shared_draws_use_one_joint_factor():
    factors = draw_factors(np.random.default_rng(3), ["joint_1", "joint_2", "controller"], "shared", 3.0)
    assert factors["joint_1"] == factors["joint_2"] != factors["controller"]
    factors = draw_factors(np.random.default_rng(3), ["joint_1", "joint_2", "controller"], "independent", 3.0)
    assert len(set(factors.values())) == 3


def test_compare_detects_robust_load_difference(tmp_path, config):
    light, heavy = tmp_path / "light.h5", tmp_path / "heavy.h5"
    _write_recordings(light, torque=1.0, seed=1)
    _write_recordings(heavy, torque=6.0, seed=2)
    table = compare_runs(_run(light, config, 1), _run(heavy, config, 2)).set_index("metric")
    assert table.loc["MTTF", "ratio"] > 1.0
    assert table.loc["MTTF", "resolved"]
    assert table.loc["MTTF", "component_shared_keep"] == 1.0


def test_compare_requires_paired_draws(tmp_path, config):
    h5 = tmp_path / "a.h5"
    _write_recordings(h5)
    run = _run(h5, config)
    other = UncertaintyRun(**{**run.__dict__, "settings": UncertaintySettings(seed=9)})
    with pytest.raises(ValueError, match="seed|draws"):
        compare_runs(run, other)


def test_uncertainty_cli(tmp_path, config, capsys):
    for name, torque in (("a", 1.0), ("b", 6.0)):
        _write_recordings(tmp_path / f"{name}.h5", torque=torque, seed=len(name))
        assert main(["uncertainty", "run", str(tmp_path / f"{name}.h5"), "--config", str(config),
                     "--output", str(tmp_path / name), "--resamples", "10", "--draws", "5",
                     "--torque-fractions", "0.3,0.5"]) == 0
    assert (tmp_path / "a" / "uncertainty.json").is_file()
    assert main(["uncertainty", "compare", str(tmp_path / "a"), str(tmp_path / "b"),
                 "--output", str(tmp_path / "comparison.csv")]) == 0
    output = capsys.readouterr().out
    assert "MTTF: A/B" in output and (tmp_path / "comparison.csv").is_file()
