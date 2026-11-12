"""Optional gear-fatigue failure mechanism.

The mechanism is opt-in. Without it, and with a share of zero, every result
must equal the model without the mechanism.
"""

import json
import math

import numpy as np
import pytest

from relaibotix.experiments import configured_analyzer
from relaibotix.reliability import analyze_component_sensitivity, analyze_reliability, load_robot_config
from relaibotix.reliability.config import with_gear_fatigue
from relaibotix.reliability.fault_tree import bdd_probability, bottom_up_probability

ASSUMPTIONS = {
    "source": "test_expert",
    "position_step": 0.001,
    "velocity_active": 0.01,
    "effort_active": 0.001,
    "velocity_bands": [0.3, 0.6],
    "effort_bands": [0.3, 0.6],
    "velocity_multipliers": [1.0, 1.5, 2.0],
    "effort_multipliers": [1.0, 2.0, 5.0],
    "distance_multipliers": [1.0, 1.5, 2.0],
}
RATED_TORQUE = 5.0
RATED_SPEED = 2.0


def _config(path, *, gear_fatigue=None, redundancy=1):
    joint = {
        "type": "revolute_joint",
        "features": {"position": "joint_pos_1", "velocity": "joint_vel_1", "effort": "joint_torque_1"},
        "exposure_references": {"velocity": 2.0, "effort": 10.0},
        "failure_probability": 1e-6,
        "redundancy": {"copies": redundancy, "mode": "parallel"},
    }
    if gear_fatigue is not None:
        joint["failure_mechanisms"] = {"gear_fatigue": gear_fatigue}
    path.write_text(json.dumps({
        "schema_version": "1.0",
        "robot": {"id": "test_robot", "name": "Test Robot", "type": "test"},
        "failure_probability_basis": "per_minute",
        "failure_probability_source": "test_source",
        "exposure_assumptions": ASSUMPTIONS,
        "components": {
            "joint_1": joint,
            "controller": {
                "type": "controller",
                "always_active": True,
                "failure_probability": 1e-8,
                "redundancy": {"copies": 1, "mode": "parallel"},
            },
        },
    }))
    return load_robot_config(path)


def _recording(torque, speed, *, seconds=2.0, dt=0.01, episodes=2):
    """Two skills per episode with constant torque and constant joint speed."""

    samples = int(round(seconds / dt)) + 1
    times = np.arange(samples) * dt
    rows, labels, episode_ids = [], [], []
    for episode in range(episodes):
        position = speed * times
        velocity = np.full(samples, speed)
        effort = np.full(samples, torque)
        rows.append(np.column_stack([position, velocity, effort]))
        labels.append(np.where(times < seconds / 2, 1, 2))
        episode_ids.append(np.full(samples, episode))
    return {
        "features": np.vstack(rows),
        "feature_names": ["joint_pos_1", "joint_vel_1", "joint_torque_1"],
        "skill_labels": np.concatenate(labels),
        "timestamps": np.concatenate([times] * episodes),
        "episode_ids": np.concatenate(episode_ids),
    }


def _behavior(config, recording):
    return configured_analyzer(config, {1: "Move", 2: "Carry"}).analyze(**recording)


def test_one_second_at_rated_torque_and_speed_is_one_equivalent_second(tmp_path):
    config = _config(tmp_path / "robot.json", gear_fatigue={
        "share": 0.5, "rated_torque": RATED_TORQUE, "rated_speed": RATED_SPEED,
    })
    behavior = _behavior(config, _recording(RATED_TORQUE, RATED_SPEED, seconds=2.0, episodes=1))
    total = behavior.joint_metrics["gear_fatigue_exposure"].sum()
    assert total == pytest.approx(2.0, rel=1e-9)
    assert behavior.metadata["gear_fatigue"]["parameters"] == config.gear_fatigue_parameters


def test_exposure_follows_the_load_life_law(tmp_path):
    config = _config(tmp_path / "robot.json", gear_fatigue={
        "share": 0.5, "rated_torque": RATED_TORQUE, "rated_speed": RATED_SPEED, "exponent": 3.0,
    })
    behavior = _behavior(config, _recording(RATED_TORQUE / 2, RATED_SPEED / 4, seconds=2.0, episodes=1))
    expected = 0.5**3 * 0.25 * 2.0
    assert behavior.joint_metrics["gear_fatigue_exposure"].sum() == pytest.approx(expected, rel=1e-9)


def test_stationary_joint_has_no_fatigue_but_keeps_its_time_event(tmp_path):
    config = _config(tmp_path / "robot.json", gear_fatigue={
        "share": 0.5, "rated_torque": RATED_TORQUE, "rated_speed": RATED_SPEED,
    })
    behavior = _behavior(config, _recording(2 * RATED_TORQUE, 0.0))
    assert behavior.joint_metrics["gear_fatigue_exposure"].sum() == 0.0
    result = analyze_reliability(behavior, config)
    mechanisms = result.mechanism_failures
    assert (mechanisms["gear_fatigue_probability"] == 0.0).all()
    assert (mechanisms["operating_time_probability"] > 0.0).all()


def test_without_mechanism_outputs_are_unchanged(tmp_path):
    config = _config(tmp_path / "robot.json")
    assert config.gear_fatigue_parameters == {}
    behavior = _behavior(config, _recording(3.0, 0.5))
    assert "gear_fatigue_exposure" not in behavior.joint_metrics.columns
    assert "gear_fatigue_exposure" not in behavior.joint_summary.columns
    assert "gear_fatigue" not in behavior.metadata
    result = analyze_reliability(behavior, config)
    assert result.mechanism_failures.empty
    payload = json.loads(result.write_json(tmp_path / "reliability.json").read_text())
    assert "mechanism_failures" not in payload
    assert set(result.fault_trees["Move"].basic_events) == {"joint_1", "controller"}


def test_share_zero_gives_identical_results(tmp_path):
    recording = _recording(3.0, 0.5)
    plain_config = _config(tmp_path / "plain.json")
    zero_config = _config(tmp_path / "zero.json", gear_fatigue={
        "share": 0.0, "rated_torque": RATED_TORQUE, "rated_speed": RATED_SPEED,
    })
    plain = analyze_reliability(_behavior(plain_config, recording), plain_config)
    zero = analyze_reliability(_behavior(zero_config, recording), zero_config)
    assert zero.dtmc_solution.failure_probability == plain.dtmc_solution.failure_probability
    assert zero.repeated_run_mttf.seconds == plain.repeated_run_mttf.seconds
    assert zero.mechanism_failures.empty


def test_share_splits_the_rate_into_two_basic_events(tmp_path):
    share = 0.4
    config = _config(tmp_path / "robot.json", gear_fatigue={
        "share": share, "rated_torque": RATED_TORQUE, "rated_speed": RATED_SPEED,
    })
    result = analyze_reliability(_behavior(config, _recording(3.0, 0.5)), config)
    rate = -math.log1p(-1e-6) / 60.0
    for row in result.mechanism_failures.itertuples(index=False):
        assert row.operating_time_hazard == pytest.approx((1 - share) * rate * row.operating_time_exposure)
        assert row.gear_fatigue_hazard == pytest.approx(share * rate * row.gear_fatigue_exposure)
    tree = result.fault_trees["Move"]
    assert tree.gates["loss_of_joint_1"].operator == "OR"
    assert set(tree.gates["loss_of_joint_1"].children) == {
        "joint_1__operating_time", "joint_1__gear_fatigue",
    }
    assert bottom_up_probability(tree) == pytest.approx(bdd_probability(tree).probability, rel=1e-12)


def test_reference_rate_moves_the_calibration_point(tmp_path):
    recording = _recording(3.0, 0.5)
    rated = _config(tmp_path / "rated.json", gear_fatigue={
        "share": 0.5, "rated_torque": RATED_TORQUE, "rated_speed": RATED_SPEED,
    })
    typical = _config(tmp_path / "typical.json", gear_fatigue={
        "share": 0.5, "rated_torque": RATED_TORQUE, "rated_speed": RATED_SPEED,
        "reference_rate": 0.1,
    })
    behavior = _behavior(rated, recording)
    assert typical.gear_fatigue_parameters == rated.gear_fatigue_parameters
    rated_result = analyze_reliability(behavior, rated)
    typical_result = analyze_reliability(behavior, typical)
    assert typical_result.mechanism_failures["gear_fatigue_hazard"].sum() == pytest.approx(
        10.0 * rated_result.mechanism_failures["gear_fatigue_hazard"].sum(), rel=1e-9
    )
    assert typical_result.mechanism_failures["operating_time_hazard"].sum() == pytest.approx(
        rated_result.mechanism_failures["operating_time_hazard"].sum(), rel=1e-12
    )


def test_heavier_load_raises_the_fatigue_contribution(tmp_path):
    config = _config(tmp_path / "robot.json", gear_fatigue={
        "share": 0.5, "rated_torque": RATED_TORQUE, "rated_speed": RATED_SPEED,
    })
    light = analyze_reliability(_behavior(config, _recording(1.0, 0.5)), config)
    heavy = analyze_reliability(_behavior(config, _recording(4.0, 0.5)), config)
    assert heavy.mechanism_failures["gear_fatigue_hazard"].sum() == pytest.approx(
        light.mechanism_failures["gear_fatigue_hazard"].sum() * 4.0**3, rel=1e-9
    )


def test_reliability_rejects_behavior_without_fatigue_exposure(tmp_path):
    plain_config = _config(tmp_path / "plain.json")
    behavior = _behavior(plain_config, _recording(3.0, 0.5))
    fatigue_config = _config(tmp_path / "fatigue.json", gear_fatigue={
        "share": 0.5, "rated_torque": RATED_TORQUE, "rated_speed": RATED_SPEED,
    })
    with pytest.raises(ValueError, match="gear-fatigue"):
        analyze_reliability(behavior, fatigue_config)


def test_sensitivity_still_runs_with_mechanisms(tmp_path):
    config = _config(tmp_path / "robot.json", gear_fatigue={
        "share": 0.5, "rated_torque": RATED_TORQUE, "rated_speed": RATED_SPEED,
    })
    table = analyze_component_sensitivity(_behavior(config, _recording(3.0, 0.5)), config)
    assert table.iloc[0]["component"] == "joint_1"


@pytest.mark.parametrize("block, message", [
    ({"share": 1.5, "rated_torque": 5.0, "rated_speed": 2.0}, "share"),
    ({"share": 0.5, "rated_torque": -1.0, "rated_speed": 2.0}, "positive"),
    ({"share": 0.5, "rated_speed": 2.0}, "rated_torque"),
    ({"rated_torque": 5.0, "rated_speed": 2.0}, "share"),
])
def test_invalid_gear_fatigue_blocks_are_rejected(tmp_path, block, message):
    with pytest.raises(ValueError, match=message):
        _config(tmp_path / "robot.json", gear_fatigue=block)


def test_fractions_resolve_against_configured_limits(tmp_path):
    config = _config(tmp_path / "robot.json", gear_fatigue={
        "share": 0.5, "rated_torque_fraction": 0.5, "rated_speed_fraction": 1.0,
    })
    mechanism = config.components["joint_1"].gear_fatigue
    assert mechanism.rated_torque == 5.0
    assert mechanism.rated_speed == 2.0


def test_gear_fatigue_cannot_be_combined_with_redundancy(tmp_path):
    with pytest.raises(ValueError, match="redundancy"):
        _config(tmp_path / "robot.json", redundancy=2, gear_fatigue={
            "share": 0.5, "rated_torque": 5.0, "rated_speed": 2.0,
        })


def test_with_gear_fatigue_adds_the_mechanism_to_measured_joints_only():
    config = load_robot_config("configs/robots/franka.json")
    updated = with_gear_fatigue(config, share=0.25)
    joints = [name for name in updated.components if name.startswith("joint_")]
    assert all(updated.components[name].gear_fatigue is not None for name in joints)
    assert updated.components["joint_1"].gear_fatigue.rated_torque == pytest.approx(43.5)
    assert updated.components["joint_1"].gear_fatigue.rated_speed == pytest.approx(2.175)
    for name in ("gripper", "controller", "power_supply", "front_camera", "wrist_camera"):
        assert updated.components[name].gear_fatigue is None
    assert all(component.gear_fatigue is None for component in config.components.values())
