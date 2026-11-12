"""Regression test against frozen thesis results.

The fixtures are the frozen behavioral profiles of two published case studies
(SO-101 ACT without torque, simulated Franka bottle 5 kg pi0.5 with torque).
Rebuilding the reliability model from them must give the published numbers,
so any change to the reliability pipeline that would alter the thesis tables
fails here.
"""

import gzip
import json
from pathlib import Path

import pytest

from relaibotix.behavioral.results import BehavioralResult
from relaibotix.reliability import analyze_reliability, load_robot_config

FIXTURES = Path(__file__).parent / "fixtures" / "frozen"
REPO = Path(__file__).resolve().parents[1]
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _behavior(experiment_id: str, tmp_path: Path) -> BehavioralResult:
    path = tmp_path / f"{experiment_id}.json"
    with gzip.open(FIXTURES / f"{experiment_id}_behavior.json.gz", "rb") as source:
        path.write_bytes(source.read())
    return BehavioralResult.read_json(path)


@pytest.mark.parametrize("experiment_id", sorted(EXPECTED))
def test_frozen_case_study_is_reproduced(experiment_id, tmp_path):
    expected = EXPECTED[experiment_id]
    config = load_robot_config(REPO / expected["robot_config"])
    result = analyze_reliability(
        _behavior(experiment_id, tmp_path), config, exposure_model=expected["exposure_model"]
    )
    assert result.dtmc_solution.failure_probability == pytest.approx(
        expected["failure_probability"], rel=1e-9
    )
    assert result.repeated_run_mttf.hours == pytest.approx(expected["mttf_hours"], rel=1e-9)
    skills = result.skill_probabilities.set_index("skill")["bdd_probability"]
    for skill, probability in expected["skill_failure_probabilities"].items():
        # The frozen JSON stores skill probabilities rounded to four digits.
        assert skills[skill] == pytest.approx(probability, rel=1e-3)
    assert result.mechanism_failures.empty
