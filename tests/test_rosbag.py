"""ROS bag adapter: synthetic ROS 1 and ROS 2 bags with two complete executions and one cut off."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

rosbags = pytest.importorskip("rosbags")
from rosbags.typesys import Stores, get_typestore  # noqa: E402

from relaibotix.data.rosbag import convert_rosbags  # noqa: E402

JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
MAPPING = {
    "joint_topic": "/joint_states", "joint_names": JOINTS,
    "gripper_topic": "/gripper/joint_states", "gripper_max_width": 0.08,
    "skill_topic": "/relaibotix/skill", "episode_end": ["end"], "episode_abort": ["abort"],
    "labels": {"start": "move", "move": "move", "pick": "pick", "carry": "carry",
               "place": {"after": {"carry": "place"}, "default": "move"}},
}
# (time, phase): two complete executions, then one without "end"
PHASES = [(0.0, "start"), (0.5, "move"), (1.0, "pick"), (1.5, "carry"), (2.0, "place"), (2.5, "end"),
          (3.0, "move"), (3.5, "pick"), (4.0, "carry"), (4.5, "place"), (5.0, "end"),
          (5.5, "move"), (6.0, "pick")]


def _write(path, version, phases=None):
    phases = phases or PHASES
    store = get_typestore(Stores.ROS1_NOETIC if version == 1 else Stores.ROS2_HUMBLE)
    JointState, String = store.types["sensor_msgs/msg/JointState"], store.types["std_msgs/msg/String"]
    Header, Time = store.types["std_msgs/msg/Header"], store.types["builtin_interfaces/msg/Time"]
    if version == 1:
        from rosbags.rosbag1 import Writer
        writer = Writer(path)
    else:
        from rosbags.rosbag2 import Writer
        writer = Writer(path, version=8)
    serialize = store.serialize_ros1 if version == 1 else store.serialize_cdr
    header = {"seq": 0} if version == 1 else {}

    def joint_state(t, names, position):
        n = len(names)
        stamp = Time(sec=int(t), nanosec=int((t % 1) * 1e9))
        return JointState(header=Header(**header, stamp=stamp, frame_id=""), name=names,
                          position=np.asarray(position, float), velocity=np.full(n, 0.1), effort=np.full(n, 2.0))

    with writer:
        kw = {"typestore": store}
        cj = writer.add_connection("/joint_states", JointState.__msgtype__, **kw)
        cg = writer.add_connection("/gripper/joint_states", JointState.__msgtype__, **kw)
        cs = writer.add_connection("/relaibotix/skill", String.__msgtype__, **kw)
        events = [(t, cs, String(data=name)) for t, name in phases]
        for t in np.arange(0.0, 6.5, 0.05):
            events.append((t, cj, joint_state(t, JOINTS, np.full(7, t))))
            events.append((t + 0.01, cg, joint_state(t, ["f1", "f2"], [0.02, 0.02])))
        for t, conn, msg in sorted(events, key=lambda e: e[0]):
            writer.write(conn, int((t + 1) * 1e9), serialize(msg, msg.__msgtype__))


@pytest.mark.parametrize("version", [1, 2])
def test_bag_becomes_two_labelled_executions(tmp_path, version):
    bag = tmp_path / ("test.bag" if version == 1 else "test_bag")
    _write(bag, version)
    out = convert_rosbags(MAPPING, [bag], tmp_path / "out.h5")
    with h5py.File(out) as h:
        episodes = h["episode_ids"][:]
        skills = h["skills/predicted"][:]
        names = json.loads(h["features"].attrs["feature_names_json"])
        gripper = h["features"][:, names.index("gripper_state")]
        meta = json.loads(h.attrs["episodes_json"])
    assert len(meta) == 2 and set(episodes) == {0, 1}
    for e in (0, 1):
        sequence = [s for i, s in enumerate(skills[episodes == e]) if i == 0 or s != skills[episodes == e][i - 1]]
        assert sequence == [1, 2, 3, 4]
    assert np.allclose(gripper, 0.5)


def test_resampling_and_missing_phase(tmp_path):
    bag = tmp_path / "test.bag"
    _write(bag, 1)
    out = convert_rosbags(MAPPING, [bag], tmp_path / "out.h5", rate_hz=10.0)
    with h5py.File(out) as h:
        assert np.allclose(np.diff(h["timestamps"][:20]), 0.1)
    broken = dict(MAPPING, labels={k: v for k, v in MAPPING["labels"].items() if k != "carry"})
    with pytest.raises(ValueError, match="carry"):
        convert_rosbags(broken, [bag], tmp_path / "broken.h5")


def test_aborted_execution_is_dropped(tmp_path):
    bag = tmp_path / "test.bag"
    phases = [(0.0, "move"), (0.5, "pick"), (1.0, "abort"), (1.5, "move"), (2.0, "pick"), (2.5, "carry"),
              (3.0, "place"), (3.5, "end")]
    _write(bag, 1, phases)
    out = convert_rosbags(MAPPING, [bag], tmp_path / "out.h5")
    with h5py.File(out) as h:
        assert len(json.loads(h.attrs["episodes_json"])) == 1
        assert h["timestamps"][:].max() < 2.1
