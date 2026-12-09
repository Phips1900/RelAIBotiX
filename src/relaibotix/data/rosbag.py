"""Convert ROS 1 or ROS 2 bags into the flat RelAIBotiX HDF5 input.

The bag must contain the joint states (position, velocity, effort), the gripper
joint states, and a ``std_msgs/String`` topic on which the controller publishes
its current phase. A JSON mapping (see ``configs/ros/``) names the topics and
maps controller phases to skills:

* ``"PHASE": "skill"`` assigns the whole phase to one skill;
* ``"PHASE": ["skill_a", "skill_b"]`` splits the phase when the end effector
  arrives above the final position of the phase (horizontal distance below
  ``split_radius_m``); this needs ``pose_topic``;
* ``"PHASE": {"after": {"PREVIOUS": "skill"}, "default": "skill"}`` chooses the
  skill from the preceding phase.

An execution ends with a phase listed in ``episode_end``; an execution that
reaches a phase listed in ``episode_abort`` and executions cut off at the end of
a bag are dropped. The joint-state messages define the time base,
and all other signals are interpolated onto it; ``rate_hz`` resamples the time
base to a uniform grid. Bags are read with the ``rosbags`` library, which needs
no ROS installation (``pip install relaibotix[ros]``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import h5py
import numpy as np

SKILL_IDS = {"move": 1, "pick": 2, "carry": 3, "place": 4}


def _feature_names(n_joints: int) -> list[str]:
    return ([f"joint_pos_{i}" for i in range(1, n_joints + 1)]
            + [f"joint_vel_{i}" for i in range(1, n_joints + 1)]
            + [f"joint_torque_{i}" for i in range(1, n_joints + 1)]
            + ["gripper_state", "gripper_torque", "x", "y", "z"])


def _read_bag(path: Path, mapping: Mapping):
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as error:  # pragma: no cover - depends on the optional extra
        raise ImportError("Reading ROS bags requires the 'rosbags' package: pip install relaibotix[ros]") from error
    joints, grip, pose, phases = [], [], [], []
    names = list(mapping["joint_names"])
    pose_topic = mapping.get("pose_topic")
    topics = {mapping["joint_topic"], mapping["gripper_topic"], mapping["skill_topic"], pose_topic}
    with AnyReader([Path(path)]) as reader:
        connections = [c for c in reader.connections if c.topic in topics]
        for connection, stamp, raw in reader.messages(connections=connections):
            msg = reader.deserialize(raw, connection.msgtype)
            t = stamp * 1e-9
            if connection.topic == mapping["joint_topic"]:
                index = [list(msg.name).index(n) for n in names]
                joints.append(np.r_[t, np.asarray(msg.position)[index], np.asarray(msg.velocity)[index],
                                    np.asarray(msg.effort)[index]])
            elif connection.topic == mapping["gripper_topic"]:
                effort = np.asarray(msg.effort) if len(msg.effort) else np.zeros(1)
                grip.append([t, float(np.sum(msg.position)), float(np.sum(np.abs(effort)))])
            elif connection.topic == pose_topic:
                matrix = np.asarray(getattr(msg, mapping.get("pose_field", "O_T_EE")))
                pose.append([t, matrix[12], matrix[13], matrix[14]])  # column-major 4x4: translation
            else:
                phases.append((t, str(msg.data)))
    if not joints or not grip or not phases:
        raise ValueError(f"{path}: joint, gripper, or skill topic is missing or empty.")
    return np.array(joints), np.array(grip), (np.array(pose) if pose else None), phases


def _label_samples(t: np.ndarray, phases, mapping: Mapping, xyz: np.ndarray):
    """Return skill ids (0 = excluded), execution indices (-1 = excluded) and execution metadata."""

    labels = np.zeros(len(t), dtype=np.int64)
    episode = np.full(len(t), -1, dtype=np.int64)
    rules, ends = mapping["labels"], set(mapping["episode_end"])
    aborts = set(mapping.get("episode_abort", []))
    radius = float(mapping.get("split_radius_m", 0.01))
    current, previous, meta, open_episode = 0, None, [], False
    for i, (start, name) in enumerate(phases):
        stop = phases[i + 1][0] if i + 1 < len(phases) else t[-1] + 1.0
        window = (t >= start) & (t < stop)
        if name in ends:
            if open_episode:
                meta[-1]["end"] = start
                current += 1
            open_episode, previous = False, name
            continue
        if name in aborts:
            if open_episode:
                dropped = episode == current
                labels[dropped], episode[dropped] = 0, -1
                meta.pop()
            open_episode, previous = False, name
            continue
        if name not in rules:
            raise ValueError(f"Controller phase '{name}' has no entry in the mapping.")
        if not open_episode:
            meta.append({"execution": current, "start": start, "phases": [], "captures": 0})
            open_episode = True
        meta[-1]["phases"].append(name)
        meta[-1]["captures"] += int("CAPTURED" in name)
        rule = rules[name]
        if isinstance(rule, dict):
            rule = rule.get("after", {}).get(previous, rule["default"])
        if isinstance(rule, str):
            labels[window] = SKILL_IDS[rule]
        else:
            index = np.flatnonzero(window)
            if len(index):
                if np.isnan(xyz[index]).any():
                    raise ValueError(f"Phase '{name}' is split at arrival but the bag has no pose_topic.")
                distance = np.hypot(*(xyz[index, :2] - xyz[index[-1], :2]).T)
                arrival = index[np.argmax(distance < radius)]
                labels[index[index < arrival]] = SKILL_IDS[rule[0]]
                labels[index[index >= arrival]] = SKILL_IDS[rule[1]]
        episode[window] = current
        previous = name
    if open_episode:
        meta.pop()
        episode[episode == current] = -1
    return labels, episode, meta


def convert_rosbags(
    mapping: Mapping | str | Path,
    bags: Iterable[str | Path],
    output: str | Path,
    *,
    rate_hz: float | None = None,
    overwrite: bool = False,
) -> Path:
    """Write one flat RelAIBotiX HDF5 file with every complete execution in ``bags``."""

    if not isinstance(mapping, Mapping):
        mapping = json.loads(Path(mapping).read_text())
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} exists; use overwrite=True.")
    rate_hz = rate_hz or mapping.get("rate_hz")
    features, times, episodes, labels, meta, offset = [], [], [], [], [], 0
    for bag in bags:
        bag = Path(bag)
        joints, grip, pose, phases = _read_bag(bag, mapping)
        if rate_hz:
            grid = np.arange(joints[0, 0], joints[-1, 0], 1.0 / float(rate_hz))
            joints = np.column_stack([grid] + [np.interp(grid, joints[:, 0], joints[:, c])
                                               for c in range(1, joints.shape[1])])
        t = joints[:, 0]
        width = np.interp(t, grip[:, 0], grip[:, 1]) / float(mapping.get("gripper_max_width", 1.0))
        gripper_effort = np.interp(t, grip[:, 0], grip[:, 2])
        xyz = (np.column_stack([np.interp(t, pose[:, 0], pose[:, k]) for k in (1, 2, 3)])
               if pose is not None else np.full((len(t), 3), np.nan))
        skill, episode, bag_meta = _label_samples(t, phases, mapping, xyz)
        matrix = np.column_stack([joints[:, 1:], width, gripper_effort, xyz])
        for e in np.unique(episode[episode >= 0]):
            keep = (episode == e) & (skill > 0)
            features.append(matrix[keep])
            labels.append(skill[keep])
            times.append(t[keep] - t[keep][0])
            episodes.append(np.full(int(keep.sum()), offset + e, dtype=np.int64))
        for item in bag_meta:
            item.update(execution=offset + item["execution"], bag=bag.name)
        meta += bag_meta
        offset += len(bag_meta)
    if not meta:
        raise ValueError("No complete execution found in the bags.")
    n_joints = len(mapping["joint_names"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as handle:
        data = handle.create_dataset("features", data=np.concatenate(features), compression="gzip")
        data.attrs["feature_names_json"] = json.dumps(_feature_names(n_joints))
        handle.create_dataset("timestamps", data=np.concatenate(times))
        handle.create_dataset("episode_ids", data=np.concatenate(episodes))
        skills = np.concatenate(labels)
        handle.create_dataset("skills/ground_truth", data=skills)
        predicted = handle.create_dataset("skills/predicted", data=skills)
        predicted.attrs["class_skill_ids"] = np.array(list(SKILL_IDS.values()), dtype=np.int64)
        predicted.attrs["class_names_json"] = json.dumps([name.capitalize() for name in SKILL_IDS])
        handle.attrs["skill_names_json"] = json.dumps({v: k for k, v in SKILL_IDS.items()})
        handle.attrs["episodes_json"] = json.dumps(meta)
        handle.attrs["source"] = "ROS bag; labels are controller phases mapped to skills"
        handle.attrs["rate_hz"] = float(rate_hz or 0.0)
    return output
