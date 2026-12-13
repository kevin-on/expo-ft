"""Resolve demo sources and preserve robot-specific replay seeding on resume."""

import json
from pathlib import Path


def resolve_demo_paths(dataset_path, robot_dataset_paths, num_robot, offline_ratio):
    """Return demo paths in robot order, or one legacy pooled-demo path.

    These paths contain preprocessed, canonical-frame demonstrations. No image
    or action mirroring belongs in replay initialization.
    """
    robot_paths = list(robot_dataset_paths or [])
    if robot_paths:
        if dataset_path:
            raise ValueError("Use either --dataset_path or --robot_dataset_path, not both")
        if len(robot_paths) != num_robot or any(not str(path).strip() for path in robot_paths):
            raise ValueError("--robot_dataset_path requires one nonempty path per robot, in robot order")
        if offline_ratio != 0:
            raise ValueError("--robot_dataset_path requires offline_ratio=0 (demo-seeded replay)")
        return [str(path) for path in robot_paths]
    if not dataset_path or not str(dataset_path).strip():
        raise ValueError("Specify --dataset_path or one --robot_dataset_path per robot")
    return [str(dataset_path)]


def check_replay_seed(checkpoint_dir, robot_dataset_paths, num_data, resuming, write=True):
    """Record/check explicit per-robot demo sources; legacy runs remain unchanged.

    Demos are reloaded before saved online transitions on resume. Reusing their
    original order and episode limit is necessary to reconstruct each buffer.
    The trainer calls this through LearnerGroup.call so the leader checks/writes
    the marker and all ranks receive any failure before loading demo data.
    Paths deliberately compare literally: this small marker does not establish
    dataset content identity or implement dataset relocation.
    """
    marker = Path(checkpoint_dir) / "replay_seed.json"
    paths = [str(path) for path in (robot_dataset_paths or [])]
    expected = {"robot_dataset_paths": paths, "num_data": num_data}
    if resuming:
        if not marker.exists():
            if paths:
                raise ValueError(
                    "Cannot add robot-specific demo initialization to a checkpoint without "
                    "replay_seed.json; resume with its original --dataset_path"
                )
            return
        if not paths:
            raise ValueError(
                "This checkpoint used robot-specific demos; resume with the original "
                "ordered --robot_dataset_path values and --num_data"
            )
        saved = json.loads(marker.read_text())
        if saved != expected:
            raise ValueError(
                "Replay demo initialization differs from replay_seed.json; keep the "
                "original ordered --robot_dataset_path values and --num_data on resume"
            )
    elif paths and write:
        marker.parent.mkdir(parents=True, exist_ok=True)
        temporary = marker.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(expected, indent=2) + "\n")
        temporary.replace(marker)
