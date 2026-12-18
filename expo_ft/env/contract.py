"""Shared model inputs and task settings for rollouts and checkpoints."""
import json
from pathlib import Path

import numpy as np

IMAGE_KEYS = ('exterior_image_1_left', 'exterior_image_2_left', 'wrist_image_left')
# The critic stacks image channels in this order unless the task overrides it.
CRITIC_CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb")
MODEL_KEYS = (*IMAGE_KEYS, 'cartesian_position', 'gripper_position')
TASK_KEYS = ('auto_reset_steps', 'control_hz', 'action_space', 'gripper_action_space', 'language_instruction')
ROBOT_DIR = Path(__file__).resolve().parents[2] / "configs/robots"


class EpisodeStartCancelled(Exception):
    """A single robot must wait for another start or an explicit reset."""

    def __init__(self, result):
        self.result = result
        super().__init__(result["message"])


def model_inputs(observation):
    result = {key: observation[key] for key in MODEL_KEYS}
    if 'prompt' in observation:
        result['prompt'] = observation['prompt']
    return result


def mirror_image(image):
    return np.ascontiguousarray(np.asarray(image)[:, ::-1, :])


def reflect_cartesian_inplace(vector):
    """Flip Y, roll and yaw on the caller's copy of a pose or velocity."""
    vector[[1, 3, 5]] *= -1


def task_settings(task):
    return {key: task[key] for key in TASK_KEYS}


def checkpoint_task_settings(task):
    """Task settings saved by training and checked when restoring EXPO."""
    return dict(task_settings(task), edit_action_xyzg=task.edit_action_xyzg,
                critic_camera_keys=list(task.get("critic_camera_keys", CRITIC_CAMERA_KEYS)))


def validate_action_space(task):
    if (task.action_space, task.gripper_action_space) != ("cartesian_velocity", "velocity"):
        raise ValueError("EXPO requires Cartesian velocity and gripper velocity")


def camera_views(profile):
    """Validate physical side/wrist assignments without importing workstation SDKs."""
    if type(profile.get("robot_id")) is not int or profile["robot_id"] < 0:
        raise ValueError("Expected a non-negative integer robot_id")
    views = {key: profile[key] for key in ("side_camera_id", "wrist_camera_id")}
    if profile.get("detector_image_key"):
        views["detector_image_key"] = profile["detector_image_key"]
    serials = []
    for key, view in views.items():
        serial, _, eye = str(view).rpartition("_")
        if not serial.isdecimal() or eye not in ("left", "right"):
            raise ValueError(f"Invalid {key}: {view!r}, expected SERIAL_left or SERIAL_right")
        serials.append(serial)
    allowed = [str(s) for s in profile["camera_serials"]]
    if len(set(allowed)) != len(allowed) or not set(serials) <= set(allowed):
        raise ValueError("camera_serials must be distinct and include the selected cameras")
    if serials[0] == serials[1] or serials[1] != str(profile["wrist_camera_serial"]):
        raise ValueError("Side and wrist must be distinct and wrist_camera_id must match wrist_camera_serial")
    return views


def camera_serials(profile):
    serials = {profile[key].rsplit("_", 1)[0] for key in ("side_camera_id", "wrist_camera_id")}
    if profile.get("detector_image_key"):
        serials.add(profile["detector_image_key"].rsplit("_", 1)[0])
    if profile.get("record_camera"):
        record = str(profile["record_camera"]).strip().split("_", 1)[0]
        if record in serials:
            raise ValueError("record_camera must be a dedicated camera")
        serials.add(record)
    return serials


def expected_camera_views(robot_ids):
    """GPU-side views keyed by the selected physical robot IDs."""
    expected = {}
    owned = set()
    for robot_id in robot_ids:
        path = ROBOT_DIR / f"robot-{robot_id}.json"
        profile = json.loads(path.read_text())
        if profile["robot_id"] != robot_id:
            raise ValueError(f"{path}: expected robot_id={robot_id}")
        expected[str(robot_id)] = camera_views(profile)
        serials = camera_serials(profile)
        if owned & serials:
            raise ValueError(f"Camera ownership overlaps at {path}: {sorted(owned & serials)}")
        owned.update(serials)
    return expected


def robot_workspace(task, robot_id):
    """Resolve physical XYZ limits and the home pose for this task and arm."""
    if type(robot_id) is not int or robot_id < 0:
        raise ValueError("Expected a non-negative integer robot_id")
    workspace = task.get("robot_workspaces", {}).get(str(robot_id))
    if workspace is None:
        raise ValueError(f"Task config needs robot_workspaces['{robot_id}'] with bounds and reset_joints")
    bounds = np.asarray(workspace.get("bounds"), dtype=np.float64)
    joints = np.asarray(workspace.get("reset_joints"), dtype=np.float64)
    if (bounds.shape != (3, 2) or not np.isfinite(bounds).all()
            or not np.all(bounds[:, 0] < bounds[:, 1])):
        raise ValueError(f"Robot {robot_id} bounds must contain three finite [min, max] pairs with min < max")
    if joints.shape != (7,) or not np.isfinite(joints).all():
        raise ValueError(f"Robot {robot_id} reset_joints must contain seven finite joint angles in radians")
    result = dict(bounds=bounds, reset_joints=joints)
    if "pre_reset_joints" in workspace:
        result["pre_reset_joints"] = workspace["pre_reset_joints"]
    return result


def rollout_settings(task):
    """Serialize the resolved task for the preflight exchange."""
    return dict(task_settings(task), bounds=task["bounds"].tolist(),
                reset_joints=task["reset_joints"].tolist(), pre_reset_joints=task.get("pre_reset_joints"),
                camera_kwargs=task["camera_kwargs"].to_dict(), record_fps=task["record_fps"],
                record_resolution=list(task.get("record_resolution") or ()))


def environment_request(task, robot_id, views, *, env_usage, video_dir, episode_offset=0):
    resolved = dict(task) | robot_workspace(task, robot_id)
    return dict(env_usage=env_usage, expected_robot_id=robot_id, expected_camera_views=views,
                expected_task_settings=rollout_settings(resolved),
                video_dir=str(video_dir), episode_offset=episode_offset)


def validate_task(task, expected):
    actual = rollout_settings(task)
    if expected is None or set(expected) != set(actual):
        raise ValueError(f'expected_task_settings must contain exactly {tuple(actual)}')
    for key, value in actual.items():
        if value != expected[key]:
            raise ValueError(f'Task mismatch for {key}: expected {expected[key]!r}, got {value!r}')
