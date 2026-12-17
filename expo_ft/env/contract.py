"""Shared model inputs and the task settings checked before opening hardware."""
import json
from pathlib import Path

IMAGE_KEYS = ('exterior_image_1_left', 'exterior_image_2_left', 'wrist_image_left')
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


def task_settings(task):
    return {key: task[key] for key in TASK_KEYS}


def validate_action_space(task):
    if (task.action_space, task.gripper_action_space) != ("cartesian_velocity", "velocity"):
        raise ValueError("EXPO requires Cartesian velocity and gripper velocity")


def camera_views(profile):
    """Validate physical side/wrist assignments without importing workstation SDKs."""
    if type(profile.get("robot_id")) is not int or profile["robot_id"] < 0:
        raise ValueError("Expected a non-negative integer robot_id")
    views = {key: profile[key] for key in ("side_camera_id", "wrist_camera_id")}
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
    if profile.get("record_camera"):
        record = str(profile["record_camera"]).strip().split("_", 1)[0]
        if record in serials:
            raise ValueError("record_camera must be a dedicated camera")
        serials.add(record)
    return serials


def expected_camera_views(robot_ids):
    """GPU-side views keyed by physical robot ID, including either choice for one-slot training."""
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


def validate_task(task, expected):
    if expected is None or set(expected) != set(TASK_KEYS):
        raise ValueError(f'expected_task_settings must contain exactly {TASK_KEYS}')
    for key in TASK_KEYS:
        if task[key] != expected[key]:
            raise ValueError(f'Task mismatch for {key}: expected {expected[key]!r}, got {task[key]!r}')
