"""Shared task loading and hardware-only robot profile overrides."""
import json
import os
from pathlib import Path

from expo_ft.env.contract import camera_serials, camera_views, robot_workspace


HARDWARE_KEYS = {
    "robot_id", "robot_server_ip", "robot_server_port", "model_frame",
    "camera_serials", "wrist_camera_serial", "side_camera_id", "wrist_camera_id",
    "camera_crops", "camera_intrinsics", "camera_extrinsics", "record_camera", "detector_image_key",
    "enable_spacemouse", "spacemouse_device_path",
    "spacemouse_device_number", "spacemouse_model",
}


def load_robot_profile(path):
    with open(path) as file:
        robot = json.load(file)
    if not isinstance(robot, dict):
        raise ValueError("Robot config must be a JSON object")
    extra = robot.keys() - HARDWARE_KEYS
    if extra:
        raise ValueError(f"Robot config accepts only hardware settings. Move {sorted(extra)} to the task config")
    return robot


def apply_robot_config(task, robot_config_path):
    robot = load_robot_profile(robot_config_path)
    ip, port = robot.get("robot_server_ip"), robot.get("robot_server_port")
    if not isinstance(ip, str) or not ip.strip():
        raise ValueError("Robot config requires robot_server_ip")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("robot_server_port must be an integer between 1 and 65535")
    camera_views(robot)
    # Collection has no GPU peer to check ownership. Only compare local profiles here.
    serials = camera_serials(robot)
    mouse = robot.get("spacemouse_device_path")
    path = Path(robot_config_path)
    for peer in path.parent.glob("robot-*.json"):
        number = peer.stem.removeprefix("robot-")
        if not number.isdecimal() or int(number) == robot["robot_id"]:
            continue
        other = json.loads(peer.read_text())
        if (ip, port) == (other.get("robot_server_ip"), other.get("robot_server_port")):
            raise ValueError(f"Duplicate robot server endpoint {ip}:{port} in {peer}")
        if mouse and mouse == other.get("spacemouse_device_path"):
            raise ValueError(f"Duplicate SpaceMouse path {mouse} in {peer}")
        overlap = serials & camera_serials(other)
        if overlap:
            raise ValueError(f"Camera ownership overlaps with {peer}: {sorted(overlap)}")
    workspace = robot_workspace(task, robot["robot_id"])
    resolved = dict(task) | robot | workspace
    del resolved["robot_workspaces"]
    if not task.get("record_fps"):
        resolved["record_camera"] = None
    return type(task)(resolved)


def check_cameras(profile):
    """Use the same discovery lock as DROID when multiple clients start together."""
    import fcntl
    import tempfile
    import pyzed.sl as sl

    lock = Path(tempfile.gettempdir()) / f"droid-zed-init-{os.getuid()}.lock"
    with lock.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        available = {str(camera.serial_number) for camera in sl.Camera.get_device_list()
                     if camera.camera_state == sl.CAMERA_STATE.AVAILABLE}
    missing = camera_serials(profile) - available
    if missing:
        raise RuntimeError(f"Robot {profile['robot_id']}: ZED cameras missing or busy: {sorted(missing)}")


def load_task_config(config_path: str, robot_config_path=None):
    """Load task config from a FILE PATH (or a dotted module path), like config_flags.

    A .py path is loaded by location, not turned into a dotted module name: config file
    names carry speed factors ("hang0.5speed.py") and a dot in the stem is a package
    separator to __import__, so the dotted route cannot import them at all.
    """
    if config_path.endswith('.py'):
        import importlib.util
        path = os.path.abspath(config_path)
        if not os.path.exists(path):
            raise ImportError(f"Task config '{config_path}' does not exist (looked at {path})")
        # A name, not a module path: the stem may hold dots, and nothing imports it back.
        spec = importlib.util.spec_from_file_location(
            f"_task_config_{os.path.splitext(os.path.basename(path))[0]}", path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            raise ImportError(f"Failed to load task config from '{config_path}': {e}")
    else:
        try:
            module = __import__(config_path.replace('/', '.'), fromlist=['get_config'])
        except Exception as e:
            raise ImportError(f"Failed to load task config from '{config_path}': {e}")

    task = module.get_config()
    if robot_config_path is not None:
        return apply_robot_config(task, robot_config_path)
    return task
