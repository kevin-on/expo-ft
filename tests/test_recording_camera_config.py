"""Exercise task/profile composition and recorder ownership without devices."""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from client.envs.zed_recorder import normalize_zed_serial, release_zed_from_reader
from client.real_utils.config import apply_robot_config, check_cameras, load_task_config
from expo_ft.env import contract

ROOT = Path(__file__).resolve().parents[1]


def profile(robot):
    return json.loads((ROOT / f"configs/robots/robot-{robot}.json").read_text())


@pytest.mark.parametrize("override", [
    {"side_camera_id": "29838012_middle"}, {"side_camera_id": "15577469_left"},
    {"wrist_camera_serial": "29838012"}, {"camera_serials": ["12841040", "12841040"]},
])
def test_invalid_camera_profile_rejected_without_devices(override):
    with pytest.raises(ValueError):
        contract.camera_views(profile(1) | override)


@pytest.mark.parametrize("field, value, message", [
    ("robot_server_ip", None, "robot_server_ip"),
    ("robot_server_ip", " ", "robot_server_ip"),
    ("robot_server_port", None, "robot_server_port"),
    ("robot_server_port", "4243", "robot_server_port"),
    ("robot_server_port", 0, "robot_server_port"),
    ("robot_server_port", 65536, "robot_server_port"),
    ("robot_server_port", 4242, "Duplicate robot server endpoint"),
    ("spacemouse_device_path", "/dev/hidraw0", "Duplicate SpaceMouse path"),
])
def test_reject_misrouted_workstation_profile(tmp_path, field, value, message):
    (tmp_path / "robot-0.json").write_text(json.dumps(profile(0)))
    robot = profile(1)
    if value is None:
        del robot[field]
    else:
        robot[field] = value
    path = tmp_path / "robot-1.json"
    path.write_text(json.dumps(robot))
    with pytest.raises(ValueError, match=message):
        apply_robot_config({}, path)


@pytest.mark.parametrize("record", [False, True])
def test_ownership_checked_before_ws_or_gpu_setup(monkeypatch, tmp_path, record):
    r0, r1 = profile(0), profile(1)
    if record:
        r1["record_camera"] = r0["camera_serials"][0]
    else:
        r1["side_camera_id"] = "38651013_left"  # Different eyes still share a physical camera.
        r1["camera_serials"][0] = "38651013"
    for robot in (r0, r1):
        (tmp_path / f"robot-{robot['robot_id']}.json").write_text(json.dumps(robot))
    monkeypatch.setattr(contract, "ROBOT_DIR", tmp_path)
    with pytest.raises(ValueError, match="ownership"):
        apply_robot_config({}, tmp_path / "robot-0.json")
    with pytest.raises(ValueError, match="ownership"):
        contract.expected_camera_views([0, 1])


def test_probe_requires_only_active_devices_including_hq(monkeypatch):
    robot = profile(1)
    devices = [SimpleNamespace(serial_number=int(s), camera_state=1) for s in robot["camera_serials"]]
    sdk = SimpleNamespace(Camera=SimpleNamespace(get_device_list=lambda: devices),
                          CAMERA_STATE=SimpleNamespace(AVAILABLE=1))
    monkeypatch.setitem(sys.modules, "pyzed", SimpleNamespace(sl=sdk))
    monkeypatch.setitem(sys.modules, "pyzed.sl", sdk)
    check_cameras(robot)
    devices[0].camera_state = 0
    with pytest.raises(RuntimeError, match="29838012"):
        check_cameras(robot)
    devices[0].camera_state = 1
    robot["record_camera"] = "90000000"
    with pytest.raises(RuntimeError, match="90000000"):
        check_cameras(robot)
    devices.append(SimpleNamespace(serial_number=90000000, camera_state=1))
    check_cameras(robot)


@pytest.fixture
def pick_environment():
    path = ROOT / "client/envs/droid_env.py"
    definition = next(node for node in ast.parse(path.read_text()).body
                      if isinstance(node, ast.ClassDef) and node.name == "PickBlocksEnv")
    events = []

    class BaseEnv:
        def __init__(self, record_camera=None, side_camera_id=None, wrist_camera_id=None,
                     video_dir=None, **kwargs):
            events.append("hardware initialized")
            self.record_camera = record_camera
            self.video_dir = video_dir
            self.camera_reader = SimpleNamespace(
                set_trajectory_mode=lambda: None,
                camera_dict={normalize_zed_serial(key): SimpleNamespace(disable_camera=lambda: None)
                             for key in (side_camera_id, wrist_camera_id)},
            )

        def close(self):
            pass

    def recorder(directory, *, serial, resolution, fps):
        events.append(("recorder", serial, resolution, fps))
        return SimpleNamespace(close=lambda: None)

    namespace = dict(DroidEnv=BaseEnv, np=np, ZedRecorder=recorder,
                     normalize_zed_serial=normalize_zed_serial,
                     release_zed_from_reader=release_zed_from_reader,
                     PickBlocksDetector=lambda **kwargs: None)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["PickBlocksEnv"], events


@pytest.mark.parametrize("robot", [0, 1])
def test_dynamic_pick_profiles_keep_both_observation_cameras(pick_environment, robot):
    task = load_task_config(str(ROOT / "configs/task/dynamic_pick.py"),
                            str(ROOT / f"configs/robots/robot-{robot}.json"))
    environment, events = pick_environment
    assert task.record_camera is None
    env = environment(**dict(task), video_dir="unused")
    try:
        assert events == ["hardware initialized"]
        assert set(env.camera_reader.camera_dict) == set(task.camera_serials)
        assert env._recorder is None
    finally:
        env.close()


@pytest.mark.parametrize("record_camera", ["29838012", "29838012_left", "12841040", "12841040_right"])
def test_recording_camera_overlap_rejects_before_hardware(pick_environment, record_camera):
    environment, events = pick_environment
    with pytest.raises(ValueError, match="dedicated camera"):
        environment(record_camera=record_camera, side_camera_id="29838012_left",
                    wrist_camera_id="12841040_right", video_dir="unused")
    assert events == []


def test_dedicated_hq_recording_remains_available(pick_environment, tmp_path):
    path = tmp_path / "robot-1.json"
    path.write_text(json.dumps(profile(1) | {"record_camera": "90000000"}))
    assert load_task_config("configs/task/pick.py", path).record_camera is None
    task = load_task_config("configs/task/dynamic_pick.py", path)
    environment, events = pick_environment
    env = environment(**dict(task), video_dir="unused")
    try:
        assert events == ["hardware initialized", ("recorder", "90000000", (1280, 720), 30)]
        assert set(env.camera_reader.camera_dict) == {"29838012", "12841040"}
    finally:
        env.close()
