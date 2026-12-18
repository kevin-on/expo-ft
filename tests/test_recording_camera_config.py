"""Exercise task/profile composition and recorder ownership without devices."""
import json
import sys
from types import SimpleNamespace

import pytest

from client.real_utils.config import apply_robot_config, check_cameras
from expo_ft.env import contract


def profile(robot):
    side, wrist = str(2 * robot), str(2 * robot + 1)
    return dict(robot_id=robot, robot_server_ip="nuc", robot_server_port=4242 + robot,
                spacemouse_device_path=f"/dev/mouse{robot}", camera_serials=[side, wrist],
                side_camera_id=f"{side}_right", wrist_camera_id=f"{wrist}_left", wrist_camera_serial=wrist)


@pytest.mark.parametrize("field, value, message", [
    ("robot_server_ip", None, "robot_server_ip"),
    ("robot_server_port", None, "robot_server_port"),
    ("robot_server_port", profile(0)["robot_server_port"], "Duplicate robot server endpoint"),
    ("spacemouse_device_path", profile(0)["spacemouse_device_path"], "Duplicate SpaceMouse path"),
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
    side = r0["camera_serials"][0]
    if record:
        r1["record_camera"] = side
    else:
        r1["side_camera_id"] = f"{side}_left"  # Different eyes still share a physical camera.
        r1["camera_serials"][0] = side
    for robot in (r0, r1):
        (tmp_path / f"robot-{robot['robot_id']}.json").write_text(json.dumps(robot))
    monkeypatch.setattr(contract, "ROBOT_DIR", tmp_path)
    with pytest.raises(ValueError, match="ownership"):
        apply_robot_config({}, tmp_path / "robot-0.json")
    with pytest.raises(ValueError, match="ownership"):
        contract.expected_camera_views([0, 1])


def test_probe_requires_only_active_devices_including_hq(monkeypatch):
    robot = profile(1)
    available = set(robot["camera_serials"])
    monkeypatch.setitem(sys.modules, "droid.camera_utils.camera_readers.zed_camera", SimpleNamespace(
        available_zed_serials=lambda: available))
    check_cameras(robot)
    side = robot["camera_serials"][0]
    available.remove(side)
    with pytest.raises(RuntimeError, match="missing or busy"):
        check_cameras(robot)
    available.add(side)
    robot["record_camera"] = "99"
    with pytest.raises(RuntimeError, match="99"):
        check_cameras(robot)
    available.add("99")
    check_cameras(robot)
