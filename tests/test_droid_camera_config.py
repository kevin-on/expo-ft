"""Check the robot profiles against the selected DROID checkout with a fake ZED SDK.

Use DROID_SOURCE=/path/to/droid when client/droid is not installed. No cameras,
robot connections, network access, or modifications to that checkout are needed.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from client.real_utils.config import load_task_config


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "droid/camera_utils/camera_readers/zed_camera.py",
    "droid/camera_utils/wrappers/multi_camera_wrapper.py",
    "droid/robot_env.py",
)


@pytest.fixture(scope="module")
def droid_source():
    source = Path(os.environ.get("DROID_SOURCE", ROOT / "client/droid"))
    if not source.is_dir():
        pytest.skip("Set DROID_SOURCE to the DROID checkout used by the client")
    return source


@pytest.fixture
def cameras(monkeypatch, droid_source):
    def module(name, **values):
        result = ModuleType(name)
        result.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    for name in ("droid", "droid.camera_utils", "droid.camera_utils.camera_readers",
                 "droid.camera_utils.wrappers", "droid.misc", "droid.calibration", "pyzed"):
        module(name, __path__=[])
    module("droid.misc.parameters", hand_camera_id="15577469", nuc_ip="unused")
    module("droid.misc.time", time_ms=lambda: 123)
    module("droid.misc.transformations", change_pose_frame=lambda pose, _: pose)
    module("droid.misc.server_interface", ServerInterface=lambda ip_address, port: None)
    module("droid.calibration.calibration_utils", load_calibration_info=lambda: {})
    module("droid.camera_utils.info", camera_type_dict={}, get_camera_type=lambda _: "varied_camera")
    module("gym", Env=object)

    class InitParameters(SimpleNamespace):
        def set_from_serial_number(self, serial):
            self.serial = serial

    class Mat:
        def get_data(self):
            return self.data

    class Camera:
        opened = []

        @staticmethod
        def get_device_list():
            return [SimpleNamespace(serial_number=serial)
                    for serial in (38651013, 15577469, 29838012, 12841040)]

        def open(self, params):
            self.params = params
            self.retrieved = []
            self.closed = False
            self.opened.append(self)
            return 0

        def get_camera_information(self):
            intrinsics = SimpleNamespace(fx=1, fy=1, cx=0, cy=0, disto=[])
            return SimpleNamespace(camera_configuration=SimpleNamespace(
                calibration_parameters=SimpleNamespace(left_cam=intrinsics, right_cam=intrinsics)))

        def grab(self, _):
            return 0

        def get_timestamp(self, _):
            return SimpleNamespace(get_milliseconds=lambda: 123)

        def retrieve_image(self, frame, view, **_):
            self.retrieved.append(view)
            value = {"LEFT": 17, "RIGHT": 29, "SIDE_BY_SIDE": 41}[view]
            frame.data = np.full((2, 3, 3), [value, value + 1, value + 2], np.uint8)
            return 0

        def retrieve_measure(self, *_args, **_kwargs):
            raise AssertionError("RGB-only profiles must not retrieve depth")

        def close(self):
            self.closed = True

    module("pyzed.sl", Camera=Camera, Mat=Mat, InitParameters=InitParameters,
           RuntimeParameters=SimpleNamespace, Resolution=lambda *size: size,
           RESOLUTION=SimpleNamespace(HD1080="1080p", HD720="720p", HD2K="2k"),
           FLIP_MODE=SimpleNamespace(OFF=0), DEPTH_MODE=SimpleNamespace(NONE="none"),
           ERROR_CODE=SimpleNamespace(SUCCESS=0), TIME_REFERENCE=SimpleNamespace(IMAGE=0),
           VIEW=SimpleNamespace(LEFT="LEFT", RIGHT="RIGHT", SIDE_BY_SIDE="SIDE_BY_SIDE"))
    for path in FILES:
        name = path[:-3].replace("/", ".")
        spec = importlib.util.spec_from_file_location(name, droid_source / path)
        actual = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, actual)
        spec.loader.exec_module(actual)
    spec = importlib.util.spec_from_file_location("test_droid_env", ROOT / "client/envs/droid_env.py")
    env = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(env)
    return env, Camera


@pytest.mark.parametrize("robot", [0, 1])
@pytest.mark.parametrize("both_eyes", [False, True])
@pytest.mark.parametrize("task,side_resolution,fps", [("pick", "1080p", 15), ("dynamic_pick", "720p", 30)])
def test_profiles_open_requested_resolution_fps_and_retrieve_requested_eyes(
        cameras, robot, both_eyes, task, side_resolution, fps, monkeypatch):
    from droid.camera_utils.wrappers.multi_camera_wrapper import MultiCameraWrapper

    module, SDK = cameras
    profile = load_task_config(str(ROOT / f"configs/task/{task}.py"), ROOT / f"configs/robots/robot-{robot}.json")
    profile.image_size = (4, 6)
    views = dict((profile[key].rsplit("_", 1)[0], [profile[key].rsplit("_", 1)[1]])
                 for key in ("side_camera_id", "wrist_camera_id"))
    if both_eyes:
        views = {serial: ["left", "right"] for serial in views}
    process = module.process_image_for_obs

    def prepare(image, **kwargs):
        assert threading.current_thread() is not threading.main_thread()
        return process(image, **kwargs)

    monkeypatch.setattr(module, "process_image_for_obs", prepare)
    # Re-entering trajectory mode restarts capture even when the SDK keeps both cameras open.
    with patch.object(MultiCameraWrapper, "set_trajectory_mode", autospec=True,
                      side_effect=MultiCameraWrapper.set_trajectory_mode) as trajectory_mode:
        env = module.PickBlocksEnv(**profile, read_all_camera_eyes=both_eyes)
    env.get_state = lambda: (dict(cartesian_position=np.zeros(6), gripper_position=0.), {})
    try:
        trajectory_mode.assert_called_once_with(env.camera_reader)
        observations = env.get_raw_observation()
        prepared = observations["prepared_images"]
        assert set(prepared) == set(observations["image"])
        for _ in range(2):
            obs = env.transform_observation(observations)
            assert obs["exterior_image_1_left"] is prepared[profile["side_camera_id"]]
            assert obs["wrist_image_left"] is prepared[profile["wrist_camera_id"]]
    finally:
        env.close()
    assert set(observations["image"]) == {serial + "_" + eye for serial, eyes in views.items() for eye in eyes}
    assert len(SDK.opened) == 2
    for camera in SDK.opened:
        serial = str(camera.params.serial)
        assert camera.params.camera_resolution == ("720p" if serial == profile["wrist_camera_serial"] else side_resolution)
        assert camera.params.camera_fps == fps
        assert camera.params.depth_mode == "none"
        assert camera.params.enable_right_side_measure is False
        assert set(camera.retrieved) == {eye.upper() for eye in views[serial]}
        for eye in views[serial]:
            expected_pixel = {"left": 17, "right": 29}[eye]
            key = serial + "_" + eye
            bgr = [expected_pixel, expected_pixel + 1, expected_pixel + 2]
            np.testing.assert_array_equal(observations["image"][key], np.full((2, 3, 3), bgr, np.uint8))
            np.testing.assert_array_equal(prepared[key], np.full((4, 6, 3), bgr[::-1], np.uint8))
    assert all(camera.closed for camera in SDK.opened)


def test_light2_uses_explicit_calibration_and_detector_camera(cameras, tmp_path, monkeypatch):
    from client.real_utils.config import apply_robot_config
    from expo_ft.env import contract

    module, sdk = cameras
    task = load_task_config("configs/task/light2.py")
    robot = json.loads((ROOT / "configs/robots/robot-0.json").read_text())
    robot["detector_image_key"] = "29838012_left"
    robot["camera_serials"].append("29838012")
    path = tmp_path / "robot-0.json"
    path.write_text(json.dumps(robot))
    with pytest.raises(ValueError, match="robot_workspaces"):
        apply_robot_config(task, path)
    task.robot_workspaces["0"] = task.robot_workspaces.YOUR_ROBOT_ID
    resolved = apply_robot_config(task, path)
    monkeypatch.setattr(contract, "ROBOT_DIR", tmp_path)
    request = contract.environment_request(task, 0, contract.expected_camera_views([0]),
                                           env_usage="eval", video_dir="")
    contract.validate_task(resolved, request["expected_task_settings"])
    env = module.Light2Env(**resolved)
    env.get_state = lambda: (dict(cartesian_position=np.zeros(6), gripper_position=0.), {})
    try:
        assert "29838012_left" in env.get_raw_observation()["image"]
        assert env.light_detector.detector_image_key == "29838012_left"
        np.testing.assert_array_equal(env.pre_reset_joints, task.robot_workspaces["0"].pre_reset_joints)
    finally:
        env.close()
    assert len(sdk.opened) == 3 and all(camera.closed for camera in sdk.opened)
