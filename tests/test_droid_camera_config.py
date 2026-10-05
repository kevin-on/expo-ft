"""Check the robot profiles against the pinned DROID commit with a fake ZED SDK.

Use DROID_SOURCE=/path/to/droid when client/droid is not installed. No cameras,
robot connections, network access, or modifications to that checkout are needed.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
REVISION = "8ca9d74217b02ddc129699de6f3f24f6e3b58133"
FILES = (
    "droid/camera_utils/camera_readers/zed_camera.py",
    "droid/camera_utils/wrappers/multi_camera_wrapper.py",
    "droid/robot_env.py",
)


@pytest.fixture(scope="module")
def pinned_droid(tmp_path_factory):
    source = Path(os.environ.get("DROID_SOURCE", ROOT / "client/droid"))
    if not source.is_dir():
        pytest.skip("Set DROID_SOURCE to a DROID checkout containing the pinned revision")
    target = tmp_path_factory.mktemp("droid-camera-config")
    for name in FILES:
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(subprocess.check_output(["git", "-C", str(source), "show", f"{REVISION}:{name}"]))
    return target


@pytest.fixture
def cameras(monkeypatch, pinned_droid):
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
    module("droid.misc.server_interface", ServerInterface=lambda **_: None)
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
            frame.data = np.full((2, 3, 3), {"LEFT": 17, "RIGHT": 29, "SIDE_BY_SIDE": 41}[view], np.uint8)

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
    loaded = []
    for path in FILES:
        name = path[:-3].replace("/", ".")
        spec = importlib.util.spec_from_file_location(name, pinned_droid / path)
        actual = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, actual)
        spec.loader.exec_module(actual)
        loaded.append(actual)
    return loaded[0].ZedCamera, loaded[2].RobotEnv, Camera


@pytest.mark.parametrize("robot", [0, 1])
def test_profiles_open_requested_resolution_fps_and_retrieve_only_selected_eyes(cameras, robot):
    _, RobotEnv, SDK = cameras
    profile = json.loads((ROOT / f"configs/robots/robot-{robot}.json").read_text())
    views = dict((profile[key].rsplit("_", 1)[0], [profile[key].rsplit("_", 1)[1]])
                 for key in ("side_camera_id", "wrist_camera_id"))
    env = RobotEnv(camera_kwargs=profile["camera_kwargs"], camera_views=views,
                   camera_serials=profile["camera_serials"], wrist_camera_serial=profile["wrist_camera_serial"],
                   launch_controller=False)
    observations, _ = env.read_cameras()
    assert set(observations["image"]) == {profile["side_camera_id"], profile["wrist_camera_id"]}
    assert len(SDK.opened) == 2
    for camera in SDK.opened:
        serial = str(camera.params.serial)
        assert camera.params.camera_resolution == ("720p" if serial == profile["wrist_camera_serial"] else "1080p")
        assert camera.params.camera_fps == 15
        assert camera.params.depth_mode == "none"
        assert camera.params.enable_right_side_measure is False
        assert camera.retrieved == [views[serial][0].upper()]
        expected_pixel = 17 if views[serial] == ["left"] else 29
        np.testing.assert_array_equal(observations["image"][serial + "_" + views[serial][0]], expected_pixel)
    env.camera_reader.disable_cameras()
    assert all(camera.closed for camera in SDK.opened)
