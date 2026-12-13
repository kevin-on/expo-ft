"""Exercise task/profile composition and recorder ownership without devices."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from client.envs.zed_recorder import normalize_zed_serial, release_zed_from_reader
from client.real_utils.config import load_task_config

ROOT = Path(__file__).resolve().parents[1]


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


def test_dedicated_hq_recording_remains_available(pick_environment):
    environment, events = pick_environment
    env = environment(record_camera="90000000", side_camera_id="29838012_left",
                      wrist_camera_id="12841040_right", video_dir="unused",
                      record_resolution=(1280, 720), record_fps=30)
    try:
        assert events == ["hardware initialized", ("recorder", "90000000", (1280, 720), 30)]
        assert set(env.camera_reader.camera_dict) == {"29838012", "12841040"}
    finally:
        env.close()
