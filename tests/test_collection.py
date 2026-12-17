"""Collection lifecycle, physical recordings and storage failures without hardware."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import importlib
import json
import os
from pathlib import Path
import pty
import select
import sys
import termios
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
from ml_collections import ConfigDict
import numpy as np
import pytest
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def collect():
    # The serializer is hardware-free; use the actual installed DROID checkout.
    source = Path(os.environ.get("DROID_SOURCE", ROOT / "client/droid"))
    if not source.is_dir():
        pytest.skip("Set DROID_SOURCE to the DROID checkout used by the client")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(source))
        yield importlib.import_module("client.collect_data")


def hardware():
    env, controller = Mock(), Mock()
    env.control_hz = 1e6
    env.side_camera_id = "side_right"
    env.wrist_camera_id = "wrist_left"
    env.get_raw_observation.side_effect = lambda: {
        "timestamp": {}, "robot_state": {"cartesian_position": [0.4, -0.1, 0.25, 2.8, 0.3, 0.7]},
    }
    controller.get_info.return_value = {"movement_enabled": True}
    controller.forward.return_value = (np.array([.2, .1, -.1, .8, -.6, .4, 1.]), {})
    env.step.side_effect = lambda action: {"executed_action": action.copy()}
    return env, controller


def test_recording_starts_with_opening_step_and_keeps_executed_vertical_action(collect, monkeypatch, tmp_path):
    env, controller = hardware()
    env.get_info_for_step.side_effect = [(False, False, 0, 1)] * 2 + [(True, True, 1, 0)]
    controller.forward.return_value[1]["executed_action"] = np.full(7, 99.)
    recorder = Mock()
    monkeypatch.setattr(collect, "CollectionRecorder", Mock(return_value=recorder))
    result = collect.collect_trajectory(env, controller, tmp_path, keep_vertical=True)
    assert result["success"]
    env.reset.assert_called_once_with()
    assert env.step.call_count == recorder.submit.call_count == 2
    target = collect.vertical_orientation([2.8, .3, .7])
    expected = collect.vertical_velocity_action(controller.forward.return_value[0], [2.8, .3, .7], target)
    for step, row in zip(env.step.call_args_list, recorder.submit.call_args_list):
        np.testing.assert_allclose(step.args[0], expected)
        np.testing.assert_allclose(row.args[1]["executed_action"], expected)
    metadata = recorder.close.call_args.args[0]
    assert metadata["recorded_steps"] == 2
    assert metadata["recorded_duration_s"] > 0
    assert metadata["recorded_fps"] == pytest.approx(1 / metadata["recorded_duration_s"])
    assert metadata["keep_vertical"] and metadata["image_keys_are_physical"]
    assert metadata["side_camera_id"] == "side_right"


def test_discard_closes_before_delete_and_only_successful_retry_counts(collect, monkeypatch, tmp_path):
    env, controller = hardware()
    env.get_info_for_step.side_effect = [(False, False, 0, 1)] * 2 + [(True, True, 1, 0)]
    keys = Mock()
    keys.poll.side_effect = [None, None, "discard", None, None, None, None]
    attempts, events = [], []

    class Recorder:
        def __init__(self, env, episode_dir, *_args, **_kwargs):
            self.path = Path(episode_dir) / "traj.hdf5"
            attempts.append(self.path.parent)
            self.path.write_bytes(b"partial hdf5")
            self.mp4 = self.path.parent / "recordings/MP4/wrist.mp4"
            self.mp4.parent.mkdir(parents=True)
            self.mp4.write_bytes(b"partial mp4")

        def check(self):
            pass

        def submit(self, obs, action):
            events.append("submit")

        def close(self, metadata):
            assert self.path.exists() and self.mp4.exists()
            events.append("closed")

    keep = tmp_path / "success/0/keep.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("existing data")
    remove = collect.shutil.rmtree

    def remove_closed(path):
        assert events[-1] == "closed"
        events.append("removed")
        remove(path)

    monkeypatch.setattr(collect, "CollectionRecorder", Recorder)
    monkeypatch.setattr(collect.shutil, "rmtree", remove_closed)
    collect.run_collection(env, controller, tmp_path, keys=keys, num_episodes=1)
    assert events == ["submit", "closed", "removed", "submit", "closed"]
    assert env.reset.call_count == controller.reset_state.call_count == keys.clear.call_count == 2
    assert len(set(attempts)) == 2
    assert keep.read_text() == "existing data"
    assert not list((tmp_path / "tmp").iterdir())
    assert (tmp_path / "success/1/traj.hdf5").exists()
    assert not (tmp_path / "success/1/images").exists()
    for call in env.get_info_for_step.call_args_list:
        assert call.kwargs == {"manual_override": "keep_going"}


def test_discard_during_camera_read_precedes_success_and_action(collect):
    env, controller = hardware()
    keys = Mock()
    keys.poll.side_effect = [None, "discard"]
    assert collect.collect_trajectory(env, controller, keys=keys)["discarded"]
    env.get_info_for_step.assert_not_called()
    env.step.assert_not_called()
    controller.forward.assert_not_called()


def test_detector_mode_continues_on_done_and_resets_only_after_discard(collect, monkeypatch, tmp_path):
    env, controller = hardware()
    env.get_info_for_step.return_value = (True, True, 1, 0)
    keys = Mock()
    keys.poll.side_effect = [None, None, None, None, "discard", KeyboardInterrupt]
    recorder = Mock()
    monkeypatch.setattr(collect, "CollectionRecorder", recorder)
    with pytest.raises(KeyboardInterrupt):
        collect.run_collection(env, controller, tmp_path, keys=keys, test_detector=True)
    assert env.get_info_for_step.call_count == 2
    assert env.reset.call_count == 2
    env.step.assert_not_called()
    recorder.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_keys_need_no_enter_ignore_escape_sequences_and_restore_terminal(collect, monkeypatch):
    master, slave = pty.openpty()
    before = termios.tcgetattr(slave)
    handle = os.dup(slave)
    monkeypatch.setattr(collect.os, "open", lambda *_args: handle)
    try:
        with collect.CollectionKeys() as keys:
            assert not termios.tcgetattr(slave)[3] & termios.ICANON
            for payload, expected in [(b"\x1b[", None), (b"D", None), (b"\x1bO", None),
                                      (b"D", None), (b"1D", "discard"), (b"1", "success"),
                                      (b"2", "discard"), (b"\n3", None)]:
                os.write(master, payload)
                assert select.select([keys.fd], [], [], .5)[0]
                assert keys.poll() == expected
            os.write(master, b"D")
            assert select.select([keys.fd], [], [], .5)[0]
            keys.clear()
            assert keys.poll() is None
        restored = termios.tcgetattr(slave)
        # macOS may mark restored input pending for reprocessing.
        restored[3] &= ~getattr(termios, "PENDIN", 0)
        before[3] &= ~getattr(termios, "PENDIN", 0)
        assert restored == before
    finally:
        os.close(master)
        os.close(slave)


@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("selected_eye", ["left", "right"])
def test_physical_eye_keys_and_rgb_preserve_unmirrored_state(collect, selected_eye, stereo):
    env = SimpleNamespace(side_camera_id=f"side_{selected_eye}", wrist_camera_id=f"wrist_{selected_eye}",
                          image_size=None)
    images = {f"{camera}_{eye}": np.full((2, 4, 3), [v, v+1, v+2], np.uint8)
              for camera, eye, v in [("side", "left", 10), ("side", "right", 20),
                                    ("wrist", "left", 30), ("wrist", "right", 40)]}
    physical_state = np.arange(6, dtype=float)
    env.observation_image = lambda raw, key: raw["image"][key][..., ::-1]
    env.transform_observation = lambda raw: {
        "exterior_image_1_left": raw["image"][env.side_camera_id][..., ::-1],
        "exterior_image_2_left": raw["image"][env.side_camera_id][..., ::-1],
        "wrist_image_left": raw["image"][env.wrist_camera_id][..., ::-1],
        "cartesian_position": physical_state,
    }
    saved = collect.collection_observation(env, {"image": images}, stereo)
    for camera, prefix in [("side", "exterior_image_1"), ("wrist", "wrist_image")]:
        for eye in ("left", "right"):
            key = f"{prefix}_{eye}"
            if stereo or eye == selected_eye:
                np.testing.assert_array_equal(saved[key], images[f"{camera}_{eye}"][..., ::-1])
            else:
                assert key not in saved
    alias_eye = "left" if stereo else selected_eye
    np.testing.assert_array_equal(saved["exterior_image_2_left"], saved[f"exterior_image_1_{alias_eye}"])
    np.testing.assert_array_equal(saved["cartesian_position"], physical_state)


def test_bounded_worker_freezes_and_orders_rows_and_omits_duplicate_video(collect, monkeypatch, tmp_path):
    started, release, submitting = Event(), Event(), Event()
    threads, videos = [], {}

    def transform(_env, obs, _stereo):
        threads.append(get_ident())
        started.set()
        assert release.wait(3)
        return {"wrist_image_left": obs["image"], "exterior_image_1_left": obs["image"],
                "exterior_image_2_left": obs["image"], "cartesian_position": obs["state"]}

    def video(path, **kwargs):
        assert kwargs["fps"] == 10
        assert kwargs["output_params"][-2:] == ["-threads", "2"]
        videos[Path(path).name] = Mock()
        return videos[Path(path).name]

    monkeypatch.setattr(collect, "collection_observation", transform)
    monkeypatch.setattr(collect.imageio, "get_writer", video)
    recorder = collect.CollectionRecorder(SimpleNamespace(control_hz=10), tmp_path, True, (4, 2), max_pending=2)
    obs = {"image": np.zeros((2, 4, 3), np.uint8), "state": np.zeros(6)}
    action = {"executed_action": np.zeros(7)}
    try:
        recorder.submit(obs, action)
        assert started.wait(1)
        for value in (1, 2):
            obs["image"] = np.full_like(obs["image"], value)
            obs["state"][:] = value
            action["executed_action"][:] = value
            if value == 1:
                recorder.submit(obs, action)
        def submit_third():
            submitting.set()
            recorder.submit(obs, action)
        with ThreadPoolExecutor(1) as producer:
            future = producer.submit(submit_third)
            try:
                assert submitting.wait(1)
                assert not future.done()
                assert len(recorder.pending) == 2
            finally:
                release.set()
            future.result(timeout=2)
        obs["image"] = np.full_like(obs["image"], 99)
        action["executed_action"][:] = 99
    finally:
        release.set()
        recorder.close({"recorded_steps": 3})
    with h5py.File(tmp_path / "traj.hdf5") as file:
        for key in ("wrist_image_left", "exterior_image_1_left", "exterior_image_2_left"):
            np.testing.assert_array_equal(file[f"saved_observation/{key}"][:, 0, 0, 0], [0, 1, 2])
        np.testing.assert_array_equal(file["saved_observation/cartesian_position"][:, 0], [0, 1, 2])
        np.testing.assert_array_equal(file["action/executed_action"][:, 0], [0, 1, 2])
        assert file.attrs["recorded_steps"] == 3
    assert len(set(threads)) == 1 and threads[0] != get_ident()
    assert set(videos) == {"wrist_image_left.mp4", "exterior_image_1_left.mp4"}
    for writer in videos.values():
        assert writer.append_data.call_count == 3
        writer.close.assert_called_once()


def test_storage_failure_reaches_control_thread_and_closes_files(collect, monkeypatch, tmp_path):
    file, video = Mock(), Mock()
    file.attrs = {}
    monkeypatch.setattr(collect, "collection_observation", lambda *_: {"wrist_image_left": np.zeros((2, 4, 3), np.uint8)})
    monkeypatch.setattr(collect.h5py, "File", Mock(return_value=file))
    monkeypatch.setattr(collect.imageio, "get_writer", Mock(return_value=video))
    monkeypatch.setattr(collect, "write_dict_to_hdf5", Mock(side_effect=OSError("disk full")))
    recorder = collect.CollectionRecorder(SimpleNamespace(control_hz=10), tmp_path, True, (4, 2))
    recorder.submit({}, {})
    with pytest.raises(OSError, match="disk full"):
        recorder.pending[0].result(timeout=1)
    with pytest.raises(OSError, match="disk full"):
        recorder.check()
    with pytest.raises(OSError, match="disk full"):
        recorder.close({})
    file.close.assert_called_once()
    video.close.assert_called_once()


def test_next_action_does_not_wait_for_image_transform(collect, monkeypatch, tmp_path):
    second_action = Event()
    env, controller = hardware()
    env.get_info_for_step.side_effect = [(False, False, 0, 1)] * 2 + [(True, True, 1, 0)]
    def step(action):
        if env.step.call_count == 2:
            second_action.set()
        return {"executed_action": action.copy()}
    def transform(*_args):
        assert second_action.wait(1)
        return {"cartesian_position": np.zeros(6)}
    env.step.side_effect = step
    monkeypatch.setattr(collect, "collection_observation", transform)
    assert collect.collect_trajectory(env, controller, tmp_path)["success"]
    with h5py.File(tmp_path / "traj.hdf5") as file:
        assert file["action/executed_action"].shape == (2, 7)


@pytest.mark.parametrize("current", [[2.8, .3, .7], [-3.13, -.2, -3.1], [np.pi, 0, .4]])
def test_vertical_feedback_limits_rotation_and_preserves_translation_gripper(current):
    from client.real_utils.vertical_control import (
        DROID_MAX_ROT_DELTA, VERTICAL_ROT_STEP, vertical_orientation, vertical_velocity_action,
    )
    action = np.array([.2, -.3, .1, .7, -.6, .2, -1.])
    target = vertical_orientation(current)
    corrected = vertical_velocity_action(action, current, target)
    np.testing.assert_array_equal(corrected[[0, 1, 2, 6]], action[[0, 1, 2, 6]])
    delta = Rotation.from_euler("xyz", corrected[3:6] * DROID_MAX_ROT_DELTA)
    assert delta.magnitude() <= VERTICAL_ROT_STEP + 1e-12
    before = Rotation.from_euler("xyz", target) * Rotation.from_euler("xyz", current).inv()
    after = Rotation.from_euler("xyz", target) * (delta * Rotation.from_euler("xyz", current)).inv()
    assert after.magnitude() <= before.magnitude() + 1e-12


@pytest.mark.parametrize("stereo", [False, True])
def test_main_applies_profile_devices_and_preserves_camera_options(collect, monkeypatch, tmp_path, stereo):
    env, controller = hardware()
    factory = Mock(return_value=env)
    bounds = [[.3, .5], [-.2, .2], [.1, .4]]
    task = ConfigDict(dict(env=factory, record_fps=30,
                           robot_workspaces={"1": dict(bounds=bounds, reset_joints=[.2] * 7)},
                           collect_max_lin_vel=.5, collect_max_rot_vel=.1,
                           action_space="joint_velocity", gripper_action_space="position"))
    profile = tmp_path / "robot.json"
    profile.write_text(json.dumps(dict(
        robot_id=1, camera_serials=["12", "34"], wrist_camera_serial="34",
        side_camera_id="12_right", wrist_camera_id="34_left",
        robot_server_ip="172.16.0.1", robot_server_port=4243,
        spacemouse_device_path="/dev/hidraw4", spacemouse_model="SpaceMouse Wireless",
        record_camera="90000000",
    )))
    policy = Mock(return_value=controller)
    monkeypatch.setattr("client.real_utils.spacemouse.SpaceMousePolicy", policy)
    monkeypatch.setattr(collect, "check_cameras", lambda kwargs: None)
    keys = Mock()
    monkeypatch.setattr(collect, "CollectionKeys", lambda: nullcontext(keys))
    run = Mock()
    monkeypatch.setattr(collect, "run_collection", run)
    monkeypatch.setattr(collect, "FLAGS", SimpleNamespace(
        video_encoder_threads=2, video_save_width=320, video_save_height=180,
        task_config=task, robot_config=str(profile), save_root=str(tmp_path),
        save_right_images=stereo, num_episodes=1, test_detector=False, keep_vertical=True,
    ))
    collect.main(None)
    kwargs = factory.call_args.kwargs
    assert kwargs["robot_server_ip"] == "172.16.0.1"
    assert kwargs["robot_server_port"] == 4243
    assert "launch_controller" not in kwargs
    assert kwargs["read_all_camera_eyes"] is stereo
    assert kwargs["video_dir"] == str(tmp_path / "recordings")
    assert kwargs["release_unused_cameras"] is False
    assert "camera_buffer" not in kwargs
    assert kwargs["action_space"] == "cartesian_velocity"
    assert kwargs["gripper_action_space"] == "velocity"
    np.testing.assert_array_equal(kwargs["bounds"], bounds)
    np.testing.assert_array_equal(kwargs["reset_joints"], [.2] * 7)
    assert "robot_workspaces" not in kwargs
    policy.assert_called_once_with(max_lin_vel=.5, max_rot_vel=.1,
                                   device_number=0, device_path="/dev/hidraw4", device_model="SpaceMouse Wireless")
    assert env.ignore_auto_reset is True
    assert run.call_args.kwargs["keep_vertical"] is True
    assert run.call_args.kwargs["save_right_images"] is stereo
    env.close.assert_called_once()
