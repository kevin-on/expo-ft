"""Native camera video ownership and bounded background encoding without robot SDKs."""
import ast
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from client.envs.utils import process_image_for_obs
from client.real_utils import async_video, vis_utils


ROBOT_PROFILE = dict(robot_server_ip="172.16.0.1", robot_server_port=4242,
                     camera_serials=["side", "wrist"], wrist_camera_serial="wrist",
                     side_camera_id="side_right", wrist_camera_id="wrist_left",
                     camera_kwargs={"hand_camera": {"resolution": "720p"}})


@pytest.fixture
def robot_env(tmp_path):
    path = Path(__file__).parents[1] / 'client/envs/droid_env.py'
    definition = next(node for node in ast.parse(path.read_text()).body
                      if isinstance(node, ast.ClassDef) and node.name == 'DroidEnv')

    class RobotEnv:
        def __init__(self, **kwargs):
            self.robot_kwargs = kwargs
            self.camera_reader = SimpleNamespace(
                set_trajectory_mode=lambda: None, disable_cameras=lambda: None,
                require_fresh=lambda after: setattr(self, 'fresh_after', after))
            self.reads = self.resets = 0
            self.raw = {'image': {'side_right': np.full((18, 34, 4), [3, 7, 11, 255], dtype=np.uint8),
                                  'wrist_left': np.full((10, 22, 4), [5, 9, 13, 255], dtype=np.uint8)},
                        'robot_state': {'cartesian_position': np.zeros(6), 'gripper_position': np.zeros(1)}}

        def reset(self, randomize):
            self.resets += 1
            self.reset_finished = time.time_ns() / 1e6

        def get_observation(self):
            self.reads += 1
            self.raw["prepared_images"] = {
                key: self.robot_kwargs["image_processor"](image)
                for key, image in self.raw["image"].items()
            }
            return self.raw

        def close(self):
            pass

    namespace = dict(RobotEnv=RobotEnv, np=np, logging=logging, time=time,
                     Path=Path, shutil=shutil, tempfile=tempfile,
                     EpisodeVideoWriter=async_video.EpisodeVideoWriter,
                     process_image_for_obs=process_image_for_obs,
                     success_detector_manual=lambda: None)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), 'exec'), namespace)
    env = namespace['DroidEnv'](**ROBOT_PROFILE, env_usage="eval", video_dir=str(tmp_path), image_size=(4, 6),
                                bounds=np.array([[-1., 1.]] * 3), auto_reset_steps=1, control_hz=10)
    env.detect = lambda _: (False, False)
    try:
        yield env
    finally:
        env.close()


def test_reset_only_clears_episode_without_camera_or_video_frame(robot_env):
    env = robot_env
    env.get_observation()
    env._steps_since_reset = 1
    env.done = env.success = True
    assert env.reset(return_observation=False) is None
    assert (env.resets, env.reads) == (1, 1)
    assert env.prev_obs is None and not env.done and not env.success
    assert env._steps_since_reset == 0
    assert not any(env._video_frames.values())
    assert env.reset_finished <= env.fresh_after <= time.time_ns() / 1e6
    obs = env.get_observation()
    assert env.reads == 2
    assert obs['exterior_image_1_left'].shape[:2] == (4, 6)
    assert env._video_frames['side'][0].shape == (18, 34, 4)
    assert env._video_frames['wrist'][0].shape == (10, 22, 4)


def test_reset_with_observation_clears_previous_result_and_keeps_fresh_frame(robot_env):
    robot_env.done, robot_env.success, robot_env.reward, robot_env.info = True, True, 1, {"old": True}
    observation = robot_env.reset()
    assert (robot_env.done, robot_env.success, robot_env.reward, robot_env.info) == (False, False, 0, {})
    assert robot_env.prev_obs is robot_env.raw
    assert observation["exterior_image_1_left"].shape[:2] == (4, 6)


def test_reset_freshness_and_camera_cleanup_without_video(robot_env):
    env = type(robot_env)(**ROBOT_PROFILE)
    try:
        env.reset(return_observation=False)
        assert env.reset_finished <= env.fresh_after <= time.time_ns() / 1e6
    finally:
        env.close()
    assert env._cameras_closed


def test_observation_uses_prepared_images_without_conversion(robot_env, monkeypatch):
    raw = robot_env.get_raw_observation()

    def convert(*args, **kwargs):
        raise AssertionError("DROID already prepared the observation images")

    monkeypatch.setitem(type(robot_env).observation_image.__globals__, "process_image_for_obs", convert)
    observation = robot_env.transform_observation(raw)
    for camera_id, key in (("side_right", "exterior_image_1_left"), ("wrist_left", "wrist_image_left")):
        assert robot_env.observation_image(raw, camera_id) is raw["prepared_images"][camera_id]
        assert observation[key] is raw["prepared_images"][camera_id]


def test_release_stops_capture_before_removing_camera(monkeypatch):
    from client.envs import zed_recorder

    events = []
    reader = SimpleNamespace(camera_dict={
        '123': SimpleNamespace(disable_camera=lambda: events.append('closed'))})

    def stop():
        assert '123' in reader.camera_dict
        events.append('stopped')

    reader.stop_background_reading = stop
    monkeypatch.setattr(zed_recorder.time, 'sleep', lambda _: None)
    assert zed_recorder.release_zed_from_reader(reader, '123_left')
    assert events == ['stopped', 'closed']
    assert not reader.camera_dict


@pytest.mark.parametrize('close_fails', [False, True])
def test_delayed_encoder_owns_native_frames_across_reset_and_close(robot_env, monkeypatch, close_fails):
    env = robot_env
    started, release = threading.Event(), threading.Event()
    saved = []

    def save(frames, directory, episode, **kwargs):
        assert kwargs['fps'] == env.control_hz
        if kwargs['prefix'] == 'side':
            started.set()
            assert release.wait(2)
        saved.append((kwargs['prefix'], episode, frames[0].copy()))

    monkeypatch.setattr(async_video, 'save_episode_video', save)
    try:
        env.get_observation()
        assert env._video_frames["side"][0] is env.raw["image"]["side_right"]
        assert env._video_frames["wrist"][0] is env.raw["image"]["wrist_left"]
        env._steps_since_reset = 1
        assert env.get_info_for_step()[0]
        assert started.wait(2)
        assert not any(env._video_frames.values())
        env.raw["image"] = {
            "side_right": np.full_like(env.raw["image"]["side_right"], 77),
            "wrist_left": np.full_like(env.raw["image"]["wrist_left"], 99),
        }
        env.reset(return_observation=False)
        env.get_observation()
        assert env._video_frames['wrist'][0][0, 0, 0] == 99
        if close_fails:
            def fail_close(*args):
                raise RuntimeError('hardware close failed')
            monkeypatch.setattr(env.camera_reader, 'disable_cameras', fail_close)
            monkeypatch.setattr(type(env).__bases__[0], 'close', fail_close)
        with ThreadPoolExecutor(1) as pool:
            closing = pool.submit(env.close)
            with pytest.raises(TimeoutError):
                closing.result(timeout=0.05)
            release.set()
            closing.result(timeout=2)
        if close_fails:
            assert not env._cameras_closed
            monkeypatch.setattr(env.camera_reader, 'disable_cameras', lambda: None)
            env.close()
            assert env._cameras_closed
    finally:
        release.set()
    assert [(view, episode) for view, episode, _ in saved] == [('side', 0), ('wrist', 0)]
    assert saved[0][2].shape == (18, 34, 3)
    assert saved[1][2].shape == (10, 22, 3)
    np.testing.assert_array_equal(saved[0][2][0, 0], [11, 7, 3])
    np.testing.assert_array_equal(saved[1][2][0, 0], [13, 9, 5])


def test_encoder_bounds_pending_episodes_and_logs_one_view_failure(monkeypatch, caplog):
    started, release = threading.Event(), threading.Event()
    saved = []

    def save(frames, directory, episode, **kwargs):
        saved.append((episode, kwargs['prefix']))
        if episode == 0:
            started.set()
            assert release.wait(2)
            raise RuntimeError('encoder failed')

    monkeypatch.setattr(async_video, 'save_episode_video', save)
    writer = async_video.EpisodeVideoWriter(fps=10)
    frame = np.zeros((10, 22, 3), dtype=np.uint8)
    try:
        writer.submit({'side': [frame.copy()]}, '/unused', 0)
        assert started.wait(2)
        with ThreadPoolExecutor(1) as pool:
            submitting = pool.submit(writer.submit, {'side': [frame.copy()], 'wrist': [frame.copy()]}, '/unused', 1)
            with pytest.raises(TimeoutError):
                submitting.result(timeout=0.05)
            assert saved == [(0, 'side')]
            release.set()
            submitting.result(timeout=2)
        writer.close()
    finally:
        release.set()
        writer.close()
    assert saved == [(0, 'side'), (1, 'side'), (1, 'wrist')]
    assert 'encoder failed' in caplog.text


def test_observation_videos_follow_control_hz(robot_env, tmp_path, monkeypatch):
    rates = []
    monkeypatch.setattr(vis_utils.imageio, "mimwrite", lambda *args, **kw: rates.append(kw["fps"]))
    env = type(robot_env)(**ROBOT_PROFILE, record_camera="wrist_left", bounds=robot_env.bounds, image_size=(4, 6),
                          video_dir=str(tmp_path), control_hz=12)
    try:
        env.get_observation()
        env.get_info_for_step(manual_override="success")
        env._video_writer.wait()
        assert rates == [12, 12, 12]
    finally:
        env.close()


def test_save_always_preserves_resolution_and_limits_encoder_threads(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(vis_utils.imageio, 'mimwrite', lambda *args, **kwargs: calls.append((args, kwargs)))
    frames = [np.zeros((18, 34, 3), dtype=np.uint8)]
    vis_utils.save_episode_video(frames, str(tmp_path), 0, prefix='side')
    vis_utils.save_episode_video(frames, str(tmp_path), 1)
    for args, kwargs in calls:
        assert kwargs['macro_block_size'] == 1
        assert kwargs['output_params'] == ['-threads', '2']
        assert args[1][0].shape == (18, 34, 3)


@pytest.mark.parametrize("both_eyes", [False, True])
def test_collection_camera_selection_preserves_online_default(robot_env, both_eyes):
    env = type(robot_env)(**ROBOT_PROFILE, read_all_camera_eyes=both_eyes)
    try:
        expected = {"side": ["left", "right"], "wrist": ["left", "right"]} if both_eyes else {
            "side": ["right"], "wrist": ["left"]}
        assert env.robot_kwargs["camera_views"] == expected
    finally:
        env.close()


@pytest.mark.parametrize("command, expected", [
    ("success", (True, True, 1.0, 0.0)),
    ("reset", (True, False, 0.0, 0.0)),
    ("keep_going", (False, False, 0.0, 1.0)),
])
def test_collection_manual_commands_do_not_read_terminal_twice(robot_env, monkeypatch, command, expected):
    env = robot_env
    env.get_raw_observation()

    def competing_reader():
        raise AssertionError("Collection already owns terminal input")

    monkeypatch.setitem(type(env).get_info_for_step.__globals__, "success_detector_manual", competing_reader)
    assert env.get_info_for_step(manual_override=command) == expected
    with pytest.raises(ValueError, match="Unknown manual"):
        env.get_info_for_step(manual_override="typo")


def test_pick_environment_forwards_collection_manual_command(robot_env, monkeypatch):
    path = Path(__file__).parents[1] / "client/envs/droid_env.py"
    definition = next(node for node in ast.parse(path.read_text()).body
                      if isinstance(node, ast.ClassDef) and node.name == "PickBlocksEnv")
    namespace = {"DroidEnv": type(robot_env)}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    env = namespace["PickBlocksEnv"].__new__(namespace["PickBlocksEnv"])
    env.__dict__.update(robot_env.__dict__)
    env._recorder = None
    env.get_raw_observation()
    env.detect = lambda _: (False, False)

    def competing_reader():
        raise AssertionError("Collection already owns terminal input")

    monkeypatch.setitem(type(robot_env).get_info_for_step.__globals__, "success_detector_manual", competing_reader)
    assert env.get_info_for_step(manual_override="success") == (True, True, 1.0, 0.0)


def test_eval_discard_waits_for_completed_encoder_then_reuses_slot(robot_env, monkeypatch):
    env = robot_env
    started, release = threading.Event(), threading.Event()
    written = []

    def save(path, frames, **kwargs):
        assert kwargs["fps"] == env.control_hz
        if Path(path).name == "side.mp4":
            started.set()
            assert release.wait(2)
        Path(path).write_bytes(b"encoded")
        written.append(Path(path).name)

    monkeypatch.setattr(vis_utils.imageio, "mimwrite", save)
    env.record_camera = "record_left"
    env.raw["image"]["record_left"] = env.raw["image"]["wrist_left"].copy()
    env.begin_episode()
    directory = Path(env.video_dir) / "episode_0001"
    env.get_observation()
    env.get_info_for_step(manual_override="success")
    assert env._ep_count == 1
    assert started.wait(2)
    env.reset(return_observation=False)
    try:
        with ThreadPoolExecutor(1) as pool:
            discarded = pool.submit(env.discard_episode, 1)
            with pytest.raises(TimeoutError):
                discarded.result(timeout=0.05)
            assert directory.exists()
            release.set()
            discarded.result(timeout=2)
    finally:
        release.set()
    assert not directory.exists()
    assert env._ep_count == 0
    assert written == ["side.mp4", "wrist.mp4", "record.mp4"]
    env.begin_episode()
    env.get_observation()
    env.get_info_for_step(manual_override="success")
    env._video_writer.wait()
    assert sorted(path.name for path in directory.iterdir()) == ["record.mp4", "side.mp4", "wrist.mp4"]


def test_eval_running_and_consecutive_completed_discards(robot_env, monkeypatch):
    env = robot_env
    monkeypatch.setattr(vis_utils.imageio, "mimwrite", lambda path, *args, **kwargs: Path(path).touch())
    for _ in range(3):
        env.begin_episode()
        env.get_observation()
        env.get_info_for_step(manual_override="success")
        env.reset(return_observation=False)
    env.discard_episode(3)
    env.discard_episode(2)
    root = Path(env.video_dir)
    assert sorted(path.name for path in root.iterdir()) == ["episode_0001"]
    assert env._ep_count == 1
    env.begin_episode()
    env.get_observation()
    assert any(env._video_frames.values())
    env.discard_episode(2)
    assert not any(env._video_frames.values())
    assert not (root / "episode_0002").exists()
    assert env._ep_count == 1
    env.reset(return_observation=False)
    env.discard_episode(1)
    assert env._ep_count == 0 and not list(root.iterdir())


def test_training_resume_discards_only_the_current_attempt(robot_env, monkeypatch):
    env = robot_env
    env.env_usage = "train"
    env._ep_count = 7
    env.verify_joint_home = lambda: {"state": "ready"}
    monkeypatch.setattr(vis_utils.imageio, "mimwrite", lambda path, *args, **kwargs: Path(path).touch())
    old = Path(env.video_dir) / "episode_0008"
    old.mkdir()
    (old / "side.mp4").write_bytes(b"old")
    env.discard_episode(8)  # Cancelled before start.
    env.start_episode()
    attempt = env._episode_dir
    assert attempt != old and attempt.name.startswith("episode_0008_")
    env.get_info_for_step(manual_override="success")  # Terminal RPC raced discard.
    env.discard_episode(8)
    assert env._ep_count == 7 and not attempt.exists()
    env.reset(return_observation=False)
    env.start_episode()
    accepted = env._episode_dir
    env.get_info_for_step(manual_override="success")
    env.reset(return_observation=False)
    env.discard_episode(9)
    with pytest.raises(ValueError, match="Cannot undo"):
        env.discard_episode(8)
    env._video_writer.wait()
    assert sorted(p.name for p in accepted.iterdir()) == ["side.mp4", "wrist.mp4"]
    assert (old / "side.mp4").read_bytes() == b"old"
    env.start_episode()
    assert env._episode_dir.name == "episode_0009"


def test_eval_never_claims_or_discards_preexisting_episode_directory(robot_env):
    env = robot_env
    directory = Path(env.video_dir) / "episode_0001"
    directory.mkdir()
    unrelated = directory / "keep.txt"
    unrelated.write_text("keep")
    env.discard_episode(1)  # start_episode may be skipped by an earlier stop.
    with pytest.raises(FileExistsError):
        env.begin_episode()
    env.discard_episode(1)
    assert unrelated.read_text() == "keep"
    assert env._ep_count == 0


def test_eval_video_apis_are_noops_without_video(robot_env):
    env = type(robot_env)(**ROBOT_PROFILE)
    try:
        env.begin_episode()
        env.discard_episode(1)
        assert env._episode_dir is None and env._ep_count == 0
    finally:
        env.close()


@pytest.mark.parametrize("closed", [False, True])
def test_eval_dedicated_recorder_starts_on_step_and_stops_before_discard(robot_env, monkeypatch, closed):
    path = Path(__file__).parents[1] / "client/envs/droid_env.py"
    definition = next(node for node in ast.parse(path.read_text()).body
                      if isinstance(node, ast.ClassDef) and node.name == "PickBlocksEnv")
    namespace = {"DroidEnv": type(robot_env)}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    env = namespace["PickBlocksEnv"].__new__(namespace["PickBlocksEnv"])
    env.__dict__.update(robot_env.__dict__)
    recorder = SimpleNamespace(_mp4_path=None,
                               _writer_closed=SimpleNamespace(wait=lambda timeout: closed),
                               close=lambda: None)
    events = []

    def start(path):
        recorder._mp4_path = str(path)
        Path(path).write_bytes(b"recording")
        events.append("start")

    def stop():
        assert Path(recorder._mp4_path).exists()
        events.append("stop")

    from client.envs.zed_recorder import ZedRecorder
    recorder.start, recorder.stop = start, stop
    recorder.stop_for_discard = lambda: ZedRecorder.stop_for_discard(recorder)
    env._recorder = recorder
    env._recording_pending = True  # Set by PickBlocksEnv._before_reset.
    monkeypatch.setattr(type(robot_env), "step", lambda self, action: action)
    env.begin_episode()
    assert events == []
    env.step(None)
    assert events == ["start"]
    assert Path(recorder._mp4_path) == Path(env.video_dir) / "episode_0001" / "record.mp4"
    if closed:
        env.discard_episode(1)
        assert not Path(recorder._mp4_path).exists()
    else:
        with pytest.raises(RuntimeError, match="did not close"):
            env.discard_episode(1)
        assert Path(recorder._mp4_path).exists()
    assert events == ["start", "stop"]


def test_zed_recorder_accepts_eval_filename_and_preserves_default(tmp_path):
    from client.envs.zed_recorder import ZedRecorder

    recorder = ZedRecorder.__new__(ZedRecorder)
    recorder.video_dir = str(tmp_path)
    recorder.start_timeout = 1
    recorder._ep_idx = 0
    recorder._record = threading.Event()
    recorder._writer_closed = threading.Event()
    recorder._first_frame = SimpleNamespace(clear=lambda: None, wait=lambda timeout: True)
    recorder._ensure_thread = lambda: None
    output = tmp_path / "episode_0001" / "record.mp4"
    output.parent.mkdir()
    recorder.start(output)
    assert recorder._mp4_path == str(output)
    recorder._record.clear()
    recorder.start()
    assert Path(recorder._mp4_path).parent == tmp_path
    assert Path(recorder._mp4_path).name.startswith("record_")
    assert Path(recorder._mp4_path).name.endswith("_ep000001.mp4")
