"""Native camera video ownership and bounded background encoding without robot SDKs."""
import ast
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from client.envs.utils import process_image_for_obs
from client.real_utils import async_video, vis_utils


@pytest.fixture
def robot_env(tmp_path):
    path = Path(__file__).parents[1] / 'client/envs/droid_env.py'
    definition = next(node for node in ast.parse(path.read_text()).body
                      if isinstance(node, ast.ClassDef) and node.name == 'DroidEnv')

    class RobotEnv:
        def __init__(self, **kwargs):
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
            return self.raw

        def close(self):
            pass

    namespace = dict(RobotEnv=RobotEnv, np=np, cv2=cv2, logging=logging, time=time,
                     EpisodeVideoWriter=async_video.EpisodeVideoWriter,
                     process_image_for_obs=process_image_for_obs,
                     success_detector_manual=lambda: None,
                     raw_frame_from_raw_obs=vis_utils.raw_frame_from_raw_obs,
                     save_episode_video_to_disk=vis_utils.save_episode_video)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), 'exec'), namespace)
    env = namespace['DroidEnv'](camera_serials=['side', 'wrist'], side_camera_id='side_right',
                                wrist_camera_id='wrist_left', video_dir=str(tmp_path), image_size=(4, 6),
                                bounds=np.array([[-1., 1.]] * 3), auto_reset_steps=1)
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


def test_reset_freshness_and_camera_cleanup_need_no_robot_profile(robot_env):
    env = type(robot_env)()
    try:
        env.reset(return_observation=False)
        assert env.reset_finished <= env.fresh_after <= time.time_ns() / 1e6
    finally:
        env.close()
    assert env._cameras_closed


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
        if kwargs['prefix'] == 'side':
            started.set()
            assert release.wait(2)
        saved.append((kwargs['prefix'], episode, frames[0].copy()))

    monkeypatch.setattr(async_video, 'save_episode_video', save)
    try:
        env.get_observation()
        env._steps_since_reset = 1
        assert env.get_info_for_step()[0]
        assert started.wait(2)
        assert not any(env._video_frames.values())
        env.raw['image']['side_right'][:] = 77
        env.raw['image']['wrist_left'][:] = 99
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
    writer = async_video.EpisodeVideoWriter()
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
