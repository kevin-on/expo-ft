"""Exercise real DROID/EXPO observation code with mocked robot and camera I/O."""
from contextlib import ExitStack
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from droid.robot_env import RobotEnv

from client.envs.droid_env import DroidEnv, _prepare_video_frame


class CameraObservationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.rpc = self.stack.enter_context(patch('droid.robot_env.ServerInterface'))
        self.camera = self.stack.enter_context(patch('droid.robot_env.MultiCameraWrapper'))
        self.stack.enter_context(patch('droid.robot_env.load_calibration_info', return_value={}))
        self.reader = self.camera.return_value
        self.reader.camera_dict = {}
        self.reader.read_cameras.return_value = ({}, {})
        self.rpc.return_value.get_robot_state.return_value = (
            {'cartesian_position': np.zeros(6), 'gripper_position': 0.5}, {})
        self.config = dict(camera_serials=['side', 'wrist'], wrist_camera_serial='wrist',
                           side_camera_id='side_left', wrist_camera_id='wrist_left',
                           image_size=(180, 320), language_instruction='test',
                           control_hz=12.5)

    def test_async_video_defers_preparation_and_preserves_frames_across_episodes(self):
        preparing, release = threading.Event(), threading.Event()
        saved = {}
        def prepare(prefix, frame):
            preparing.set()
            if not release.wait(2): raise RuntimeError('test preparation blocked')
            return _prepare_video_frame(prefix, frame)
        def save(frames, directory, episode, *, prefix, fps, encoder_threads=2):
            self.assertEqual(fps, self.config['control_hz'])
            saved[(episode, prefix)] = [frame.copy() for frame in frames]
        with patch('client.envs.droid_env._prepare_video_frame', side_effect=prepare), \
             patch('client.envs.droid_env.save_episode_video_to_disk', side_effect=save):
            env = DroidEnv(**self.config, async_video=True, video_dir='unused', record_camera='side_left')
        expected = {'side': [], 'wrist': [], 'record': []}
        try:
            for value in (17, 83):
                side = np.full((9, 16, 3), value, np.uint8)
                wrist = np.full((6, 10, 3), value + 1, np.uint8)
                raw = {'image': {'side_left': side, 'wrist_left': wrist, 'unused_right': side}}
                self.reader.read_cameras.return_value = (raw, {})
                expected['side'].append(side.copy())
                expected['wrist'].append(wrist.copy())
                expected['record'].append(_prepare_video_frame('record', side))
                obs = env.get_observation()
                self.assertNotIn('observation_timing', obs)
                self.assertIs(env._video_frames['side'][-1], side)
                self.assertIs(env._video_frames['wrist'][-1], wrist)
                self.assertEqual(set(env._video_frames), {'side', 'wrist', 'record'})
            self.assertFalse(preparing.is_set(), 'Preparation ran in observation control loop')
            # Use the real done handler, with only detector/bounds mocked.
            env.reached_boundary = lambda _: False
            env.detect = lambda _: (True, False)
            with patch('client.envs.droid_env.success_detector_manual', return_value=None):
                result = env.get_info_for_step()
            self.assertTrue(result[0])
            self.assertTrue(preparing.wait(1))
            self.assertEqual(saved, {})
            self.assertEqual(env._video_frames, {'side': [], 'wrist': [], 'record': []})
            # A following episode replaces its buffers without changing queued frames.
            self.reader.read_cameras.return_value = (
                {'image': {'side_left': np.zeros((9,16,3),np.uint8),
                           'wrist_left': np.zeros((9,16,3),np.uint8)}}, {})
            env.get_observation()
        finally:
            release.set()
            env.close()
        for prefix in expected:
            self.assertEqual(len(saved[(0, prefix)]), 2)
            for actual, reference in zip(saved[(0, prefix)], expected[prefix]):
                np.testing.assert_array_equal(actual, reference)

    def test_synchronous_video_saves_views_at_native_sizes(self):
        side = np.full((12, 20, 3), (10, 20, 30), np.uint8)
        wrist = np.full((6, 10, 3), (40, 50, 60), np.uint8)
        self.reader.read_cameras.return_value = (
            {'image': {'side_left': side, 'wrist_left': wrist}}, {})
        env = DroidEnv(**self.config, video_dir='unused')
        try:
            env.get_observation()
            env.reached_boundary = lambda _: False
            with patch('client.envs.droid_env.save_episode_video_to_disk') as save:
                env.get_info_for_step(manual_override='success')
            self.assertEqual([c.kwargs['prefix'] for c in save.call_args_list], ['side', 'wrist'])
            for call, original in zip(save.call_args_list, (side, wrist)):
                self.assertEqual(call.args[2], 0)
                self.assertEqual(call.kwargs['fps'], self.config['control_hz'])
                np.testing.assert_array_equal(call.args[0][0], original[:, :, ::-1])
        finally:
            env.close()

    def test_observation_timing_keeps_images_and_uses_current_camera_timestamps(self):
        side = np.full((9, 16, 3), 73, np.uint8)
        self.reader.read_cameras.return_value = (
            {'image': {'side_left': side, 'wrist_left': side}},
            {'side_read_start': 100, 'side_read_end': 112,
             'wrist_read_start': 102, 'wrist_read_end': 115})
        env = DroidEnv(**self.config)
        obs = env.get_observation()
        np.testing.assert_array_equal(obs['exterior_image_1_left'], np.full((180, 320, 3), 73, np.uint8))
        self.assertNotIn('observation_timing', obs)
        timing = env.observation_timing
        self.assertEqual(timing['side_grab_ms'], 12)
        self.assertEqual(timing['wrist_grab_ms'], 13)
        self.assertGreaterEqual(timing['raw_observation_ms'], timing['robot_state_ms'] + timing['cameras_ms'])
        self.assertAlmostEqual(timing['total_ms'], sum(timing[k] for k in
            ('raw_observation_ms', 'video_frame_ms', 'transform_ms')))
        self.reader.read_cameras.return_value = ({'image': {'side_left': side, 'wrist_left': side}}, {})
        env.get_observation()
        self.assertNotIn('side_grab_ms', env.observation_timing)
        env.close()

    def test_robot_configs_preserve_selected_frames_and_client_connection(self):
        side = np.full((360, 640, 3), 73, np.uint8)
        wrist = np.full((180, 320, 3), 91, np.uint8)
        root = Path(__file__).resolve().parents[2]
        for robot in (0, 1):
            with self.subTest(robot=robot):
                config = json.loads((root / f'configs/robots/robot-{robot}.json').read_text())
                # Exercise the synchronous observation path with the actual camera mapping.
                config['camera_buffer'] = {'enabled': False}
                self.camera.reset_mock()
                self.rpc.reset_mock()
                self.reader.read_cameras.return_value = ({'image': {
                    config['side_camera_id']: side, config['wrist_camera_id']: wrist}}, {})
                with patch('droid.robot_env.RobotEnv.__init__', autospec=True,
                           side_effect=RobotEnv.__init__) as initialize:
                    env = DroidEnv(**config, image_size=(180, 320))
                try:
                    self.assertTrue({'robot_ip', 'robot_port', 'gripper_port', 'gripper_device', 'launch_controller'}
                                    .isdisjoint(initialize.call_args.kwargs))
                    views = {}
                    for camera_id in (config['side_camera_id'], config['wrist_camera_id']):
                        serial, eye = camera_id.rsplit('_', 1)
                        views.setdefault(serial, []).append(eye)
                    self.camera.assert_called_once_with(config['camera_kwargs'],
                        config['camera_serials'], config['wrist_camera_serial'], camera_views=views)
                    self.rpc.assert_called_once_with(ip_address=config['robot_server_ip'],
                        port=config['robot_server_port'], launch=False)
                    raw = env.get_raw_observation()
                    self.assertIs(raw['image'][config['side_camera_id']], side)
                    self.assertIs(raw['image'][config['wrist_camera_id']], wrist)
                    obs = env.transform_observation(raw)
                    np.testing.assert_array_equal(obs['exterior_image_1_left'],
                        np.full((180, 320, 3), 73, np.uint8))
                    np.testing.assert_array_equal(obs['wrist_image_left'], wrist)
                    self.assertEqual(_prepare_video_frame('side', side).shape, side.shape)
                    self.assertEqual(_prepare_video_frame('wrist', wrist).shape, wrist.shape)
                finally:
                    env.close()

    def test_extra_view_stays_in_raw_observation_only(self):
        frames = {key: np.full((180, 320, 3), value, np.uint8)
                  for key, value in [('side_left', 30), ('side_right', 63), ('wrist_left', 90)]}
        self.reader.read_cameras.return_value = ({'image': frames}, {})
        env = DroidEnv(**self.config, extra_camera_views=('side_left', 'side_right'))
        self.addCleanup(env.close)
        self.assertEqual(self.camera.call_args.kwargs['camera_views'],
                         {'side': ['left', 'right'], 'wrist': ['left']})
        obs = env.get_observation()
        self.assertIs(env.prev_obs['image']['side_right'], frames['side_right'])
        self.assertNotIn('side_right', obs)
        for key in ('exterior_image_1_left', 'exterior_image_2_left'):
            np.testing.assert_array_equal(obs[key], frames['side_left'])
        np.testing.assert_array_equal(obs['wrist_image_left'], frames['wrist_left'])

    def test_missing_camera_frame_fails(self):
        env = DroidEnv(**self.config)
        self.reader.read_cameras.return_value = (
            {'image': {'side_left': np.ones((180, 320, 3), np.uint8)}}, {})
        try:
            with self.assertRaises(KeyError):
                env.get_observation()
        finally:
            env.close()

    def test_real_camera_startup_failure_is_not_swallowed(self):
        self.camera.side_effect = ValueError('Requested ZED cameras not found: side')
        with self.assertRaisesRegex(ValueError, 'side'):
            DroidEnv(**self.config)

    def test_raw_observation_preserves_real_views(self):
        side = np.full((180, 320, 3), 30, np.uint8)
        wrist = np.full((180, 320, 3), 90, np.uint8)
        self.reader.read_cameras.return_value = ({'image': {'side_left': side, 'wrist_left': wrist}}, {})
        env = DroidEnv(**self.config)
        self.camera.assert_called_once_with({}, ['side', 'wrist'], 'wrist', camera_views={'side':['left'], 'wrist':['left']})
        raw = env.get_raw_observation()
        self.assertIs(raw['image']['side_left'], side)
        self.assertIs(raw['image']['wrist_left'], wrist)


if __name__ == '__main__':
    unittest.main()
