"""Deferred attempt ownership over loopback RPC; no devices or encoders opened."""
import asyncio
from contextlib import redirect_stdout
import io
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from websockets.asyncio.client import connect

from client import run_client
from client.envs.droid_env import DroidEnv
from expo_ft.env.env_client import EnvClient, EnvClientWrapper
from expo_ft.env.reset_guard import EpisodeStartCancelled


def environment():
    env = object.__new__(DroidEnv)
    env.reset_joint_tolerance_rad = .1
    env.reset_random = False
    env.reset_joints = np.zeros(7)
    env.camera_buffer = {}
    env._robot = Mock()
    env._robot.get_joint_positions.return_value = np.zeros(7)
    env._active_episode = False
    env._active_episode_video = None
    env._last_episode_video = None
    env._video_frames = dict(side=[], wrist=[], record=[])
    env._ep_count = 3
    env.video_dir = None
    env.get_observation = Mock(return_value={'frame': 1})
    env.close = Mock()
    env._before_reset = Mock()
    return env


class ActiveDiscardTests(unittest.TestCase):
    def test_normal_reset_ends_active_ownership_but_preserves_completed_undo(self):
        env = environment()
        env.begin_episode()
        video = (None, ['previous.mp4'])
        env._last_episode_video = env._active_episode_video = video
        with patch('droid.robot_env.RobotEnv.reset'), redirect_stdout(io.StringIO()):
            env.reset(return_observation=False)
        self.assertFalse(env.discard_episode())
        self.assertIs(env._last_episode_video, video)
        self.assertEqual(env._ep_count, 3)
        env.begin_episode()
        self.assertTrue(env.discard_episode())
        self.assertIs(env._last_episode_video, video)
        self.assertEqual(env._ep_count, 3)
        env._robot.update_joints.assert_not_called()
        env._robot.update_gripper.assert_not_called()

    def test_rpc_marks_only_guarded_start_and_discards_without_motion_or_connection_loss(self):
        env = environment()
        env._robot.get_joint_positions.side_effect = [np.full(7, .2), np.zeros(7), np.zeros(7)]
        client = EnvClient('127.0.0.1', 0, reconnect=False)
        client._ensure_server()
        port = client._server.socket.getsockname()[1]

        async def dial():
            async with connect(f'ws://127.0.0.1:{port}') as ws:
                await run_client._handle_environment_request(ws)

        with patch.dict(run_client._env_storage, {'episode': env}, clear=True), \
             patch.object(run_client, '_cube_snapshot_bridge', None), \
             patch.object(run_client, '_model_observation', side_effect=lambda _, obs: obs):
            thread = threading.Thread(target=lambda: asyncio.run(dial()), daemon=True)
            thread.start()
            try:
                with self.assertRaises(EpisodeStartCancelled):
                    client.start_episode('episode')
                self.assertFalse(env._active_episode)
                env.get_observation.assert_not_called()
                self.assertFalse(client.discard_episode('episode'))
                self.assertEqual(client.start_episode('episode'), {'frame': 1})
                self.assertTrue(env._active_episode)
                connection = client._conn
                env._robot.reset_mock()
                env._video_frames['side'].append(object())
                env.done, env.success = True, True
                client._last_info = (True, True, 1., 0.)
                self.assertTrue(client.discard_episode('episode'))
                self.assertFalse(client.discard_episode('episode'))
                self.assertIsNone(client._last_info)
                self.assertIs(client._conn, connection)
                self.assertEqual(env._video_frames, dict(side=[], wrist=[], record=[]))
                self.assertFalse(env.done or env.success or env._active_episode)
                self.assertFalse(env._robot.method_calls)
                env._before_reset.assert_not_called()
                env.close.assert_not_called()
            finally:
                client.close()
                thread.join(3)
            self.assertFalse(thread.is_alive())

    def test_wrapper_requires_connected_deferred_environment(self):
        env = object.__new__(EnvClientWrapper)
        env.client = Mock()
        env.client.discard_episode.return_value = True
        env.recover, env.env_id = False, 'episode'
        self.assertTrue(env.discard_episode())
        env.client.discard_episode.assert_called_once_with('episode')
        for recover, env_id in ((True, 'episode'), (False, None)):
            env.recover, env.env_id = recover, env_id
            with self.assertRaises(ValueError): env.discard_episode()


if __name__ == '__main__':
    unittest.main()
