"""Fresh-joint reset guard and real loopback RPCs; all robot I/O is mocked."""
import asyncio
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from websockets.asyncio.client import connect

from client import run_client
from client.real_utils.reset_guard import check_episode_start, reset_for_episode, verify_joint_home
from expo_ft.env.env_client import EnvClient
from expo_ft.env.reset_guard import EpisodeStartCancelled


def fake_env(readings):
    robot = Mock()
    robot.get_joint_positions.side_effect = readings
    return SimpleNamespace(_robot=robot, reset_joints=np.zeros(7), reset_random=False,
        reset_joint_tolerance_rad=.1, camera_buffer={}, camera_reader=Mock(),
        reset=Mock(), get_observation=Mock(return_value={'frame': 1}), close=Mock())


class ResetGuardTests(unittest.TestCase):
    def test_threshold_is_inclusive_and_configurable(self):
        for tolerance, error in ((.1, .1), (.025, .025)):
            env = fake_env([np.full(7, error)])
            env.reset_joint_tolerance_rad = tolerance
            self.assertEqual(verify_joint_home(env)['state'], 'ready')
            env._robot.update_joints.assert_not_called()
            env.get_observation.assert_not_called()

    def test_mismatch_retries_only_joint_home_and_reads_again(self):
        env = fake_env([np.full(7, .1001), np.zeros(7)])
        result = check_episode_start(env)
        self.assertEqual(result['state'], 'recovered')
        self.assertTrue(result['retried'])
        self.assertEqual(env._robot.get_joint_positions.call_count, 2)
        call = env._robot.update_joints.call_args
        np.testing.assert_array_equal(call.args[0], env.reset_joints)
        self.assertEqual(call.kwargs, dict(velocity=False, blocking=True))
        env._robot.update_joints.assert_called_once()
        env._robot.update_gripper.assert_not_called()
        env._robot.update_pose.assert_not_called()
        env.reset.assert_not_called()
        env.get_observation.assert_not_called()

    def test_failed_retry_latches_until_explicit_reset(self):
        env = fake_env([np.full(7, .2), np.full(7, .3), np.zeros(7)])
        blocked = check_episode_start(env)
        self.assertEqual(blocked['state'], 'blocked')
        self.assertIs(check_episode_start(env), blocked)
        self.assertEqual(env._robot.get_joint_positions.call_count, 2)
        env._robot.update_joints.assert_called_once()
        self.assertEqual(reset_for_episode(env)['state'], 'ready')
        env.reset.assert_called_once_with(return_observation=False)
        self.assertTrue(env._deferred_reset_guard)

    def test_drift_after_recovery_blocks_without_another_automatic_home(self):
        env = fake_env([np.full(7, .2), np.zeros(7), np.full(7, .2)])
        self.assertEqual(check_episode_start(env)['state'], 'recovered')
        self.assertEqual(check_episode_start(env)['state'], 'blocked')
        self.assertEqual(check_episode_start(env)['state'], 'blocked')
        env._robot.update_joints.assert_called_once()
        self.assertEqual(env._robot.get_joint_positions.call_count, 3)

    def test_missing_or_invalid_telemetry_blocks_without_motion(self):
        for readings in ([RuntimeError('telemetry unavailable')], [[0] * 6], [[float('nan')] * 7]):
            env = fake_env(readings)
            self.assertEqual(check_episode_start(env)['state'], 'blocked')
            env._robot.update_joints.assert_not_called()
            env.get_observation.assert_not_called()

    def test_reset_only_never_reports_ready_after_failed_home(self):
        env = fake_env([np.full(7, .2), np.full(7, .2)])
        self.assertEqual(reset_for_episode(env)['state'], 'blocked')
        env.reset.assert_called_once_with(return_observation=False)
        env.get_observation.assert_not_called()

    def test_guard_cancellation_preserves_the_actual_rpc_connection(self):
        env = fake_env([np.full(7, .2), np.zeros(7), np.zeros(7),
                        np.full(7, .2), np.full(7, .2), np.zeros(7), np.zeros(7)])
        client = EnvClient('127.0.0.1', 0, reconnect=False)
        client._ensure_server()
        port = client._server.socket.getsockname()[1]

        async def dial():
            async with connect(f'ws://127.0.0.1:{port}') as ws:
                await run_client._handle_environment_request(ws)

        with patch.dict(run_client._env_storage, {'guarded': env}, clear=True), \
             patch.object(run_client, '_cube_snapshot_bridge', None), \
             patch.object(run_client, '_model_observation', side_effect=lambda _, obs: obs):
            thread = threading.Thread(target=lambda: asyncio.run(dial()), daemon=True)
            thread.start()
            try:
                with self.assertRaises(EpisodeStartCancelled) as caught:
                    client.start_episode('guarded')
                self.assertEqual(caught.exception.result['state'], 'recovered')
                connection = client._conn
                env.get_observation.assert_not_called()
                self.assertEqual(client.start_episode('guarded'), {'frame': 1})
                for _ in range(2):
                    with self.assertRaises(EpisodeStartCancelled) as caught:
                        client.start_episode('guarded')
                    self.assertEqual(caught.exception.result['state'], 'blocked')
                    self.assertIs(client._conn, connection)
                self.assertEqual(client.reset_only('guarded')['state'], 'ready')
                self.assertEqual(client.start_episode('guarded'), {'frame': 1})
                self.assertIs(client._conn, connection)
                env.close.assert_not_called()
                self.assertEqual(env._robot.get_joint_positions.call_count, 7)
            finally:
                client.close()
                thread.join(3)
            self.assertFalse(thread.is_alive())


if __name__ == '__main__':
    unittest.main()
