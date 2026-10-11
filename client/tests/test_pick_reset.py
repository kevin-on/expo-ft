"""Success-drop lifecycle using real env methods and fake robot/camera I/O."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from client.envs import droid_env
from client.real_utils.reset_guard import reset_for_episode
from configs.task import dynamic_pick, pick


ROOT = Path(__file__).resolve().parents[2]


class PickResetTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.stack.enter_context(patch.object(droid_env.time, 'sleep'))
        self.rpc = Mock()
        self.pose = np.array([.46, -.14, .28, 3., .1, -.2])
        self.rpc.get_ee_pose.return_value = self.pose
        self.joints = np.arange(7, dtype=float) / 10
        self.rpc.get_joint_positions.return_value = self.joints.copy()

        def initialize(env, **kwargs):
            env._robot = self.rpc
            env.reset_joints = np.asarray(kwargs['reset_joints'])
            env.blank_camera_serials = ()
            env.camera_reader = Mock()

        self.initialize = self.stack.enter_context(
            patch.object(droid_env.RobotEnv, '__init__', autospec=True, side_effect=initialize))
        self.lift = self.stack.enter_context(patch.object(droid_env.RobotEnv, 'move_up'))

    def env(self, robot=0, **kwargs):
        config = json.loads((ROOT / f'configs/robots/robot-{robot}.json').read_text())
        settings = dict(bounds=np.asarray(config['bounds']), reset_joints=self.joints,
                        success_reset_mode='bounds', control_hz=10)
        settings.update(kwargs)
        env = droid_env.PickBlocksEnv(**settings)
        env.reached_boundary = lambda _: False
        env.auto_reset_due = lambda: False
        env.detect = lambda _: (False, False)
        return env

    def success(self, env):
        self.assertEqual(env.get_info_for_step({}, manual_override='success'), (True, True, 1., 0.))

    def test_physical_middle_half_and_reset_pose_are_used_for_both_robots(self):
        original = self.pose.copy()
        for robot, ymin, ymax in ((0, -.1925, -.0875), (1, .0875, .1925)):
            with self.subTest(robot=robot):
                self.rpc.reset_mock()
                self.lift.reset_mock()
                env = self.env(robot)
                self.success(env)
                target_xy = [.40375, ymax]
                with patch.object(droid_env.np.random, 'uniform', return_value=target_xy) as sample:
                    env.reset(return_observation=False)
                low, high = sample.call_args.args
                np.testing.assert_allclose(low, [.40375, ymin])
                np.testing.assert_allclose(high, [.50125, ymax])
                command = self.rpc.update_pose.call_args
                np.testing.assert_allclose(command.args[0], [*target_xy, *original[2:]])
                self.assertEqual(command.kwargs, dict(velocity=False, blocking=True))
                np.testing.assert_array_equal(self.pose, original)
                calls = self.rpc.method_calls
                self.assertEqual([call[0] for call in calls], [
                    'update_joints', 'get_ee_pose', 'update_pose', 'update_gripper',
                    'update_gripper', 'update_joints', 'get_joint_positions'])
                self.assertEqual(calls[0].kwargs, dict(velocity=False, blocking=True))
                np.testing.assert_array_equal(calls[0].args[0], self.joints)
                self.lift.assert_called_once_with(steps=1, velocity=2)
                self.assertFalse(env.done)
                self.assertFalse(env.success)

    def test_startup_failure_and_repeated_ready_reset_do_not_drop(self):
        env = self.env()
        env.reset(return_observation=False)
        env.get_info_for_step({}, manual_override='reset')
        env.reset(return_observation=False)
        self.rpc.update_pose.assert_not_called()
        self.rpc.get_ee_pose.assert_not_called()
        self.lift.assert_not_called()
        self.success(env)
        env.reset(return_observation=False)
        self.rpc.reset_mock()
        self.lift.reset_mock()
        env.reset(return_observation=False)
        self.rpc.update_pose.assert_not_called()
        self.lift.assert_not_called()

    def test_suppressed_success_is_consumed_for_stop_or_drain(self):
        env = self.env()
        self.success(env)
        env.reset(return_observation=False, allow_success_drop=False)
        env.reset(return_observation=False)
        self.rpc.update_pose.assert_not_called()
        self.rpc.get_ee_pose.assert_not_called()
        self.lift.assert_not_called()
        self.assertEqual(self.rpc.update_joints.call_count, 2)

    def test_deferred_failed_home_blocks_before_drop_pose_or_gripper(self):
        env = self.env()
        self.success(env)
        self.rpc.get_joint_positions.return_value = self.joints + .2
        result = reset_for_episode(env)
        self.assertEqual(result['state'], 'blocked')
        self.assertEqual(self.rpc.update_joints.call_count, 2)  # home + one retry
        self.rpc.get_ee_pose.assert_not_called()
        self.rpc.update_pose.assert_not_called()
        self.rpc.update_gripper.assert_not_called()
        self.lift.assert_not_called()
        # The previous success remains consumed; explicit recovery cannot drop twice.
        self.rpc.get_joint_positions.return_value = self.joints
        self.assertEqual(reset_for_episode(env)['state'], 'ready')
        self.rpc.update_pose.assert_not_called()

    def test_deferred_recovered_home_reads_drop_pose_only_after_verification(self):
        env = self.env()
        self.success(env)
        self.rpc.get_joint_positions.side_effect = [self.joints + .2, self.joints, self.joints]
        self.assertEqual(reset_for_episode(env)['state'], 'ready')
        methods = [call[0] for call in self.rpc.method_calls]
        self.assertEqual(methods[:5], ['update_joints', 'get_joint_positions',
                                      'update_joints', 'get_joint_positions', 'get_ee_pose'])
        self.rpc.update_pose.assert_called_once()

    def test_motion_failure_does_not_release_or_repeat_the_drop_on_retry(self):
        env = self.env()
        self.success(env)
        self.rpc.update_pose.side_effect = RuntimeError('fake motion failure')
        with self.assertRaisesRegex(RuntimeError, 'fake motion failure'):
            env.reset(return_observation=False)
        self.rpc.update_gripper.assert_not_called()
        self.lift.assert_not_called()
        self.rpc.update_pose.side_effect = None
        self.rpc.reset_mock()
        env.reset(return_observation=False)
        self.rpc.update_pose.assert_not_called()
        self.rpc.get_ee_pose.assert_not_called()

    def test_invalid_reset_pose_never_sends_a_drop_or_release(self):
        for pose in ([0] * 5, [0, 0, float('nan'), 0, 0, 0]):
            with self.subTest(pose=pose):
                self.rpc.reset_mock()
                self.rpc.get_ee_pose.return_value = pose
                env = self.env()
                self.success(env)
                with self.assertRaisesRegex(ValueError, 'finite six-value'):
                    env.reset(return_observation=False)
                self.rpc.update_pose.assert_not_called()
                self.rpc.update_gripper.assert_not_called()

    def test_dynamic_pick_explicitly_preserves_offset_configuration(self):
        self.assertEqual(pick.get_config().success_reset_mode, 'bounds')
        config = dynamic_pick.get_config()
        self.assertEqual(config.success_reset_mode, 'offset')
        env = self.env(**{key: config[key] for key in (
            'success_reset_mode', 'success_reset_randomize_magnitude',
            'success_reset_randomize_min_magnitude', 'success_reset_drop_height_offset')})
        self.success(env)
        with patch.object(droid_env.np.random, 'uniform', return_value=np.array([.03, .04])) as sample, \
             patch.object(droid_env.np.random, 'choice', return_value=np.array([-1., 1.])):
            env.reset(return_observation=False)
        sample.assert_called_once_with(.02, .055, size=2)
        np.testing.assert_allclose(self.rpc.update_joints.call_args_list[0].kwargs['cartesian_noise'],
                                   [-.03, .04, -.08, 0., 0., 0.])
        self.rpc.update_pose.assert_not_called()
        self.rpc.get_ee_pose.assert_not_called()

    def test_invalid_drop_configuration_is_rejected_before_hardware_construction(self):
        for kwargs in (dict(success_reset_mode='unknown'), dict(bounds=None),
                       dict(bounds=[[0, 1], [0, 1]]),
                       dict(bounds=[[1, 0], [0, 1], [0, 1]]),
                       dict(bounds=[[0, 1], [0, float('inf')], [0, 1]])):
            with self.subTest(kwargs=kwargs):
                self.initialize.reset_mock()
                with self.assertRaises(ValueError):
                    self.env(**kwargs)
                self.initialize.assert_not_called()


if __name__ == '__main__':
    unittest.main()
