"""Exercise the WS and collection reset paths without robot hardware."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
OBS = {"robot_state": {"cartesian_position": [.45, -.13, .28, 3., .1, -.2], "gripper_position": .4}}


@pytest.fixture
def env(monkeypatch):
    class RobotEnv:
        def __init__(self, reset_joints, **kwargs):
            self.reset_joints = reset_joints
            self._robot = Mock()
            self.camera_reader = Mock()

        def reset(self, randomize):
            self._robot.base_reset()

        def move_up(self, **kwargs):
            self._robot.move_up(**kwargs)

    spec = importlib.util.spec_from_file_location("droid_env", ROOT / "client/envs/droid_env.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "droid.robot_env", SimpleNamespace(RobotEnv=RobotEnv))
    spec.loader.exec_module(module)
    module.time = Mock(time_ns=lambda: 0)
    env = module.PickBlocksEnv(
        center_drop_after_success=True, bounds=np.array([[-1., 1.]] * 3), reset_joints=np.zeros(7),
        robot_server_ip="test", robot_server_port=4242, camera_kwargs={}, camera_serials=["1", "2"],
        side_camera_id="1_right", wrist_camera_id="2_left", wrist_camera_serial="2",
    )
    env.get_observation = lambda: OBS
    env._robot.get_ee_pose.return_value = np.array([.46, .02, .27, 3., .1, -.2])
    return env


def test_startup_failure_and_discard_skip_pick_drop(env):
    env.reset()
    env.get_info_for_step(OBS, manual_override="reset")
    env.reset()
    env.get_info_for_step(OBS, manual_override="success")
    env.discard_episode(1)
    env.reset(return_observation=False)
    env._robot.update_pose.assert_not_called()


def test_failed_motion_does_not_release_or_repeat_drop(env):
    env.get_info_for_step(OBS, manual_override="success")
    env._robot.update_pose.side_effect = RuntimeError("motion failed")
    with pytest.raises(RuntimeError, match="motion failed"):
        env.reset()
    env._robot.update_gripper.assert_not_called()
    env._robot.reset_mock()
    env.reset()
    env._robot.update_pose.assert_not_called()


def test_failed_home_blocks_drop_and_consumes_success(env):
    rpc = env._robot
    target = env.reset_joints
    drift = target + 2 * env.reset_joint_tolerance_rad
    rpc.get_joint_positions.side_effect = [drift, drift, target, target]
    env.get_info_for_step(OBS, manual_override="success")
    blocked = env.reset_for_episode()
    assert blocked["state"] == "blocked"
    assert env.start_episode() == (blocked, None)
    rpc.update_gripper.assert_not_called()
    assert env.reset_for_episode()["state"] == "ready"
    assert env.start_episode()[1] is OBS
    rpc.update_pose.assert_not_called()


def test_drift_after_start_recovery_never_retries_twice(env):
    target = env.reset_joints
    drift = target + 2 * env.reset_joint_tolerance_rad
    rpc = env._robot
    rpc.get_joint_positions.side_effect = [target, drift, target, drift]
    env.reset_for_episode()
    env.get_observation = Mock()
    recovered, obs = env.start_episode()
    assert recovered["state"] == "recovered" and obs is None
    blocked, obs = env.start_episode()
    assert blocked["state"] == "blocked" and obs is None
    assert env.start_episode() == (blocked, None)
    rpc.update_joints.assert_called_once_with(target, velocity=False, blocking=True)
    env.get_observation.assert_not_called()


@pytest.mark.parametrize("reading", [[0.] * 6, [np.nan] * 7, OSError("no telemetry")])
def test_invalid_joint_read_never_authorizes_retry(env, reading):
    env._robot.get_joint_positions.side_effect = [reading]
    assert env.reset_for_episode()["state"] == "blocked"
    env._robot.update_joints.assert_not_called()


@pytest.mark.parametrize("random, target", [(True, np.zeros(7)), (False, np.full(7, np.nan))])
def test_invalid_target_blocks_both_start_and_reset_before_motion(env, random, target):
    env.reset_random, env.reset_joints = random, target
    env._robot.get_joint_positions.return_value = np.zeros(7)
    assert env.start_episode()[0]["state"] == "blocked"
    assert env.reset_for_episode()["state"] == "blocked"
    assert not env._robot.method_calls
