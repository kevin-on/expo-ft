"""Exercise the WS and collection reset paths without robot hardware."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

from client.real_utils.config import load_task_config


ROOT = Path(__file__).resolve().parents[1]
OBS = {"robot_state": {"cartesian_position": [.45, -.13, .28, 3., .1, -.2], "gripper_position": .4}}


@pytest.fixture
def pick_env():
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
    with patch.dict(sys.modules, {"droid.robot_env": SimpleNamespace(RobotEnv=RobotEnv)}):
        spec.loader.exec_module(module)
    module.time = Mock(time_ns=lambda: 0)

    def make(robot=0, task="pick"):
        config = load_task_config(str(ROOT / f"configs/task/{task}.py"),
                                  str(ROOT / f"configs/robots/robot-{robot}.json"))
        env = module.PickBlocksEnv(**dict(config))
        env.get_observation = lambda: OBS
        env._robot.get_ee_pose.return_value = np.array([.46, .02, .27, 3., .1, -.2])
        return env

    return make


@pytest.mark.parametrize("robot,y,return_observation", [(0, -.14, False), (1, .14, True)])
def test_pick_drops_once_at_physical_center_after_success(pick_env, robot, y, return_observation):
    env = pick_env(robot)
    rpc = env._robot
    env.get_info_for_step(OBS, manual_override="success")
    env.reset(return_observation=return_observation)
    assert [c[0] for c in rpc.method_calls] == [
        "update_joints", "get_ee_pose", "update_pose", "update_gripper", "move_up", "base_reset",
    ]
    rpc.update_joints.assert_called_once_with(env.reset_joints, velocity=False, blocking=True)
    target = rpc.update_pose.call_args
    np.testing.assert_allclose(target.args[0], [.4525, y, .27, 3., .1, -.2])
    assert target.kwargs == dict(velocity=False, blocking=True)
    rpc.update_gripper.assert_called_once_with(0, velocity=False, blocking=True)
    rpc.reset_mock()
    env.reset(return_observation=False)
    assert rpc.method_calls == [call.base_reset()]


def test_startup_failure_and_discard_skip_pick_drop(pick_env):
    env = pick_env()
    env.reset()
    env.get_info_for_step(OBS, manual_override="reset")
    env.reset()
    env.get_info_for_step(OBS, manual_override="success")
    env.discard_eval_episode(1)
    env.reset(return_observation=False)
    assert env._robot.method_calls == [call.base_reset()] * 3


def test_failed_motion_does_not_release_or_repeat_drop(pick_env):
    env = pick_env()
    env._last_gripper_velocity = 1.
    for _ in range(env.success_consecutive_steps):
        env.get_info_for_step(OBS, manual_override="keep_going")
    env._robot.update_pose.side_effect = RuntimeError("motion failed")
    with pytest.raises(RuntimeError, match="motion failed"):
        env.reset()
    env._robot.update_gripper.assert_not_called()
    env._robot.reset_mock()
    env.reset()
    assert env._robot.method_calls == [call.base_reset()]


def test_dynamic_pick_keeps_offset_on_every_reset(pick_env):
    env = pick_env(task="dynamic_pick")
    env.reset()
    env.get_info_for_step(OBS, manual_override="success")
    env.reset()
    assert env._robot.update_joints.call_count == 2
    for command in env._robot.update_joints.call_args_list:
        offset = command.kwargs["cartesian_noise"]
        assert np.all((.02 <= abs(offset[:2])) & (abs(offset[:2]) <= .055))
        np.testing.assert_array_equal(offset[2:], [-.08, 0., 0., 0.])
    env._robot.update_pose.assert_not_called()


def test_deferred_reset_verifies_before_drop_and_after_final_home(pick_env):
    env = pick_env()
    target = env.reset_joints
    env._robot.get_joint_positions.side_effect = [target + .2, target, target]
    env.get_info_for_step(OBS, manual_override="success")
    assert env.reset_for_episode()["state"] == "ready"
    assert [c[0] for c in env._robot.method_calls] == [
        "update_joints", "get_joint_positions", "update_joints", "get_joint_positions",
        "get_ee_pose", "update_pose", "update_gripper", "move_up", "base_reset", "get_joint_positions",
    ]


def test_failed_home_blocks_drop_and_consumes_success(pick_env):
    env = pick_env()
    rpc = env._robot
    target = env.reset_joints
    rpc.get_joint_positions.side_effect = [target + .2, target + .2, target, target]
    env.get_info_for_step(OBS, manual_override="success")
    blocked = env.reset_for_episode()
    assert blocked["state"] == "blocked"
    assert env.start_episode() == (blocked, None)
    assert [c[0] for c in rpc.method_calls] == ["update_joints", "get_joint_positions"] * 2
    assert env.reset_for_episode()["state"] == "ready"
    assert env.start_episode()[1] is OBS
    rpc.get_ee_pose.assert_not_called()
    rpc.base_reset.assert_called_once()


def test_drift_after_start_recovery_never_retries_twice(pick_env, tmp_path):
    env = pick_env()
    env.video_dir = tmp_path
    target = env.reset_joints
    rpc = env._robot
    rpc.get_joint_positions.side_effect = [target, target + .2, target, target + .2]
    env.reset_for_episode()
    env.get_observation = Mock()
    recovered, obs = env.start_episode(record_eval=True)
    assert recovered["state"] == "recovered" and obs is None
    blocked, obs = env.start_episode(record_eval=True)
    assert blocked["state"] == "blocked" and obs is None
    assert env.start_episode(record_eval=True) == (blocked, None)
    assert rpc.get_joint_positions.call_count == 4
    rpc.update_joints.assert_called_once_with(target, velocity=False, blocking=True)
    assert env.camera_reader.require_fresh.call_count == 2
    env.get_observation.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("reading", [[0.] * 6, [np.nan] * 7, OSError("no telemetry")])
def test_invalid_joint_read_never_authorizes_retry(pick_env, reading):
    env = pick_env()
    env._robot.get_joint_positions.side_effect = [reading]
    assert env.reset_for_episode()["state"] == "blocked"
    env._robot.update_joints.assert_not_called()


@pytest.mark.parametrize("random, target", [(True, np.zeros(7)), (False, np.full(7, np.nan))])
def test_invalid_target_blocks_both_start_and_reset_before_motion(pick_env, random, target):
    env = pick_env()
    env.reset_random, env.reset_joints = random, target
    env._robot.get_joint_positions.return_value = np.zeros(7)
    assert env.start_episode()[0]["state"] == "blocked"
    assert env.reset_for_episode()["state"] == "blocked"
    assert not env._robot.method_calls


def test_configured_joint_tolerance_is_inclusive(pick_env):
    env = pick_env()
    env.reset_joint_tolerance_rad = .025
    env.reset_joints = np.zeros(7)
    env._robot.get_joint_positions.return_value = [0.] * 6 + [-.025]
    assert env.reset_for_episode()["state"] == "ready"
    env._robot.update_joints.assert_not_called()
