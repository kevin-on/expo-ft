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
