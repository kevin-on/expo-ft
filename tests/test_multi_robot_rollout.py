import threading
import unittest

import numpy as np

from expo_ft.env.rollout import collect_round


def observation(value):
    return dict(
        exterior_image_1_left=np.array([value]),
        exterior_image_2_left=np.array([value]),
        wrist_image_left=np.array([value]),
        cartesian_position=np.array([value]),
        gripper_position=np.array([value]),
        prompt="test task", robot_metadata="not a model input",
    )


def step(action, source="policy", reward=0, done=False, success=False):
    return dict(action=np.array([action]), source=source, reward=reward,
                done=done, success=success)


class ScriptedEnv:
    def __init__(self, episodes, slot=0, reset_barrier=None, step_barrier=None):
        self.episodes = episodes
        self.slot = slot
        self.reset_barrier = reset_barrier
        self.step_barrier = step_barrier
        self.resets = 0
        self.closed = False
        self.commands = []

    def reset(self):
        if self.reset_barrier is not None:
            self.reset_barrier.wait(timeout=2)
        self.script = self.episodes[self.resets]
        self.base = self.slot * 1000 + self.resets * 100
        self.resets += 1
        self.index = 0
        return observation(self.base)

    def step(self, command):
        if self.step_barrier is not None:
            self.step_barrier.wait(timeout=2)
        self.commands.append(np.array(command))
        self.result = self.script[self.index]
        self.index += 1
        return self.result["action"], self.result["source"]

    def get_observation(self):
        return observation(self.base + self.index)

    def get_info_for_step(self):
        result = self.result
        return result["done"], result["success"], result["reward"], float(not result["done"])

    def close(self):
        self.closed = True


class MultiRobotRolloutTest(unittest.TestCase):
    def test_parallel_resets_steps_and_connection_order(self):
        resets = threading.Barrier(2)
        steps = threading.Barrier(2)
        envs = [ScriptedEnv([[step(i + 10, done=True, success=bool(i))]],
                            slot=i, reset_barrier=resets, step_barrier=steps)
                for i in range(2)]
        episodes = collect_round(envs, lambda obs: np.array([[1]]), 1, 100000)
        self.assertEqual([ep["success"] for ep in episodes], [False, True])
        self.assertEqual([ep["transitions"][0]["actions"].item() for ep in episodes], [10, 11])
        self.assertEqual([ep["transitions"][0]["observations"]["cartesian_position"].item()
                          for ep in episodes], [0, 1000])
        self.assertTrue(all(env.resets == 1 and not env.closed for env in envs))

    def test_executed_action_outcome_pairing_and_human_handoff(self):
        env = ScriptedEnv([[
            step(100, "human", reward=1),
            step(200, "human", reward=2),
            step(0, reward=3),
            step(300, reward=4),
            step(301, reward=5, done=True, success=True),
        ]])
        sampled = []

        def sample(obs):
            self.assertNotIn("robot_metadata", obs)
            sampled.append(obs["cartesian_position"].item())
            start = 10 if len(sampled) == 1 else 30
            return np.array([[start], [start + 1], [start + 2]])

        episode = collect_round([env], sample, 2, 100000)[0]
        transitions = episode["transitions"]
        self.assertEqual(sampled, [0, 3])
        self.assertEqual([command.item() for command in env.commands], [10, 0, 0, 30, 31])
        self.assertEqual([t["observations"]["cartesian_position"].item() for t in transitions],
                         [0, 1, 2, 3, 4])
        self.assertEqual([t["actions"].item() for t in transitions], [100, 200, 0, 300, 301])
        self.assertEqual([t["rewards"] for t in transitions], [1, 2, 3, 4, 5])
        self.assertEqual([t["is_hil"] for t in transitions], [True, True, False, False, False])
        self.assertEqual([t["dones"] for t in transitions], [False, False, False, False, True])
        self.assertEqual([t["masks"] for t in transitions], [1, 1, 1, 1, 0])
        self.assertTrue(episode["success"])

    def test_terminal_zero_handoff_is_a_real_transition(self):
        env = ScriptedEnv([[step(7, "human"), step(0, reward=1, done=True, success=True)]])
        samples = []

        def sample(obs):
            samples.append(obs)
            return np.array([[10], [11]])

        episode = collect_round([env], sample, 2, 100000)[0]
        self.assertEqual(len(samples), 1)
        self.assertEqual(len(episode["transitions"]), 2)
        last = episode["transitions"][-1]
        self.assertEqual(last["observations"]["cartesian_position"].item(), 1)
        self.assertEqual(last["actions"].item(), 0)
        self.assertEqual((last["rewards"], last["masks"], last["dones"], last["is_hil"]),
                         (1, 0, True, False))

    def test_policy_preprocessing_cannot_mutate_replay_observations(self):
        env = ScriptedEnv([[step(10), step(11, done=True)]])
        sampled = []

        def sample(obs):
            sampled.append(obs)
            obs["actions"] = np.zeros((2, 1))
            obs["cartesian_position"][:] = -10
            obs["exterior_image_1_left"][:] = 255
            obs["gripper_position"] = "transformed"
            return np.array([[10], [11]])

        transitions = collect_round([env], sample, 2, 100000)[0]["transitions"]
        self.assertEqual(len(sampled), 1)
        for index, transition in enumerate(transitions):
            obs = transition["observations"]
            self.assertNotIn("actions", obs)
            self.assertEqual(obs["cartesian_position"].item(), index)
            self.assertEqual(obs["exterior_image_1_left"].item(), index)
            self.assertEqual(obs["gripper_position"].item(), index)

    def test_rounds_reset_and_do_not_reuse_action_plans(self):
        env = ScriptedEnv([[step(10, done=True)], [step(110, done=True)]])
        samples = []

        def sample(obs):
            value = obs["cartesian_position"].item()
            samples.append(value)
            return np.array([[value + 10], [value + 11]])

        for _ in range(2):
            collect_round([env], sample, 2, 100000)
        self.assertEqual(samples, [0, 100])
        self.assertEqual([command.item() for command in env.commands], [10, 110])
        self.assertEqual(env.resets, 2)
        self.assertFalse(env.closed)

    def test_failure_closes_blocked_peers_before_join_and_preserves_error(self):
        waiting = threading.Event()
        closed = threading.Event()
        failure = RuntimeError("reset failed")

        class BlockedEnv:
            def reset(self):
                waiting.set()
                if not closed.wait(timeout=2):
                    raise AssertionError("worker joined before its connection was closed")
                raise OSError("connection closed")

            def close(self):
                closed.set()
                raise OSError("close failed after unblocking")

        class FailingEnv:
            was_closed = False

            def reset(self):
                if not waiting.wait(timeout=2):
                    raise AssertionError("peer did not start")
                raise failure

            def close(self):
                self.was_closed = True

        failing = FailingEnv()
        with self.assertLogs(level="ERROR"), self.assertRaises(RuntimeError) as raised:
            collect_round([BlockedEnv(), failing], lambda obs: self.fail("unexpected inference"),
                          1, 100000)
        self.assertIs(raised.exception, failure)
        self.assertTrue(closed.is_set())
        self.assertTrue(failing.was_closed)

    def test_inference_failure_discards_round_and_closes_environments(self):
        envs = [ScriptedEnv([[step(10, done=True)]], slot=i) for i in range(2)]
        failure = ValueError("inference failed")

        def sample(obs):
            raise failure

        with self.assertRaises(ValueError) as raised:
            collect_round(envs, sample, 1, 100000)
        self.assertIs(raised.exception, failure)
        self.assertTrue(all(env.closed for env in envs))


if __name__ == "__main__":
    unittest.main()
