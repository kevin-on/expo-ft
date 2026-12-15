import threading
import unittest
from unittest.mock import patch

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
    def __init__(self, episodes, slot=0, start_barrier=None, step_barrier=None):
        self.episodes = episodes
        self.slot = slot
        self.start_barrier = start_barrier
        self.step_barrier = step_barrier
        self.starts = 0
        self.closed = False
        self.commands = []

    def start_episode(self):
        if self.start_barrier is not None:
            self.start_barrier.wait(timeout=2)
        self.script = self.episodes[self.starts]
        self.base = self.slot * 1000 + self.starts * 100
        self.starts += 1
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
    def test_parallel_starts_steps_and_connection_order(self):
        starts = threading.Barrier(2)
        steps = threading.Barrier(2)
        envs = [ScriptedEnv([[step(i + 10, done=True, success=bool(i))]],
                            slot=i, start_barrier=starts, step_barrier=steps)
                for i in range(2)]
        episodes = collect_round(envs, lambda obs: np.array([[1]]), 1, 100000)
        self.assertEqual([ep["success"] for ep in episodes], [False, True])
        self.assertTrue(all(ep["rollout_hz"] is None for ep in episodes))
        self.assertEqual([ep["transitions"][0]["actions"].item() for ep in episodes], [10, 11])
        self.assertEqual([ep["transitions"][0]["observations"]["cartesian_position"].item()
                          for ep in episodes], [0, 1000])
        self.assertTrue(all(env.starts == 1 and not env.closed for env in envs))

    def test_executed_action_outcome_pairing_and_human_handoff(self):
        env = ScriptedEnv([[
            step(100, "human", reward=1),
            step(0, "human", reward=2),
            step(0, reward=3),
            step(0, reward=4),
            step(301, reward=5, done=True, success=True),
        ]])
        sampled = []

        def sample(obs):
            self.assertNotIn("robot_metadata", obs)
            sampled.append(obs["cartesian_position"].item())
            start = 10 if len(sampled) == 1 else 0
            return np.array([[start], [start + 1], [start + 2]])

        episode = collect_round([env], sample, 2, 100000)[0]
        transitions = episode["transitions"]
        self.assertEqual(sampled, [0, 3])
        self.assertEqual([command.item() for command in env.commands], [10, 0, 0, 0, 1])
        self.assertEqual(episode["control_steps"], 5)
        self.assertEqual([t["observations"]["cartesian_position"].item() for t in transitions],
                         [0, 1, 3, 4])
        # Keep the human and policy zeros on either side of the release poll.
        self.assertEqual([t["actions"].item() for t in transitions], [100, 0, 0, 301])
        self.assertEqual([t["rewards"] for t in transitions], [1, 5, 4, 5])
        self.assertEqual([t["is_hil"] for t in transitions], [True, True, False, False])
        self.assertEqual([t["dones"] for t in transitions], [False, False, False, True])
        self.assertEqual([t["masks"] for t in transitions], [1, 1, 1, 0])
        self.assertTrue(episode["success"])

    def test_terminal_handoff_finishes_the_last_human_transition(self):
        env = ScriptedEnv([[step(7, "human"), step(0, reward=1, done=True, success=True)]])
        samples = []

        def sample(obs):
            samples.append(obs)
            return np.array([[10], [11]])

        episode = collect_round([env], sample, 2, 100000)[0]
        self.assertEqual(len(samples), 1)
        self.assertTrue(episode["success"])
        self.assertEqual(episode["control_steps"], 2)
        self.assertEqual(len(episode["transitions"]), 1)
        last = episode["transitions"][-1]
        self.assertEqual(last["observations"]["cartesian_position"].item(), 0)
        self.assertEqual(last["actions"].item(), 7)
        self.assertEqual((last["rewards"], last["masks"], last["dones"], last["is_hil"]),
                         (1, 0, True, True))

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

    def test_rounds_start_with_fresh_observations_and_action_plans(self):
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
        self.assertEqual(env.starts, 2)
        self.assertFalse(env.closed)

    def test_failure_closes_blocked_peers_before_join_and_preserves_error(self):
        waiting = threading.Event()
        closed = threading.Event()
        failure = RuntimeError("initial observation failed")

        class BlockedEnv:
            def start_episode(self):
                waiting.set()
                if not closed.wait(timeout=2):
                    raise AssertionError("worker joined before its connection was closed")
                raise OSError("connection closed")

            def close(self):
                closed.set()
                raise OSError("close failed after unblocking")

        class FailingEnv:
            was_closed = False

            def start_episode(self):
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

    def test_hz_measures_dispatch_intervals_including_rpc_and_inference(self):
        now = [0.0]

        class TimedEnv(ScriptedEnv):
            def start_episode(self):
                now[0] += 100  # Waiting before the first action is not rollout time.
                return super().start_episode()

            def step(self, command):
                now[0] += 0.05
                return super().step(command)

            def get_observation(self):
                now[0] += 0.25
                return super().get_observation()

        def sample(obs):
            now[0] += 0.1
            return np.array([[1]])

        script = [step(1), step(1), step(1), step(1, done=True)]
        env = TimedEnv([script, script])
        with patch("expo_ft.env.rollout.time.monotonic", side_effect=lambda: now[0]), \
                self.assertLogs(level="INFO") as logs:
            for _ in range(2):
                episode = collect_round([env], sample, 1, 100000)[0]
                self.assertAlmostEqual(episode["rollout_hz"], 2.5)
                now[0] += 500  # Reset/update delay between episodes is excluded too.
        self.assertTrue(any("Robot 0: 2.5 Hz" in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()
