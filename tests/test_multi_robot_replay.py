"""Single and per-robot replay integration with real CPU JAX, without VLA assets.

OpenPI input transforms and eager learner imports are bypassed only in child
processes; running this alongside other tests cannot replace their modules.
"""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class MultiRobotReplayTest(unittest.TestCase):
    def run_case(self, name):
        result = subprocess.run(
            [sys.executable, __file__, "--replay-case", name],
            env={**os.environ, "JAX_PLATFORMS": "cpu"},
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_complete_episodes_preserve_chunks_success_and_hil(self):
        self.run_case("test_complete_episodes_preserve_chunks_success_and_hil")

    def test_prefetch_and_mid_episode_flush(self):
        self.run_case("test_prefetch_and_mid_episode_flush")

    def test_original_nstep_terminal_and_timeout_semantics(self):
        self.run_case("test_original_nstep_terminal_and_timeout_semantics")

    def test_next_prompt_matches_sampling_observation(self):
        self.run_case("test_next_prompt_matches_sampling_observation")

    def test_robot_batches_follow_eligible_starts(self):
        self.run_case("test_robot_batches_follow_eligible_starts")

    def test_mixed_batches_resume_from_saved_rngs(self):
        self.run_case("test_mixed_batches_resume_from_saved_rngs")


if __name__ == "__main__" and sys.argv[1:2] == ["--replay-case"]:
    import threading
    import types
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import patch

    import jax
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    # Load the real submodules without package initializers importing VLA models.
    for name in ("expo_ft.agents", "expo_ft.agents.alg", "expo_ft.utils"):
        module = types.ModuleType(name)
        module.__path__ = [str(root / name.replace(".", "/"))]
        sys.modules[name] = module
    for name in ("openpi", "openpi.training", "openpi.training.config",
                 "openpi.training.weight_loaders", "openpi.transforms"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["openpi.training.config"].TrainConfig = object

    from expo_ft.data.replay_buffer import PiReplayBuffer, save_replay_buffer_transition

    sys.modules["expo_ft.agents"].save_replay_buffer_transition = save_replay_buffer_transition
    from expo_ft.utils.loop_utils import EpisodeSink
    from expo_ft.data.batch_processor import BatchProcessor
    from expo_ft.training.learner import restore_round, save_round

    def input_transform(data):
        cameras = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        return dict(data,
                    image={key: np.full((2, 2, 3), 100, np.uint8) for key in cameras},
                    image_mask={key: True for key in cameras},
                    tokenized_prompt=np.asarray(data["state"], dtype=int),
                    tokenized_prompt_mask=np.array([True, data["state"][1] % 2 == 0]))

    def make_buffer(replan_steps=2, delay=0, seed=7):
        model = SimpleNamespace(action_dim=2, action_horizon=4, max_token_len=2)
        with patch.object(PiReplayBuffer, "_build_transform_pipeline",
                          return_value=(input_transform, lambda value: value)):
            buffer = PiReplayBuffer(np.zeros(2), 32, model, None, resize_size=2,
                                    replan_steps=replan_steps, delay=delay, discount=0.5)
        buffer.seed(seed)
        return buffer

    def make_sink(buffer):
        return EpisodeSink(buffer, threading.Lock(), None, None, None, save_buffer=False,
                           checkpoint_model=False, checkpoint_interval=0, start_step=0)

    def episode(robot, length, success):
        rows = []
        for i in range(length):
            state = np.array([robot, i], np.float32)
            done = i == length - 1
            rows.append(dict(observations={"state": state}, actions=state,
                             rewards=float(done and success), masks=float(not done), dones=done))
        return dict(transitions=rows, success=success)

    def append_episode(sink, robot, rewards, success=False, hil=(), terminal_mask=0):
        for index, reward in enumerate(rewards):
            state = np.array([robot, index], np.float32)
            done = index == len(rewards) - 1
            sink.record_transition(index, dict(
                observations={"state": state}, actions=state, rewards=reward,
                masks=terminal_mask if done else 1, dones=done, is_hil=index in hil,
            ))
        sink.flush_transitions(episode_success=success)

    class ReplayCases(unittest.TestCase):
        def test_complete_episodes_preserve_chunks_success_and_hil(self):
            buffer = make_buffer()
            sink = make_sink(buffer)
            append_episode(sink, 1, [0, 0, 0])
            append_episode(sink, 2, [0, 0, 0, 1], success=True, hil=(1,))
            data = buffer.dataset_dict
            np.testing.assert_array_equal(data["actions"][:3, :, 0], np.ones((3, 4)))
            np.testing.assert_array_equal(data["actions"][3:7, :, 0], np.full((4, 4), 2))
            np.testing.assert_array_equal(data["actions"][1, :, 1], [1, 2, 2, 2])
            np.testing.assert_array_equal(data["actions"][2, :, 1], [2, 2, 2, 2])
            np.testing.assert_array_equal(data["actions"][3, :, 1], [0, 1, 2, 3])
            np.testing.assert_array_equal(data["is_success"][:7], [0, 0, 0, 1, 1, 1, 1])
            np.testing.assert_array_equal(data["is_hil"][:7], [0, 0, 0, 0, 1, 0, 0])
            np.testing.assert_array_equal(data["hil_chunk"][:7], [0, 0, 0, 1, 1, 0, 0])
            np.testing.assert_array_equal(data["episode_step"][:7], [0, 1, 2, 0, 1, 0, 1])
            self.assertEqual(buffer.count_episodes_chronological(), 2)
            for selection in ({"success_only": True}, {"hil_only": True}):
                batch = buffer.sample_jax(16, **selection)
                np.testing.assert_array_equal(np.asarray(batch["state"])[:, 0], np.full(16, 2))

        def test_prefetch_and_mid_episode_flush(self):
            buffer = make_buffer()
            buffer.insert_episode(episode(0, 5, False))
            sink = make_sink(buffer)
            batches = BatchProcessor([buffer], None, None, 8, 1, 0, True, round_based=False)
            rng = jax.random.PRNGKey(107)
            _, actor, rng = batches.next_batch(rng)
            self.assertIsNone(actor)

            for i, row in enumerate(episode(1, 5, False)["transitions"]):
                sink.record_transition(i, dict(row, dones=False))
            sink.flush_transitions()
            self.assertEqual(len(buffer), 9)  # Last action still awaits its outcome.
            sink.label_last(1, 0, True)
            sink.flush_transitions(episode_success=True)
            np.testing.assert_array_equal(buffer.dataset_dict["is_success"][:10], [False] * 5 + [True] * 5)
            self.assertEqual(buffer.dataset_dict["rewards"][9], 1)

            # Two critic batches were already queued. Successful actors sample immediately.
            for _ in range(2):
                critic, actor, rng = batches.next_batch(rng)
                np.testing.assert_array_equal(critic["state"][:, 0], np.zeros(8))
                np.testing.assert_array_equal(actor["state"][:, 0], np.ones(8))

        def test_original_nstep_terminal_and_timeout_semantics(self):
            buffer = make_buffer(replan_steps=3)
            sink = make_sink(buffer)
            append_episode(sink, 1, [0, 0, 0, 8], success=True)
            append_episode(sink, 2, [100, 100, 100])
            append_episode(sink, 3, [50, 60, 70, 80], terminal_mask=1)
            append_episode(sink, 4, [999, 999, 999])
            batch = buffer.sample_jax(256)
            self.assertIsInstance(batch["rewards"], jax.Array)
            self.assertTrue(all(device.platform == "cpu" for device in batch["rewards"].devices()))
            batch = jax.tree.map(np.asarray, batch)

            def check(robot, index, reward, mask, valid, next_state):
                selected = np.all(batch["state"] == [robot, index], axis=1)
                self.assertTrue(selected.any(), (robot, index))
                np.testing.assert_allclose(batch["rewards"][selected], reward)
                np.testing.assert_array_equal(batch["masks"][selected], mask)
                np.testing.assert_array_equal(batch["valids"][selected], valid)
                np.testing.assert_array_equal(batch["next_state"][selected],
                                              np.tile(next_state, (selected.sum(), 1)))

            check(1, 0, 0, 1, 1, [1, 3])
            # Terminal exactly at r: gamma**2 * 8, with the next robot masked out.
            check(1, 1, 2, 0, 1, [2, 0])
            # Earlier terminals have padded action tails and exclude later rewards.
            check(1, 2, 4, 0, 0, [2, 1])
            check(1, 3, 8, 0, 0, [2, 2])
            check(3, 0, 97.5, 1, 1, [3, 3])
            # A timeout retains its continuation mask but invalidates the window.
            check(3, 1, 115, 1, 0, [4, 0])

        def test_next_prompt_matches_sampling_observation(self):
            from expo_ft.agents.alg.batch_utils import (
                prepare_actor_sampling_batch, prepare_actor_sampling_batch_delayed,
                prepare_critic_batch,
            )

            for delay in (0, 1):
                with self.subTest(delay=delay):
                    buffer = make_buffer(replan_steps=3, delay=delay)
                    sink = make_sink(buffer)
                    append_episode(sink, 1, [0] * 10)
                    batch = buffer.sample(32)
                    prepare_critic_batch(batch, 2, 2, 2, 4, 3)
                    for prepare in (prepare_actor_sampling_batch, prepare_actor_sampling_batch_delayed):
                        inputs = prepare(batch)
                        state = np.asarray(inputs["state"])
                        np.testing.assert_array_equal(inputs["tokenized_prompt"], state.astype(int))
                        expected_mask = np.column_stack([np.ones(len(state), bool), state[:, 1] % 2 == 0])
                        np.testing.assert_array_equal(inputs["tokenized_prompt_mask"], expected_mask)
                        self.assertTrue(np.any(inputs["tokenized_prompt"] != batch["tokenized_prompt"]))

        def test_robot_batches_follow_eligible_starts(self):
            buffers = [make_buffer(seed=7), make_buffer(seed=8)]
            buffers[0].insert_episode(episode(0, 4, False))
            buffers[1].insert_episode(episode(1, 20, True))
            batches = BatchProcessor(buffers, None, None, 32, 16, 0, True, round_based=True)
            critic, actor, _ = batches.next_batch(jax.random.PRNGKey(107))

            # Excluding two tail rows per robot leaves 2 and 18 starts.
            expected = np.random.default_rng(7).multinomial(512, [.1, .9])
            robots = np.asarray(critic["state"])[:, 0]
            np.testing.assert_array_equal(np.bincount(robots.astype(int)), expected)
            np.testing.assert_array_equal(critic["next_state"][:, 0], robots)
            np.testing.assert_array_equal(critic["next_tokenized_prompt"], critic["next_state"])
            self.assertTrue(np.all(np.asarray(critic["actions"])[:, :, 0] == robots[:, None]))
            np.testing.assert_array_equal(actor["state"][:, 0], np.ones(32))

        def test_mixed_batches_resume_from_saved_rngs(self):
            def rebuild(ratio, count):
                buffers = [make_buffer(seed=7 + i) for i in range(count)]
                offline = None
                if ratio:
                    offline = make_buffer()
                    offline.insert_dataset(episode(9, 6, True)["transitions"])
                return BatchProcessor(buffers, offline, None, 16, 2, ratio, True, round_based=True)

            agent = SimpleNamespace(cache_infer_params=lambda: None)
            for count, ratio in ((1, .5), (2, 0), (2, .5), (2, 1)):
                with self.subTest(count=count, ratio=ratio), TemporaryDirectory() as directory:
                    episodes = [episode(0, 5, False), episode(1, 6, True)][-count:]
                    steps = sum(len(ep["transitions"]) for ep in episodes)
                    args = SimpleNamespace(max_steps=steps, checkpoint_interval=0)
                    manager = SimpleNamespace(all_steps=lambda: [steps], wait_until_finished=lambda: None)
                    batches = rebuild(ratio, count)
                    for buffer, rollout in zip(batches.replay_buffers, episodes):
                        buffer.insert_episode(rollout)
                    _, _, rng = batches.next_batch(jax.random.PRNGKey(107))
                    state = dict(round=1, steps=steps, episodes=count, combine_rng=np.asarray(rng).tolist())
                    save_round(args, manager, agent, batches, episodes, state, Path(directory), lambda *a: None)
                    expected = batches.next_batch(rng)

                    resumed = rebuild(ratio, count)
                    _, saved = restore_round(manager, agent, resumed, Path(directory), lambda m, a, step: a)
                    actual = resumed.next_batch(np.asarray(saved["combine_rng"], np.uint32))
                    self.assertEqual(jax.tree.structure(actual), jax.tree.structure(expected))
                    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
                        np.testing.assert_array_equal(x, y)
                    critic, actor, _ = actual
                    self.assertEqual(np.count_nonzero(np.asarray(critic["state"])[:, 0] == 9), 32 * ratio)
                    self.assertEqual(np.count_nonzero(np.asarray(actor["state"])[:, 0] == 9), 16 * ratio)
                    self.assertTrue(np.asarray(actor["is_success"]).all())

    unittest.main(argv=[sys.argv[0], f"ReplayCases.{sys.argv[2]}"], verbosity=2)
elif __name__ == "__main__":
    unittest.main()
