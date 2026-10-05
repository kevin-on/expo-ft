"""Exercise the real round driver and rollout workers with CPU JAX and tiny fakes."""
import copy
import threading
import time
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from expo_ft.env.contract import MODEL_KEYS
from train_multi_robot import training_rounds


class Env:
    def __init__(self, slot, length, events, reset_barrier=None):
        self.slot, self.length, self.events = slot, length, events
        self.reset_barrier = reset_barrier
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.index = 0
        self.events.append(("reset", self.resets, self.slot))
        if self.reset_barrier is not None:
            self.reset_barrier.wait(timeout=5)
        return self.get_observation()

    def get_observation(self):
        value = np.array([self.slot * 1000 + self.resets * 100 + self.index])
        return dict.fromkeys(MODEL_KEYS, value)

    def step(self, action):
        self.index += 1
        return action, "policy"

    def get_info_for_step(self):
        done = self.index == self.length
        if done:
            self.events.append(("done", self.resets, self.slot))
        return done, bool(self.slot % 2), float(done), float(not done)

    def close(self):
        self.events.append(("close", self.slot))


class Agent:
    def __init__(self, events):
        self.rng = jax.random.PRNGKey(17)
        self.version = 0
        self.events = events
        self.inference = {"active": 0, "max_active": 0}

    def replace(self, **changes):
        result = copy.copy(self)
        result.__dict__.update(changes)
        return result

    def sample_actions(self, observation):
        self.inference["active"] += 1
        self.inference["max_active"] = max(self.inference["max_active"], self.inference["active"])
        self.events.append(("sample", self.version, tuple(np.asarray(self.rng))))
        # Release the GIL so simultaneously ready robot workers contend for inference.
        time.sleep(0.005)
        key, rng = jax.random.split(self.rng)
        actions = jax.random.uniform(key, (2, 1))
        self.inference["active"] -= 1
        return actions, self.replace(rng=rng), {}

    def update(self, agent, batch, utd_ratio, actor_batch):
        assert agent is self
        assert actor_batch == batch["number"]
        self.events.append(("update", self.version, utd_ratio))
        _, rng = jax.random.split(self.rng)
        return self.replace(rng=rng, version=self.version + 1), {"loss": batch["number"]}


class Batches:
    def __init__(self, events):
        self.events = events
        self.episodes = []
        self.replay_buffer = [None] * 3  # Seeded demonstrations.
        self.calls = 0
        self.combine_keys = []

    def on_episode_start(self):
        self.current = []

    def insert_transition(self, transition):
        self.current.append(transition)
        self.replay_buffer.append(transition)

    def on_episode_done(self, success):
        self.episodes.append((self.current, success))
        self.events.append(("inserted", len(self.episodes)))

    def next_batch(self, rng):
        self.calls += 1
        self.combine_keys.append(tuple(np.asarray(rng)))
        self.events.append(("batch", len(self.episodes)))
        _, rng = jax.random.split(rng)
        return {"number": self.calls}, self.calls, rng


def arguments(**overrides):
    return SimpleNamespace(**dict(
        max_steps=10, replan_steps=2, num_updates=2, warmup_episodes=0,
        batch_size=1, utd_ratio=7, config_task=SimpleNamespace(control_hz=100000),
    ) | overrides)


def initial_state():
    return dict(round=0, steps=0, episodes=0,
                combine_rng=np.asarray(jax.random.PRNGKey(29)).tolist())


@pytest.mark.parametrize("num_robot", [1, 3])
def test_complete_round_barrier_and_fixed_updates_for_one_or_many_robots(num_robot):
    events = []
    envs = [Env(slot, slot + 2, events) for slot in range(num_robot)]
    batches = Batches(events)
    round_steps = sum(env.length for env in envs)
    args = arguments(max_steps=2 * round_steps)
    rounds = list(training_rounds(args, Agent(events), batches, envs, initial_state(), None))

    assert [item[3]["updates"] for item in rounds] == [2, 2]
    assert batches.calls == 4  # K per round, independent of the number of robots.
    assert rounds[-1][0].version == 4
    assert [item[2]["steps"] for item in rounds] == [round_steps, 2 * round_steps]
    assert [item[2]["episodes"] for item in rounds] == [num_robot, 2 * num_robot]
    for round_id in (1, 2):
        done_positions = [i for i, event in enumerate(events)
                          if event[0] == "done" and event[1] == round_id]
        batch_positions = [i for i, event in enumerate(events)
                           if event == ("batch", round_id * num_robot)]
        assert len(done_positions) == num_robot
        assert len(batch_positions) == 2
        assert max(done_positions) < min(batch_positions)
        assert sum(event[0] == "inserted" for event in events[:min(batch_positions)]) == round_id * num_robot
    first_updates = [i for i, event in enumerate(events) if event[0] == "update"][:2]
    second_resets = [i for i, event in enumerate(events) if event[0] == "reset" and event[1] == 2]
    assert max(first_updates) < min(second_resets)
    samples_per_round = sum((env.length + 1) // 2 for env in envs)
    assert [event[1] for event in events if event[0] == "sample"] == (
        [0] * samples_per_round + [2] * samples_per_round)
    assert [event[2] for event in events if event[0] == "update"] == [7] * 4
    for episode_id, (rows, success) in enumerate(batches.episodes):
        slot = episode_id % num_robot
        assert len(rows) == envs[slot].length
        assert success == bool(slot % 2)
        assert [row["dones"] for row in rows] == [False] * (len(rows) - 1) + [True]
        assert all(int(row["observations"]["cartesian_position"][0]) // 1000 == slot for row in rows)


def test_warmup_counts_aggregate_episodes_after_the_whole_round():
    events = []
    envs = [Env(slot, 1, events) for slot in range(3)]
    batches = Batches(events)
    args = arguments(max_steps=6, warmup_episodes=4)
    rounds = list(training_rounds(args, Agent(events), batches, envs, initial_state(), None))

    assert [item[3]["updates"] for item in rounds] == [0, 2]
    assert [event for event in events if event[0] == "batch"] == [("batch", 6)] * 2
    assert [event[1] for event in events if event[0] == "sample"] == [0] * 6


def test_warmup_also_waits_for_aggregate_transition_count():
    events = []
    envs = [Env(slot, 2, events) for slot in range(2)]
    batches = Batches(events)
    args = arguments(max_steps=8, batch_size=7)
    rounds = list(training_rounds(args, Agent(events), batches, envs, initial_state(), None))

    assert [item[3]["updates"] for item in rounds] == [0, 2]
    assert [event for event in events if event[0] == "batch"] == [("batch", 4)] * 2


def test_updates_wait_until_replay_has_a_complete_sampling_window():
    events = []
    envs = [Env(slot, 1, events) for slot in range(2)]
    batches = Batches(events)
    batches.replay_buffer.clear()
    args = arguments(max_steps=4, replan_steps=3)
    rounds = list(training_rounds(args, Agent(events), batches, envs, initial_state(), None))

    assert [item[3]["updates"] for item in rounds] == [0, 2]
    assert [event for event in events if event[0] == "batch"] == [("batch", 4)] * 2


def test_concurrent_inference_advances_one_shared_rng_without_overlap():
    events = []
    barrier = threading.Barrier(4)
    envs = [Env(slot, 2, events, barrier) for slot in range(4)]
    agent = Agent(events)
    args = arguments(max_steps=8, replan_steps=1, num_updates=1)
    final_agent, _, state, _ = next(training_rounds(args, agent, Batches(events), envs, initial_state(), None))

    expected_rng = agent.rng
    expected_keys = []
    for _ in range(8):
        expected_keys.append(tuple(np.asarray(expected_rng)))
        _, expected_rng = jax.random.split(expected_rng)
    _, expected_rng = jax.random.split(expected_rng)  # The single learner update.
    assert [event[2] for event in events if event[0] == "sample"] == expected_keys
    assert final_agent.inference["max_active"] == 1
    np.testing.assert_array_equal(final_agent.rng, expected_rng)
    assert state["steps"] == 8


def test_resume_state_advances_to_complete_round_then_stops():
    events = []
    env = Env(0, 3, events)
    batches = Batches(events)
    state = initial_state() | dict(round=7, steps=10, episodes=9)
    before = copy.deepcopy(state)
    args = arguments(max_steps=12)
    rounds = training_rounds(args, Agent(events), batches, [env], state, None)
    agent, episodes, resumed, metrics = next(rounds)

    assert state == before
    assert (resumed["round"], resumed["steps"], resumed["episodes"]) == (8, 13, 10)
    assert len(episodes[0]["transitions"]) == 3
    assert metrics["updates"] == 2
    assert batches.combine_keys[0] == tuple(state["combine_rng"])
    expected_rng = np.asarray(state["combine_rng"], dtype=np.uint32)
    for _ in range(2):
        _, expected_rng = jax.random.split(expected_rng)
    np.testing.assert_array_equal(resumed["combine_rng"], expected_rng)
    assert list(rounds) == []
    assert list(training_rounds(args, agent, batches, [env], resumed, None)) == []
    assert env.resets == 1


def test_zero_updates_keeps_collecting_without_sampling_batches():
    events = []
    env = Env(0, 1, events)
    batches = Batches(events)
    args = arguments(max_steps=2, num_updates=0)
    rounds = list(training_rounds(args, Agent(events), batches, [env], initial_state(), None))

    assert len(rounds) == 2
    assert batches.calls == 0
    assert rounds[-1][2]["combine_rng"] == initial_state()["combine_rng"]
    assert rounds[-1][0].version == 0
