"""Exercise the real round driver and rollout workers with CPU JAX and tiny fakes."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
import subprocess
import sys
import threading
import time
import types
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from expo_ft.env.contract import EpisodeStartCancelled, MODEL_KEYS
from expo_ft.env.training_dashboard import TrainingDashboard, TrainingStopped
import train_multi_robot as trainer
from train_multi_robot import restore_round, save_round, training_rounds


class Env:
    def __init__(self, slot, length, events, reset_barrier=None):
        self.slot, self.length, self.events = slot, length, events
        self.reset_barrier = reset_barrier
        self.resets = 0
        self.closed = threading.Event()

    def reset_only(self):
        self.resets += 1
        self.index = 0
        self.events.append(("reset", self.resets, self.slot))
        if self.reset_barrier is not None:
            self.reset_barrier.wait(timeout=5)
        self.events.append(("reset_done", self.resets, self.slot))
        return {"state": "ready"}

    def start_episode(self):
        self.events.append(("start", self.resets, self.slot))
        return self.get_observation()

    def get_observation(self):
        self.events.append(("observe", self.resets, self.slot, self.index))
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
        self.closed.set()


class Agent:
    def __init__(self, events):
        self.rng = jax.random.PRNGKey(17)
        self.version = 0
        self.events = events
        self.inference = {"active": 0, "max_active": 0}

    @property
    def critic(self):
        return SimpleNamespace(step=self.version)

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

    def block_until_ready(self):
        self.events.append(("ready", self.version))
        return self

    def cache_infer_params(self):
        return self


class Buffer(list):
    def __init__(self, batches=None, replan_steps=2):
        super().__init__([None] * 3)  # Seeded demonstrations.
        self.rng = jax.random.PRNGKey(37)
        self.batches = batches
        self.replan_steps = replan_steps

    def num_eligible(self):
        return max(0, len(self) - self.replan_steps)

    def insert_episode(self, episode):
        self.extend(episode["transitions"])
        self.batches.episodes.append((episode["transitions"], episode["success"]))
        self.batches.events.append(("inserted", len(self.batches.episodes)))


class Batches:
    def __init__(self, events, num_robot=2, replan_steps=2):
        self.events = events
        self.episodes = []
        self.replay_buffers = [Buffer(self, replan_steps) for _ in range(num_robot)]
        self.robot_rng = np.random.default_rng(42)
        self.offline_replay_buffer = Buffer()
        self.calls = 0
        self.combine_keys = []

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
        rollout_dashboard=False, rollout_mode="auto", offline_ratio=0, robot_dataset_path=[], robot_ids=[0, 1],
    ) | overrides)


def initial_state():
    return dict(round=0, steps=0, episodes=0,
                combine_rng=np.asarray(jax.random.PRNGKey(29)).tolist())


@pytest.mark.parametrize("field, value", [("action_space", "cartesian_position"), ("gripper_action_space", "position")])
def test_reject_position_tasks_before_creating_run(tmp_path, field, value):
    from configs.task import pick

    task = pick.get_config()
    task[field] = value
    with pytest.raises(ValueError, match="Cartesian velocity and gripper velocity"):
        trainer.training_settings(arguments(config_task=task), tmp_path / "run", (), None)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("robot_ids", [[1], [0, 1], [1, 0]])
def test_resume_checks_only_participating_camera_views(tmp_path, monkeypatch, robot_ids):
    from ml_collections import ConfigDict
    from configs.task import pick
    from expo_ft.env import contract

    args = arguments(config=ConfigDict(), config_task=pick.get_config(), robot_ids=robot_ids,
                     replay_capacity=200, num_data=0, seed=42, dataset_path="demo", resume=False)
    run = tmp_path / "run"
    settings = trainer.training_settings(args, run, (), None)
    path = run / "settings.json"
    assert json.loads(path.read_text()) == settings
    assert settings["robot_ids"] == robot_ids
    assert "num_robot" not in settings
    args.resume = True
    assert trainer.training_settings(args, run, (), None) == settings
    if 0 in robot_ids:
        (tmp_path / "robot-0.json").write_bytes((contract.ROBOT_DIR / "robot-0.json").read_bytes())
    robot = json.loads((contract.ROBOT_DIR / "robot-1.json").read_text())
    monkeypatch.setattr(contract, "ROBOT_DIR", tmp_path)
    profile = tmp_path / "robot-1.json"
    profile.write_text(json.dumps(robot))
    assert trainer.training_settings(args, run, (), None) == settings
    for change in (dict(side_camera_id="29838012_right"),
                   dict(wrist_camera_id="123_right", wrist_camera_serial="123", camera_serials=["29838012", "123"])):
        profile.write_text(json.dumps(robot | change))
        with pytest.raises(ValueError, match="camera views"):
            trainer.training_settings(args, run, (), None)
    profile.write_text(json.dumps(robot))
    del settings["camera_views"]
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="camera"):
        trainer.training_settings(args, run, (), None)


@pytest.mark.parametrize("robot_ids,changed", [([0], [1]), ([1], [0]), ([0, 1], [1, 0]), ([1, 0], [0, 1])])
def test_resume_preserves_physical_ids_and_buffer_order(tmp_path, robot_ids, changed):
    from ml_collections import ConfigDict
    from configs.task import pick

    args = arguments(config=ConfigDict(), config_task=pick.get_config(), robot_ids=robot_ids,
                     replay_capacity=200, num_data=0, seed=42, dataset_path="demo", resume=False)
    run = tmp_path / "run"
    settings = trainer.training_settings(args, run, (), None)
    args.resume = True
    args.robot_ids = changed
    with pytest.raises(ValueError, match="ordered robot_ids"):
        trainer.training_settings(args, run, (), None)
    args.robot_ids = robot_ids
    assert trainer.training_settings(args, run, (), None) == settings
    if robot_ids != [1, 0]:
        legacy = dict(settings, num_robot=len(robot_ids))
        del legacy["robot_ids"]
        (run / "settings.json").write_text(json.dumps(legacy))
        assert trainer.training_settings(args, run, (), None) == settings
        args.robot_ids = changed
        with pytest.raises(ValueError, match="ordered robot_ids"):
            trainer.training_settings(args, run, (), None)


@pytest.mark.parametrize("robot_ids,dataset,paths,ratio,expected", [
    ([0, 1], None, ["r0", "r1"], 0, [["r0"], ["r1"]]),
    ([1, 0], None, ["r1", "r0"], 0, [["r1"], ["r0"]]),
    ([1], None, ["r1"], 0, [["r1"]]),
    ([0, 1], "both", [], 0, [["both"], []]),
    ([1, 0], "both", [], 0, [["both"], []]),
    ([1], "both", [], 0, [["both"]]),
    ([0, 1], "both", [], .5, [[], [], ["both"]]),
    ([1, 0], "both", [], .5, [[], [], ["both"]]),
    ([1], "both", [], .5, [[], ["both"]]),
])
def test_demo_routing_and_per_path_limit(monkeypatch, robot_ids, dataset, paths, ratio, expected):
    args = arguments(dataset_path=dataset, robot_dataset_path=paths, offline_ratio=ratio,
                     config=None, config_task=SimpleNamespace(language_instruction="pick"),
                     robot_ids=robot_ids, num_data=20, seed=42, replay_capacity=100)

    def load(path, task, num_data):
        assert num_data == 20
        return [dict(path=path, actions=np.zeros(7))]

    created = []

    resolved, data = object(), object()

    def create(seed, capacity, pi05, data_config, **kwargs):
        assert pi05 is resolved and data_config is data
        assert capacity == 100
        rows = []
        created.append((seed, rows))
        return SimpleNamespace(insert_dataset=lambda data: rows.extend(r["path"] for r in data),
                               num_eligible=lambda: 1)

    monkeypatch.setitem(sys.modules, "expo_ft.data.replay_buffer", SimpleNamespace(create_replay_buffer=create))
    monkeypatch.setitem(sys.modules, "expo_ft.env.droid_utils", SimpleNamespace(process_droid_dataset=load))
    trainer.initialize_replay(args, trainer.demo_paths(args), (), resolved, data)
    assert created == list(zip([42 + i for i in range(len(robot_ids))] + ([42] if ratio else []), expected))


@pytest.mark.parametrize("dataset,paths,ratio", [
    (None, [], 0), (None, ["r0"], 0), (None, ["r0", " "], 0),
    ("both", ["r0", "r1"], 0), (None, ["r0", "r1"], .5),
])
def test_reject_missing_or_conflicting_demo_sources(dataset, paths, ratio):
    with pytest.raises(ValueError, match="robot_dataset_path"):
        trainer.demo_paths(arguments(dataset_path=dataset, robot_dataset_path=paths,
                                     robot_ids=[0, 1], offline_ratio=ratio))


def run_rounds(args, agent, batches, envs, state=None, dashboard=None):
    with ThreadPoolExecutor(max_workers=len(envs)) as workers:
        return list(training_rounds(args, agent, batches, envs, state or initial_state(), None, workers, dashboard))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_nonfinite_update_stops_before_next_update_or_round(bad_value):
    class BadAgent(Agent):
        def update(self, *args):
            agent, info = super().update(*args)
            if self.version == 0:
                info["norms"] = jax.device_put(np.array([1., bad_value]))
            return agent, info

    events = []
    batches = Batches(events, 1)
    with ThreadPoolExecutor(1) as workers:
        rounds = training_rounds(arguments(robot_ids=[0]), BadAgent(events), batches, [Env(0, 1, events)],
                                 initial_state(), None, workers)
        with pytest.raises(FloatingPointError, match="round 1, update 1"):
            next(rounds)  # No round is yielded for checkpointing.
    assert batches.calls == 1
    assert [event[1] for event in events if event[0] == "sample"] == [0]


@pytest.mark.parametrize("kind, value", [("policy", np.nan), ("human", np.inf)])
def test_nonfinite_executed_action_rejects_whole_round(kind, value):
    events = []
    batches = Batches(events)
    envs = [Env(slot, 1, events) for slot in range(2)]
    envs[1].step = lambda command: (np.array([value]), kind)
    with pytest.raises(ValueError, match="nonfinite executed action"):
        run_rounds(arguments(), Agent(events), batches, envs)
    assert not batches.episodes and not batches.calls
    assert all(env.closed.is_set() for env in envs)


@pytest.mark.parametrize("robot_ids", [[0], [1], [0, 1], [1, 0]])
def test_complete_round_barrier_and_fixed_updates_for_selected_robots(robot_ids):
    num_robot = len(robot_ids)
    events = []
    envs = [Env(robot_id, robot_id + 2, events) for robot_id in robot_ids]
    batches = Batches(events, num_robot)
    round_steps = sum(env.length for env in envs)
    args = arguments(max_steps=2 * round_steps, robot_ids=robot_ids)
    rounds = run_rounds(args, Agent(events), batches, envs)

    assert [item[3]["updates"] for item in rounds] == [2, 2]
    assert batches.calls == 4  # K per round, independent of the number of robots.
    assert rounds[-1][0].version == 4
    metrics = rounds[-1][3]
    assert {key.split('/')[0] for key in metrics if key.startswith('robot')} == {
        f"robot{robot_id}" for robot_id in robot_ids}
    for robot_id in robot_ids:
        assert metrics[f"robot{robot_id}/success"] == bool(robot_id % 2)
        assert metrics[f"robot{robot_id}/steps"] == robot_id + 2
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
    for round_id in (1, 2):
        resets_done = [i for i, event in enumerate(events) if event[0] == "reset_done" and event[1] == round_id]
        starts = [i for i, event in enumerate(events) if event[0] == "start" and event[1] == round_id]
        assert max(resets_done) < min(starts)
    assert events.index(("ready", 2)) < events.index(("start", 2, robot_ids[0]))
    assert all(env.resets == 2 for env in envs)  # No reset after the final round.
    samples_per_round = sum((env.length + 1) // 2 for env in envs)
    assert [event[1] for event in events if event[0] == "sample"] == (
        [0] * samples_per_round + [2] * samples_per_round)
    assert [event[2] for event in events if event[0] == "update"] == [7] * 4
    for episode_id, (rows, success) in enumerate(batches.episodes):
        slot = episode_id % num_robot
        assert len(rows) == envs[slot].length
        assert success == bool(robot_ids[slot] % 2)
        assert [row["dones"] for row in rows] == [False] * (len(rows) - 1) + [True]
        assert all(int(row["observations"]["cartesian_position"][0]) // 1000 == robot_ids[slot] for row in rows)


@pytest.mark.parametrize("warmup", [0, 1, 10])
def test_warmup_counts_per_robot_including_the_current_round(warmup):
    events = []
    envs = [Env(slot, 1, events) for slot in range(2)]
    batches = Batches(events)
    num_rounds = max(2, warmup)
    args = arguments(max_steps=2 * num_rounds, warmup_episodes=warmup)
    rounds = run_rounds(args, Agent(events), batches, envs)

    assert [item[3]["updates"] for item in rounds] == [2 if r >= warmup else 0 for r in range(1, num_rounds + 1)]
    first_batch = next(event for event in events if event[0] == "batch")
    assert first_batch == ("batch", 2 * max(1, warmup))


def test_warmup_also_waits_for_aggregate_transition_count():
    events = []
    envs = [Env(slot, 2, events) for slot in range(2)]
    batches = Batches(events)
    args = arguments(max_steps=8, batch_size=7)
    rounds = run_rounds(args, Agent(events), batches, envs)

    assert [item[3]["updates"] for item in rounds] == [0, 2]
    assert [event for event in events if event[0] == "batch"] == [("batch", 4)] * 2


def test_updates_wait_until_replay_has_a_complete_sampling_window():
    events = []
    envs = [Env(0, 1, events), Env(1, 3, events)]
    batches = Batches(events, replan_steps=3)
    for buffer in batches.replay_buffers:
        buffer.clear()
    args = arguments(max_steps=8, replan_steps=3)
    rounds = run_rounds(args, Agent(events), batches, envs)

    assert [item[3]["updates"] for item in rounds] == [0, 2]
    assert [event for event in events if event[0] == "batch"] == [("batch", 4)] * 2


def test_concurrent_inference_advances_one_shared_rng_without_overlap():
    events = []
    barrier = threading.Barrier(2)
    envs = [Env(slot, 4, events, barrier) for slot in range(2)]
    agent = Agent(events)
    args = arguments(max_steps=8, replan_steps=1, num_updates=1)
    final_agent, _, state, _ = run_rounds(args, agent, Batches(events, 2), envs)[0]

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
    batches = Batches(events, 1)
    state = initial_state() | dict(round=7, steps=10, episodes=9)
    before = copy.deepcopy(state)
    args = arguments(max_steps=12, robot_ids=[0])
    rounds = run_rounds(args, Agent(events), batches, [env], state)
    agent, episodes, resumed, metrics = rounds[0]

    assert state == before
    assert (resumed["round"], resumed["steps"], resumed["episodes"]) == (8, 13, 10)
    assert len(episodes[0]["transitions"]) == 3
    assert metrics["updates"] == 2
    assert batches.combine_keys[0] == tuple(state["combine_rng"])
    expected_rng = np.asarray(state["combine_rng"], dtype=np.uint32)
    for _ in range(2):
        _, expected_rng = jax.random.split(expected_rng)
    np.testing.assert_array_equal(resumed["combine_rng"], expected_rng)
    assert len(rounds) == 1
    assert run_rounds(args, agent, batches, [env], resumed) == []
    assert env.resets == 1


def test_zero_updates_keeps_collecting_without_sampling_batches():
    events = []
    env = Env(0, 1, events)
    batches = Batches(events, 1)
    args = arguments(max_steps=2, num_updates=0, robot_ids=[0])
    rounds = run_rounds(args, Agent(events), batches, [env])

    assert len(rounds) == 2
    assert batches.calls == 0
    assert rounds[-1][2]["combine_rng"] == initial_state()["combine_rng"]
    assert rounds[-1][0].version == 0


@pytest.mark.parametrize("successes,human_indices,expected", [
    ((True, True), ((), ()), (0, 0, 1, 1, 0, 0, 1)),
    ((True, True), ((0,), ()), (1, 0, 0, 1, 1 / 6, 0.5, 0.5)),
    ((False, True), ((), (1, 3)), (0, 1, 0, 0, 2 / 6, 0.5, 0)),
])
def test_round_interventions_include_warmup_and_weight_steps_by_episode_length(
        monkeypatch, successes, human_indices, expected):
    events = []
    episodes = [dict(success=success, rollout_hz=15, control_steps=length,
                     transitions=[dict(is_hil=i in human) for i in range(length)])
                for success, human, length in zip(successes, human_indices, (2, 4))]
    monkeypatch.setattr(trainer, "collect_round", lambda *args, **kwargs: episodes)
    envs = [Env(slot, length, events) for slot, length in enumerate((2, 4))]
    metrics = run_rounds(arguments(max_steps=6, warmup_episodes=10),
                         Agent(events), Batches(events), envs)[0][3]

    assert metrics["updates"] == 0
    keys = ("robot0/had_intervention", "robot1/had_intervention",
            "robot0/success_without_intervention", "robot1/success_without_intervention",
            "training/intervention_rate", "training/had_intervention",
            "training/success_without_intervention")
    assert tuple(metrics[key] for key in keys) == pytest.approx(expected)


def test_reset_overlaps_updates_but_initial_observation_waits_for_both():
    events = []
    reset_started = threading.Event()
    update_dispatched = threading.Event()
    compute_ready = threading.Event()

    class SlowReset(Env):
        def reset_only(self):
            if self.resets == 1:
                reset_started.set()
                assert update_dispatched.wait(5), "update did not overlap reset"
            return super().reset_only()

        def start_episode(self):
            if self.resets == 2:
                assert compute_ready.is_set(), "initial observation preceded GPU completion"
            return super().start_episode()

    class DelayedAgent(Agent):
        def update(self, *args):
            if self.version == 0:
                assert reset_started.wait(5), "reset was not launched before updates"
                update_dispatched.set()
            return super().update(*args)

        def block_until_ready(self):
            compute_ready.set()
            return super().block_until_ready()

    envs = [SlowReset(0, 1, events), Env(1, 1, events)]
    run_rounds(arguments(max_steps=4, num_updates=1), DelayedAgent(events), Batches(events), envs)
    first_observations = [i for i, event in enumerate(events)
                          if event[0] == "observe" and event[1] == 2 and event[3] == 0]
    assert len(first_observations) == 2
    assert events.index(("ready", 1)) < min(first_observations)
    assert all(events.index(("reset_done", 2, slot)) < min(first_observations) for slot in range(2))


def test_dashboard_drains_input_before_round_and_individual_ready():
    ui = TrainingDashboard([0, 1], 10, "manual")
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb"), os.fdopen(writer, "wb", buffering=0) as keys:
        ui._fd = reader
        keys.write(b"0 1rt")
        ui.ready(1, [{"state": "ready"}] * 2)
        assert [r.status for r in ui.robots] == ["READY", "READY"]

        ui.handle_key("r")
        with ThreadPoolExecutor(max_workers=1) as worker:
            try:
                # Both start keys arrive while robot0 is resetting. Only robot1 is READY.
                def reset():
                    keys.write(b"01")
                    return {"state": "ready"}
                start = worker.submit(ui.wait_for_start, 0, reset)
                with ui.condition:
                    assert ui.condition.wait_for(lambda: ui.robots[1].status == "STARTING", timeout=2)
                    assert ui.robots[0].status == "READY"
                ui.handle_key("0")
                assert start.result(timeout=2) is ui.robots[0]
            finally:
                ui.stop()


def test_dashboard_skips_split_escape_sequences_and_stops_on_eof():
    ui = TrainingDashboard([0, 1], 10, "manual")
    ui.ready(1, [{"state": "ready"}] * 2)
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb"), ui.condition:
        ui._fd = reader
        with os.fdopen(writer, "wb", buffering=0) as keys:
            for chunk in (b"\x1b[1~\x1b[1;9D\x1b[", b"1;5A\x1bO", b"1P\x1b[20",
                          b"0~01 m rt q\x1b[201~"):
                keys.write(chunk)
                ui._read_pending()
                assert [r.status for r in ui.robots] == ["READY", "READY"]
                assert not ui.auto and not ui.stopped.is_set()
            keys.write(b"1")
            ui._read_pending()
            assert [r.status for r in ui.robots] == ["READY", "STARTING"]
            for byte in "ㄹ".encode():
                keys.write(bytes([byte]))
                ui._read_pending()
            assert [r.status for r in ui.robots] == ["READY", "DISCARDING"]
            assert ui.wait_for_start(1, None).stopped.is_set()
        ui._read_pending()
        assert ui.stopped.is_set()


def test_training_dashboard_starts_independently_and_waits_for_the_round():
    events = []
    ui = TrainingDashboard([0, 1], 10, "manual")
    batches = Batches(events)
    resetting, release, updated = threading.Event(), threading.Event(), threading.Event()

    class Arm(Env):
        def reset_only(self):
            if self.slot == 1 and self.resets == 1:
                resetting.set()
                assert release.wait(5)
            return super().reset_only()

        def step(self, action):
            super().step(action)
            return action, "human" if self.index == 1 else "policy"

    class Learner(Agent):
        def update(self, *args):
            ui.handle_key(" ")
            updated.set()
            return super().update(*args)

    def wait_for(statuses):
        deadline = time.monotonic() + 5
        while [r.status for r in ui.robots] != statuses:
            assert time.monotonic() < deadline, ui.lines()
            time.sleep(0.005)

    envs = [Arm(i, 3, events) for i in range(2)]
    with ThreadPoolExecutor(max_workers=1) as driver:
        run = driver.submit(run_rounds, arguments(max_steps=8), Learner(events), batches, envs, dashboard=ui)
        try:
            wait_for(["READY", "READY"])
            ui.handle_key("t")
            assert resetting.wait(5)
            ui.handle_key("1")
            ui.handle_key("0")
            wait_for(["DONE", "RESETTING"])
            assert ui.robots[0].human == 1
            assert not batches.episodes and not updated.is_set()
            release.set()
            wait_for(["DONE", "READY"])
            assert not any(e[0] == "observe" and e[2] == 1 for e in events)
            ui.handle_key("m")  # Auto starts robot1, then switch back for round two.
            ui.handle_key("m")
            assert updated.wait(5)
            wait_for(["READY", "READY"])
            assert all(r.steps == 0 and not r.step_times for r in ui.robots)
            assert len(batches.episodes) == 2
            ui.handle_key(" ")
            rounds = run.result(timeout=5)
        finally:
            release.set()
            ui.stop()
    assert [env.resets for env in envs] == [2, 3]
    assert [r.steps for r in ui.robots] == [3, 3]
    assert [r.transitions for r in ui.robots] == [4, 4]
    assert [state["steps"] for _, _, state, _ in rounds] == [4, 8]
    assert all(len(rows) == 2 for rows, _ in batches.episodes)
    for *_, metrics in rounds:
        assert metrics["robot0/steps"] == 3
        assert metrics["robot0/intervention_rate"] == metrics["training/intervention_rate"] == 1 / 3
    assert [r.successes for r in ui.robots] == [0, 2]
    assert [metrics["updates"] for *_, metrics in rounds] == [2, 2]


@pytest.mark.parametrize("mode,issue", [
    ("manual", "recovered"), ("auto", "recovered"), ("manual", "blocked"), ("auto", "blocked"),
    ("auto", "blocked_reset"),
])
def test_joint_check_cancels_only_one_start_and_keeps_round_intact(mode, issue):
    events = []
    batches = Batches(events)
    ui = TrainingDashboard([0, 1], 10, mode)

    class Arm(Env):
        checks = 0

        def reset_only(self):
            result = super().reset_only()
            if issue == "blocked_reset" and self.resets == 1:
                return {"state": "blocked", "message": "reset mismatch"}
            return result

        def start_episode(self):
            self.checks += 1
            if self.checks == 1 and issue != "blocked_reset":
                raise EpisodeStartCancelled({"state": issue, "message": "start mismatch"})
            return super().start_episode()

    def wait_for(*statuses):
        deadline = time.monotonic() + 5
        while tuple(robot.status for robot in ui.robots) != statuses:
            assert time.monotonic() < deadline, ui.lines()
            time.sleep(.005)

    arm = Arm(0, 2, events)
    with ThreadPoolExecutor(1) as pool:
        run = pool.submit(run_rounds, arguments(max_steps=4), Agent(events), batches,
                          [arm, Env(1, 2, events)], dashboard=ui)
        try:
            if mode == "manual":
                wait_for("READY", "READY")
                ui.handle_key(" ")
            if issue in ("blocked", "blocked_reset"):
                wait_for("BLOCKED", "DONE")
                ui.handle_key(" ")
                assert ui.robots[0].status == "BLOCKED" and not arm.index
                assert not batches.episodes and not batches.calls
                ui.handle_key("r")
            if mode == "manual":
                wait_for("READY", "DONE")
                assert not arm.index and not batches.episodes
                ui.handle_key("0")
            rounds = run.result(timeout=5)
        finally:
            ui.stop()
    assert arm.resets == (1 if issue == "recovered" else 2)
    assert arm.checks == (1 if issue == "blocked_reset" else 2)
    assert [robot.episodes for robot in ui.robots] == [1, 1]
    assert len(rounds) == 1 and len(batches.episodes) == 2 and batches.calls == 2


def test_discard_during_terminal_observation_retries_only_that_robot():
    events = []
    ui = TrainingDashboard([0, 1], 10, "auto")
    batches = Batches(events)
    pending, release = threading.Event(), threading.Event()

    class Arm(Env):
        def step(self, action):
            super().step(action)
            return action, "human" if self.resets == 1 else "policy"

        def get_observation(self):
            if self.resets == 1 and self.index == self.length:
                pending.set()
                assert release.wait(5)
            return super().get_observation()

        def discard_episode(self, number):
            events.append(("discard", number))

        def reset_only(self):
            result = super().reset_only()
            if self.resets == 2:
                return {"state": "blocked", "message": "reset mismatch"}
            return result

    def wait_for(status):
        deadline = time.monotonic() + 5
        while [r.status for r in ui.robots] != [status, "DONE"]:
            assert time.monotonic() < deadline, ui.lines()
            time.sleep(.005)

    envs = [Arm(0, 2, events), Env(1, 2, events)]
    state = initial_state() | dict(round=7, steps=30, episodes=14)
    with ThreadPoolExecutor(1) as pool:
        run = pool.submit(run_rounds, arguments(max_steps=34), Agent(events), batches, envs, state, ui)
        try:
            assert pending.wait(5)
            wait_for("HUMAN")
            ui.handle_key("F")  # DONE cannot be undone in training.
            assert ui.auto
            ui.handle_key("D")
            assert not ui.auto and ui.robots[0].status == "DISCARDING"
            release.set()
            wait_for("BLOCKED")
            assert events.index(("discard", 8)) < events.index(("reset", 2, 0))
            ui.handle_key("ㄱ")
            wait_for("READY")
            assert ui.robots[0].steps == ui.robots[0].human == ui.robots[0].episodes == 0
            assert not batches.episodes and not batches.calls
            ui.handle_key("0")
            [(agent, episodes, state, metrics)] = run.result(timeout=5)
        finally:
            release.set()
            ui.stop()
    assert [env.resets for env in envs] == [3, 1]
    assert (state["round"], state["steps"], state["episodes"]) == (8, 34, 16)
    assert [r.transitions for r in ui.robots] == [2, 2]
    assert metrics["training/had_intervention"] == 0
    assert {e[1] for e in events if e[0] == "sample"} == {0}
    assert len(episodes) == len(batches.episodes) == 2
    assert agent.version == batches.calls == 2


def test_headless_block_waits_for_peer_and_never_inserts_partial_round():
    class Blocked(Env):
        def start_episode(self):
            raise EpisodeStartCancelled({"state": "blocked", "message": "joint check failed"})

    events = []
    batches = Batches(events)
    envs = [Blocked(0, 2, events), Env(1, 2, events)]
    with pytest.raises(EpisodeStartCancelled, match="joint check failed"):
        run_rounds(arguments(), Agent(events), batches, envs)
    assert ("done", 1, 1) in events
    assert not batches.episodes and not batches.calls


def test_quit_finishes_requested_discard_without_another_reset():
    ui = TrainingDashboard([0, 1], 10, "auto")
    events = []
    batches = Batches(events)
    entered = threading.Barrier(2)

    class Arm(Env):
        def start_episode(self):
            entered.wait(timeout=5)
            if self.slot == 0:
                ui.handle_key("d")
                ui.handle_key("q")
            assert envs[1].closed.wait(3)
            return super().start_episode()

        def discard_episode(self, number):
            assert not self.closed.is_set()
            events.append(("discard", number, self.slot))

    envs = [Arm(i, 2, events) for i in range(2)]
    with pytest.raises(TrainingStopped):
        run_rounds(arguments(), Agent(events), batches, envs, dashboard=ui)
    assert [event for event in events if event[0] == "discard"] == [("discard", 1, 0)]
    assert all(env.closed.is_set() and env.resets == 1 for env in envs)
    assert not batches.episodes and not batches.calls


@pytest.mark.parametrize("failure", [False, True])
def test_dashboard_quit_or_reset_error_wakes_idle_and_blocked_workers(failure):
    events = []
    ui = TrainingDashboard([0, 1], 10, "manual")
    batches = Batches(events)
    blocked = threading.Event()

    class Arm(Env):
        def start_episode(self):
            blocked.set()
            assert self.closed.wait(5)
            raise OSError("closed")

        def reset_only(self):
            if self.resets:
                raise RuntimeError("manual reset failed")
            return super().reset_only()

    envs = [Arm(i, 2, events) for i in range(2)]
    with ThreadPoolExecutor(max_workers=1) as driver:
        run = driver.submit(run_rounds, arguments(), Agent(events), batches, envs, dashboard=ui)
        try:
            deadline = time.monotonic() + 5
            while ui.robots[0].status != "READY":
                assert time.monotonic() < deadline
                time.sleep(0.005)
            ui.handle_key("0")
            assert blocked.wait(5)
            if failure:
                ui.handle_key("t")
                with pytest.raises(RuntimeError, match="manual reset failed"):
                    run.result(timeout=5)
            else:
                ui.handle_key("q")
                with pytest.raises(TrainingStopped):
                    run.result(timeout=5)
        finally:
            ui.stop()
    assert all(env.closed.is_set() for env in envs)
    assert not batches.episodes and not batches.calls


@pytest.mark.parametrize("warmup, updates, policy_step", [(10, 2, 0), (0, 0, 0), (1, 2, 4)])
def test_dashboard_policy_step_survives_resume(tmp_path, warmup, updates, policy_step):
    events = []
    ui = TrainingDashboard([0, 1], 10, "auto")
    args = arguments(max_steps=4, warmup_episodes=warmup, num_updates=updates)
    batches = Batches(events)
    envs = [Env(i, 2, events) for i in range(2)]
    (agent, episodes, state, _), = run_rounds(args, Agent(events), batches, envs, dashboard=ui)
    manager = SimpleNamespace(all_steps=lambda: [4], wait_until_finished=lambda: None)
    save_round(args, manager, agent, batches, episodes, state, tmp_path, lambda *_: None)
    restored = TrainingDashboard([0, 1], 10, "manual")
    restore_round(manager, Agent(events), Batches(events), tmp_path, lambda *_, step: agent, restored)
    assert restored.policy_step == ui.policy_step == policy_step


def test_transition_checkpoint_crossings_and_real_record_restore(tmp_path):
    events = []
    checkpoints = tmp_path / "checkpoints"
    records = tmp_path / "episodes"
    checkpoints.mkdir()
    records.mkdir()
    save_request = checkpoints / "save.request"
    saved = []

    class Manager:
        def all_steps(self):
            return [int(path.stem) for path in checkpoints.glob("*.json")]

        def wait_until_finished(self):
            if saved[-1] in (8, 25):
                assert save_request.is_file()  # Acknowledge only after the model finishes saving.
            events.append("saved")

    manager = Manager()

    def save_model(manager, agent, step):
        metadata = json.loads((records / f"step-{step:012d}.json").read_text())
        assert (records / f"{metadata['round']:08d}.pkl").exists()
        (checkpoints / f"{step}.json").write_text(json.dumps(dict(version=agent.version)))
        saved.append(step)

    def restore_model(manager, agent, step):
        return agent.replace(**json.loads((checkpoints / f"{step}.json").read_text()))

    def persist(round_id, previous, total, batches, args):
        count = total - previous
        episodes = [dict(success=bool(slot), rollout_hz=15.0,
                         transitions=[dict(round=round_id, slot=slot, index=i)
                                      for i in range(length)])
                    for slot, length in enumerate((count // 2, count - count // 2))]
        for slot, (buffer, episode) in enumerate(zip(batches.replay_buffers, episodes)):
            buffer.insert_episode(episode)
            buffer.rng = jax.random.PRNGKey(total + 100 + slot)
        batches.robot_rng.permutation(total)
        batches.offline_replay_buffer.rng = jax.random.PRNGKey(total + 200)
        state = dict(round=round_id, steps=total, episodes=2 * round_id,
                     combine_rng=np.asarray(jax.random.PRNGKey(total + 300)).tolist())
        save_round(args, manager, Agent(events).replace(version=round_id), batches,
                   episodes, state, records, save_model)
        return state

    args = arguments(max_steps=50, checkpoint_interval=10)
    batches = Batches(events)
    previous = 0
    for round_id, total in enumerate((4, 8, 25, 27), 1):
        if total in (8, 25):
            save_request.touch()
            args.checkpoint_interval = 0 if total == 8 else 10
        state = persist(round_id, previous, total, batches, args)
        assert not save_request.exists()
        if total == 25:
            checkpoint_state = copy.deepcopy(state)
        previous = total
    assert saved == [8, 25]  # Manual saves work with interval=0 and coalesce with interval saves.

    restored_batches = Batches(events)
    ui = TrainingDashboard([0, 1], 10, "manual")
    agent, state = restore_round(manager, Agent(events), restored_batches, records, restore_model, ui)
    assert [(r.episodes, r.successes, r.last, r.transitions) for r in ui.robots] == [
        (3, 0, "FAIL", 12), (3, 3, "SUCCESS", 13)]
    assert (ui.round, ui.policy_step) == (3, 25)
    assert agent.version == 3
    assert state == checkpoint_state
    assert len(restored_batches.episodes) == 6
    assert [len(b) for b in restored_batches.replay_buffers] == [3 + 12, 3 + 13]
    for slot, buffer in enumerate(restored_batches.replay_buffers):
        assert all(row["round"] <= 3 and row["slot"] == slot for row in buffer[3:])
        np.testing.assert_array_equal(buffer.rng, state["replay_rngs"][slot])
    assert restored_batches.robot_rng.bit_generator.state == state["robot_rng"]
    np.testing.assert_array_equal(restored_batches.offline_replay_buffer.rng, state["offline_rng"])

    # Replace the uncheckpointed round, continue fixed step thresholds, save the final tail.
    args.max_steps = 37
    persist(4, 25, 29, restored_batches, args)
    persist(5, 29, 35, restored_batches, args)
    persist(6, 35, 37, restored_batches, args)
    assert saved == [8, 25, 35, 37]
    final_batches = Batches(events)
    _, final_state = restore_round(manager, agent, final_batches, records, restore_model)
    assert (final_state["round"], final_state["steps"]) == (6, 37)
    assert sum(map(len, final_batches.replay_buffers)) == 6 + 37
    assert [len(rows) for rows, _ in final_batches.episodes[6:8]] == [2, 2]


@pytest.mark.parametrize("fault", ["save", "wait"])
def test_failed_manual_checkpoint_keeps_request(tmp_path, fault):
    records = tmp_path / "episodes"
    records.mkdir()
    request = tmp_path / "checkpoints" / "save.request"
    request.parent.mkdir()
    request.touch()

    def save_model(*args):
        if fault == "save":
            raise RuntimeError("save failed")

    def wait():
        raise RuntimeError("wait failed")

    episodes = [dict(success=False, transitions=[dict(is_hil=False)])]
    state = initial_state() | dict(round=1, steps=1, episodes=1)
    with pytest.raises(RuntimeError, match=f"{fault} failed"):
        save_round(arguments(checkpoint_interval=0), SimpleNamespace(wait_until_finished=wait),
                   Agent([]), Batches([]), episodes, state, records, save_model)
    assert request.is_file()


@pytest.mark.parametrize("robot_ids", [[0], [1], [0, 1], [1, 0]])
@pytest.mark.parametrize("fault", ["reset", "update", "persistence"])
def test_main_closes_connections_before_joining_resets_on_failures(monkeypatch, tmp_path, fault, robot_ids):
    from ml_collections import ConfigDict

    events = []
    blocked = threading.Event()
    failure = RuntimeError(f"{fault} failed")

    class FaultEnv(Env):
        def reset_only(self):
            if fault == "reset" and self.resets == 0 and self.slot == robot_ids[-1]:
                if len(robot_ids) > 1:
                    assert blocked.wait(5)
                raise failure
            target = 0 if fault == "reset" else 1
            if self.resets == target and self.slot == robot_ids[0]:
                blocked.set()
                assert self.closed.wait(5), "reset executor joined before sockets were closed"
                events.append(("reset_unblocked", self.slot))
                raise OSError("connection closed")
            return super().reset_only()

        def close(self):
            super().close()
            if self.slot == robot_ids[0]:
                raise OSError("close error must not prevent peer cleanup")

    class FaultAgent(Agent):
        def update(self, *args):
            if fault == "update":
                assert blocked.wait(5)
                raise failure
            return super().update(*args)

    envs = {robot_id: FaultEnv(robot_id, 1, events) for robot_id in robot_ids}
    batches = Batches(events, len(robot_ids))
    manager = SimpleNamespace(close=lambda: events.append("manager_closed"))
    from configs.task import pick
    task = pick.get_config()
    task.control_hz = 100000
    task.auto_reset_steps = 10
    task.critic_camera_keys = []
    args = arguments(max_steps=8, num_updates=1, robot_ids=robot_ids, fsdp_devices=1,
                     rpc_timeout=1, replay_capacity=32, offline_ratio=0, num_data=0,
                     output_dir=str(tmp_path), run_name="fault", project_name="test", resume=False,
                     seed=42, dataset_path="demos", client_host="localhost", client_port=8102,
                     checkpoint_interval=10,
                     config=ConfigDict(dict(model_cls="EXPOLearner")),
                     config_task=task)
    monkeypatch.setattr(trainer, "FLAGS", args)

    def module(name, **attributes):
        value = types.ModuleType(name)
        value.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, value)

    def make_buffer(**kwargs):
        buffer = Buffer()
        buffer.dataset_dict = dict(state=np.zeros((1, 2)), actions=np.zeros((1, 2, 2)))
        buffer.insert_dataset = buffer.extend
        buffer.convert_to_critic_format = lambda example: (np.zeros((1, 2, 2, 3)),
                                                           example["state"], example["actions"])
        return buffer

    # The real main owns executor/persistence cleanup; only expensive model setup is replaced.
    module("wandb", config=SimpleNamespace(update=lambda *a, **k: None), log=lambda *a, **k: None)
    module("expo_ft.agents", initialize_checkpoint_dir=lambda *a, **k: (manager, False))
    module("expo_ft.agents.alg.batch_utils", CRITIC_CAMERA_KEYS=())
    module("expo_ft.agents.alg.expo_ft", load_agent=lambda *a: FaultAgent(events),
           restore_checkpoint=None, save_checkpoint=None)
    module("expo_ft.agents.vla.pi05", build_pi05=lambda *a: (
        SimpleNamespace(data_config=None), None, None, {}, {"action_horizon": 2}))
    module("expo_ft.data.batch_processor", BatchProcessor=lambda *a, round_based: batches)
    module("expo_ft.data.replay_buffer", create_replay_buffer=make_buffer, _critic_key_to_storage=lambda key: key)
    module("expo_ft.env.droid_utils", process_droid_dataset=lambda *a, **k: [dict(actions=np.zeros(2))])
    def connect(*, port, env_creation_request, **kwargs):
        saved = json.loads((tmp_path / "fault" / "settings.json").read_text())
        assert saved["robot_ids"] == robot_ids
        slot = port - args.client_port
        assert slot in robot_ids
        assert env_creation_request["expected_robot_id"] == slot
        assert env_creation_request["video_dir"] == str(tmp_path / "fault" / "videos" / f"robot{slot}")
        assert env_creation_request["expected_camera_views"][str(slot)]["wrist_camera_id"] == (
            "15577469_left", "12841040_right")[slot]
        return envs[slot]

    module("expo_ft.env.env_client", EnvClientWrapper=connect)
    module("expo_ft.utils.train_utils", init_logging=lambda: None, init_wandb=lambda *a: None,
           build_pi05_config=lambda _: SimpleNamespace(sft_settings=None),
           set_compilation_cache_dir=lambda *a: None)
    module("openpi")
    module("openpi.training")
    module("openpi.training.sharding", DATA_AXIS="data",
           make_mesh=lambda n: jax.sharding.Mesh(np.asarray(jax.devices()), ("data",)))
    if fault == "persistence":
        def fail_write(*args, **kwargs):
            assert blocked.wait(5)
            raise failure
        monkeypatch.setattr(trainer.pickle, "dump", fail_write)

    with pytest.raises(RuntimeError) as raised:
        trainer.main(None)
    assert raised.value is failure
    assert all(env.closed.is_set() for env in envs.values())
    if fault != "reset" or len(robot_ids) > 1:
        assert events.index(("reset_unblocked", robot_ids[0])) < events.index("manager_closed")


@pytest.mark.parametrize("robot_ids", [[0], [1], [0, 1], [1, 0]])
def test_dashboard_uses_physical_ids_for_labels_and_shortcuts(robot_ids):
    ui = TrainingDashboard(robot_ids, 10, "manual")
    ui.ready(1, [{"state": "ready"}] * len(robot_ids))
    for slot, robot_id in enumerate(robot_ids):
        lines = ui.lines()
        assert any(f"robot{robot_id}  READY" in line for line in lines)
        ui.handle_key("rt"[robot_id])
        assert ui.robots[slot].status == "RESETTING"
        ui.home_checked(slot, {"state": "ready"})
        if len(robot_ids) == 1:
            ui.handle_key(str(1 - robot_id))
            ui.handle_key("rt"[1 - robot_id])
            ui.handle_key("df"[1 - robot_id])
            assert ui.robots[slot].status == "READY"
        ui.handle_key(str(robot_id))
        assert ui.robots[slot].status == "STARTING"
        ui.handle_key("df"[robot_id])
        assert ui.robots[slot].status == "DISCARDING"
        assert not ui.auto
        assert all(other.status == "READY" for other in ui.robots[slot + 1:])


@pytest.mark.parametrize("ids,expected", [
    ([], [0, 1]), (["--robot_ids", "0"], [0]), (["--robot_ids", "1"], [1]),
    (["--robot_ids", "0", "1"], [0, 1]), (["--robot_ids", "1", "0"], [1, 0]),
    (["--robot_ids=1", "0"], [1, 0]),
])
def test_robot_id_flags_preserve_config_overrides(tmp_path, ids, expected):
    config = tmp_path / "config.py"
    config.write_text("from ml_collections import ConfigDict\ndef get_config():\n"
                      "    return ConfigDict(dict(learning_rate=1.0, control_hz=15))\n")
    argv = ["train", f"--config={config}", f"--config_task={config}",
            "--run_name=test", "--replay_capacity=200"]
    argv += ids
    argv += ["--config.learning_rate=0.25", "--config_task.control_hz=20"]
    code = ("import json, sys; import train_multi_robot as train; train.parse_flags(sys.argv); "
            "print(json.dumps([train.FLAGS.robot_ids, train.FLAGS.config.learning_rate, "
            "train.FLAGS.config_task.control_hz]))")
    result = subprocess.run([sys.executable, "-B", "-c", code, *argv[1:]],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [expected, 0.25, 20]


@pytest.mark.parametrize("ids", [[], ["0", "0"], ["1", "1"], ["2"], ["-1"], ["bad"]])
def test_robot_id_flags_reject_invalid_selection(tmp_path, ids):
    from absl import flags
    from absl.testing import flagsaver

    config = tmp_path / "config.py"
    config.write_text("from ml_collections import ConfigDict\ndef get_config():\n    return ConfigDict()\n")
    argv = ["train", f"--config={config}", f"--config_task={config}",
            "--run_name=test", "--replay_capacity=200", "--robot_ids", *ids]
    with flagsaver.flagsaver(), pytest.raises((flags.Error, SystemExit)):
        trainer.FLAGS.unparse_flags()
        trainer.parse_flags(argv)
