"""Use a real duplex byte connection, round driver, sampling lock and learner updates."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
import json
from multiprocessing import Pipe
import threading
from types import SimpleNamespace

from flax import nnx
import jax
import jax.numpy as jnp
from ml_collections import ConfigDict
import numpy as np
import pytest

from configs.task import pick
from expo_ft.agents.alg.expo import EXPOPolicy
from expo_ft.env.training_dashboard import TrainingDashboard, TrainingStopped
from expo_ft.env.contract import expected_camera_views
from expo_ft.split import runner, snapshot
from expo_ft.split.protocol import PeerStopped, Session
from expo_ft.training.collection import Collection
from expo_ft.utils import train_utils
from test_multi_robot_training import Agent, Batches, Env, arguments, initial_state, run_rounds


class Model(Agent):
    actor = SimpleNamespace(train_config=SimpleNamespace(trainable_filter=nnx.Param), infer_sharding=None)
    actor_state = actor_train_state = SimpleNamespace(params=nnx.State({
        "base": nnx.BatchStat(jnp.array(1, dtype=jnp.bfloat16)).to_state(),
        "adapter": nnx.Param(jnp.array([1.25])).to_state(),
    }))
    edit_actor = target_critic = jnp.array([2.25], jnp.bfloat16)

    @property
    def batch_encoder(self):
        return jnp.array(self.version)

    def policy_params(self):
        return snapshot.policy_template(self)

    def replace_params(self, params):
        np.testing.assert_array_equal(params["edit_actor"], self.edit_actor)
        return self.replace(version=int(params["batch_encoder"]))


@pytest.fixture
def run_split(tmp_path, monkeypatch):
    task = pick.get_config()
    task.control_hz = 100000
    args = arguments(seed=17, run_name="run", robot_ids=[1, 0], config_task=task, rpc_timeout=1,
                     config=ConfigDict(dict(initial_sft_checkpoint="/rollout", model_cls="EXPOLearner",
                                            freeze_critic_encoder=False, n_edit_samples=0, N=8)),
                     warmup_episodes=2, max_steps=14)
    views = expected_camera_views(args.robot_ids)
    records = tmp_path / "episodes"
    (tmp_path / "settings.json").write_text(json.dumps({"sft": {"id": 42}}))
    events, saved = [], []
    batches = Batches(events)
    robots = [Env(1, 2, events), Env(0, 3, events)]

    def open_learner(args, stack, callback):
        return Model(events), batches, initial_state(), None, views, records, None

    @contextmanager
    def open_collection(args, dashboard, views, completed):
        with ThreadPoolExecutor(2) as workers, suppress(TrainingStopped):
            yield Collection(args, robots, workers, dashboard)

    def finish(args, manager, agent, batches, episodes, state, metrics, path):
        saved.append((agent, episodes, state, metrics))

    monkeypatch.setattr(runner, "open_learner", open_learner)
    monkeypatch.setattr(runner, "open_collection", open_collection)
    monkeypatch.setattr(runner, "finish_round", finish)
    monkeypatch.setattr(train_utils, "set_compilation_cache_dir", lambda tag: None)
    monkeypatch.setattr(train_utils, "build_pi05_config", lambda cfg, base: SimpleNamespace(sft_settings={"id": 42}))
    monkeypatch.setattr(EXPOPolicy, "create", lambda *args: Model(events))

    def run():
        left, right = Pipe()
        with ThreadPoolExecutor(2) as pool, left, right:
            job = pool.submit(runner.run_learner, args, left, "run1")
            steps = runner.run_rollout_worker(args, right, "run1")
            return steps, job.result()

    return run, args, events, robots, saved


def test_split_rounds_match_local_through_warmup_and_final_overshoot(run_split, monkeypatch):
    run, args, events, robots, saved = run_split
    dashboard = TrainingDashboard(args.robot_ids, 10, "auto")
    monkeypatch.setattr(runner, "create_dashboard", lambda args: dashboard)
    steps, state = run()
    assert dashboard.policy_step == steps
    assert steps == 15 and state["round"] == 3

    local_events = []
    local = run_rounds(args, Agent(local_events), Batches(local_events),
                       [Env(1, 2, local_events), Env(0, 3, local_events)])
    assert [e for e in events if e[0] in ("sample", "update")] == [
        e for e in local_events if e[0] in ("sample", "update")]
    assert [r.resets for r in robots] == [3, 3]
    first, warmup, updated = [s[3]["split/policy_bytes"] for s in saved]
    assert warmup == 0 and 0 < updated == first
    for (agent, episodes, state, metrics), (original, _, expected, info) in zip(saved, local, strict=True):
        assert expected == state
        assert info["updates"] == metrics["updates"]
        np.testing.assert_array_equal(agent.rng, original.rng)
        assert [ep["success"] for ep in episodes] == [True, False]


@pytest.mark.parametrize("phase", ["start_resets", "collect"])
def test_stop_during_collection_does_not_commit_a_round(run_split, monkeypatch, phase):
    run, _, _, _, saved = run_split

    def quit_rollout(*args):
        raise TrainingStopped

    drained = threading.Event()
    receive = Session.receive

    def track_reply(self, *args):
        header, payload = receive(self, *args)
        if header["kind"] == "stopped":
            drained.set()
        return header, payload

    monkeypatch.setattr(Session, "receive", track_reply)
    monkeypatch.setattr(Collection, phase, quit_rollout)
    steps, state = run()
    assert drained.is_set()
    assert steps == state["round"] == 0 and not saved


def test_stop_before_second_update_leaves_last_completed_round(run_split, monkeypatch):
    run, args, events, _, saved = run_split
    args.warmup_episodes = 0

    def check(self, update, updates):
        if update == 1:
            raise TrainingStopped

    monkeypatch.setattr(Collection, "before_update", check)
    steps, state = run()
    assert steps == state["round"] == 0 and not saved
    assert sum(event[0] == "update" for event in events) == 1


def test_failed_insertion_does_not_start_next_reset(run_split, monkeypatch):
    run, _, _, robots, saved = run_split

    def fail(*args):
        raise RuntimeError("bad episode")

    monkeypatch.setattr(runner, "insert_episodes", fail)
    with pytest.raises(PeerStopped, match="bad episode"):
        run()
    assert not saved and [robot.resets for robot in robots] == [1, 1]


def test_learner_abort_interrupts_manual_start_without_moving_robots():
    args = arguments()
    dashboard = TrainingDashboard([0, 1], 10, "manual")
    events = []
    robots = [Env(i, 2, events) for i in args.robot_ids]
    left, right = Pipe()
    ready = threading.Event()
    report_ready = dashboard.ready

    def on_ready(*args):
        report_ready(*args)
        ready.set()

    dashboard.ready = on_ready
    with ThreadPoolExecutor(3) as workers, left, right:
        collection = Collection(args, robots, workers, dashboard)
        collection.start_resets()
        job = workers.submit(runner._collect, collection, Session(right, "run"), 1, Model(events), jax.random.PRNGKey(1))
        try:
            assert ready.wait(timeout=3)
            Session(left, "run").send("abort", None, reason="learner stopped")
            with pytest.raises(PeerStopped, match="learner stopped"):
                job.result(timeout=3)
            assert not any(e[0] == "start" for e in events)
        finally:
            dashboard.stop()


@pytest.mark.parametrize(("limit", "saved_steps"), [(5, 5), (10, 0)])
def test_quit_during_insertion_observes_local_reset_boundary(run_split, monkeypatch, limit, saved_steps):
    run, args, _, robots, saved = run_split
    args.max_steps = limit
    dashboard = TrainingDashboard(args.robot_ids, 10, "auto")
    monkeypatch.setattr(runner, "create_dashboard", lambda args: dashboard)
    insert = runner.insert_episodes

    def quit_during_insert(*args):
        dashboard.handle_key("q")
        return insert(*args)

    monkeypatch.setattr(runner, "insert_episodes", quit_during_insert)
    steps, state = run()
    assert state["steps"] == steps == saved_steps
    assert len(saved) == int(saved_steps > 0)
    assert [robot.resets for robot in robots] == [1, 1]


def test_session_rejects_stale_traffic_and_propagates_abort():
    left, right = Pipe()
    with left, right:
        reader = Session(left, "run")
        Session(right, "old").send("policy", 2)
        with pytest.raises(ValueError, match="session"):
            reader.receive("policy", 2)
        writer = Session(right, "run")
        writer.send("episodes", 1)
        with pytest.raises(ValueError, match="round"):
            reader.receive("episodes", 2)
        writer.send("abort", None, reason="reset failed")
        with pytest.raises(PeerStopped, match="reset failed"):
            reader.receive("episodes", 2)
