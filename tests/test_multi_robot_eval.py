"""Exercise evaluation with actual rollout workers and fake robot connections."""
import json
import sys
import threading
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest

import eval_multi_robot as evaluator
from configs.task import pick
from expo_ft.env import robot_eval
from expo_ft.env.contract import EpisodeStartCancelled, MODEL_KEYS, task_settings


class Env:
    def __init__(self, robot_id, scripts, *, fail_episode=None):
        self.robot_id = robot_id
        self.scripts = scripts
        self.fail_episode = fail_episode
        self.resets = self.starts = 0
        self.closed = False
        self.commands = []
        self.discards = []

    def reset_only(self):
        self.resets += 1
        self.index = 0
        return {"state": "ready"}

    def start_episode(self):
        self.script, self.success = self.scripts[self.starts]
        self.starts += 1
        return self.get_observation()

    def get_observation(self):
        result = {key: np.array([self.robot_id * 100 + self.index]) for key in MODEL_KEYS}
        result["prompt"] = "pick cube"
        return result

    def step(self, command):
        if self.starts == self.fail_episode:
            raise RuntimeError("robot disconnected")
        self.commands.append(np.array(command))
        self.source, self.reward = self.script[self.index]
        self.index += 1
        return np.array([self.index]), self.source

    def get_info_for_step(self):
        done = self.index == len(self.script)
        return done, done and self.success, self.reward, float(not done)

    def discard_episode(self, number):
        self.discards.append(number)

    def close(self):
        self.closed = True


def sample(robot_id, observation):
    assert observation["cartesian_position"].item() // 100 == robot_id
    return np.array([[10.0], [11.0], [12.0]])


def use_keyboard(monkeypatch, command):
    deadline = time.monotonic() + 4

    def read(screen, robots, num_episodes, max_steps):
        assert time.monotonic() < deadline, {i: r.status for i, r in robots.items()}
        time.sleep(0.001)
        return command(robots)

    monkeypatch.setattr(robot_eval, "read_command", read)


def task_config():
    task = pick.get_config()
    task.control_hz = 100000
    task.language_instruction = "pick cube"
    return task


def fake_pi05(monkeypatch):
    sft = dict(resolved={"model": "test"}, norm_sha256="test")
    monkeypatch.setitem(sys.modules, "expo_ft.utils.train_utils", SimpleNamespace(
        load_sft_checkpoint=lambda _, base: (SimpleNamespace(data=SimpleNamespace(model_image_resize=4)), sft),
        Pi05Config=lambda *args: SimpleNamespace(),
        build_pi05_config=lambda config, resume: SimpleNamespace(config=config, sft_settings=sft),
    ))
    return sft


def test_one_robot_can_finish_while_peer_resets(monkeypatch, tmp_path):
    release = threading.Event()
    env0 = Env(0, [([("policy", 0), ("policy", 1)], True)])
    env1 = Env(1, [([("policy", 0)], False)])
    original_reset = env1.reset_only

    def delayed_reset():
        assert release.wait(2)
        return original_reset()

    env1.reset_only = delayed_reset

    def command(robots):
        if robots[0].status == "READY":
            assert not env0.starts and robots[1].status == "RESETTING"
            return " "
        if robots[0].status == "DONE" and not release.is_set():
            result = json.loads((tmp_path / "results.json").read_text())
            assert result["overall"] == dict(episodes=1, success_rate=1, mean_return=1, mean_steps=2)
            assert result["robots"]["robot1"]["episodes"] == 0
            assert result["episodes"][0]["rollout_hz"] > 0
            assert not env1.starts
            release.set()
        if robots[1].status == "READY":
            return "1"
        if robots[1].status == "DONE":
            return "\x1b"

    use_keyboard(monkeypatch, command)
    evaluator.evaluate(None, {1: env1, 0: env0}, sample, 1, 2, 100000, 3, tmp_path)
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["overall"] == dict(episodes=2, success_rate=0.5, mean_return=0.5, mean_steps=1.5)
    assert [cmd.item() for cmd in env0.commands] == [10, 11]
    assert env0.closed and env1.closed


def test_eval_block_and_recovery_require_new_start_without_counting_attempts(monkeypatch, tmp_path):
    class Arm(Env):
        checks = 0

        def reset_only(self):
            result = super().reset_only()
            if self.resets == 1:
                return {"state": "blocked", "message": "reset failed"}
            return result

        def start_episode(self):
            self.checks += 1
            if self.checks == 1:
                raise EpisodeStartCancelled({"state": "recovered", "message": "recovered"})
            if self.checks == 2:
                raise EpisodeStartCancelled({"state": "blocked", "message": "drift"})
            return super().start_episode()

    script = [([("policy", 1)], True)]
    envs = {0: Env(0, script), 1: Arm(1, script)}

    def command(robots):
        robot = robots[1]
        if robots[0].status == "READY":
            return " "
        if robots[0].status != "DONE":
            return
        if robot.status == "BLOCKED":
            assert not robot.episodes and not envs[1].commands
            return "t"
        if robot.status == "READY":
            assert not robot.episodes and not envs[1].starts
            return "1"
        if robot.status == "DONE":
            return "q"

    use_keyboard(monkeypatch, command)
    evaluator.evaluate(None, envs, sample, 1, 2, 100000, 2, tmp_path)
    assert (envs[1].resets, envs[1].checks, envs[1].starts) == (4, 3, 1)
    assert json.loads((tmp_path / "results.json").read_text())["overall"]["episodes"] == 2


@pytest.mark.parametrize("terminal", [False, True])
def test_discard_during_observation_then_delete_last_and_retry(monkeypatch, tmp_path, terminal):
    entered, release = threading.Event(), threading.Event()
    script = [("policy", 1)]
    env = Env(0, [(script, True), (script * (1 if terminal else 2), True),
                  (script, True), (script, False)])
    observe = env.get_observation

    def delayed_observation():
        if env.starts == 2 and env.index == 1:
            entered.set()
            assert release.wait(2)
        return observe()

    env.get_observation = delayed_observation

    def command(robots):
        robot = robots[0]
        if robot.status == "READY":
            assert env.resets
            if env.resets == 1:
                return "r"
            if env.starts >= 2:
                assert len(robot.episodes) == 1
                assert json.loads((tmp_path / "results.json").read_text())["overall"]["episodes"] == 1
            return "0"
        if entered.is_set() and not release.is_set():
            if not robot.stopped.is_set():
                return "d"
            release.set()
        if robot.status == "DONE":
            if env.starts == 3:
                return "d"
            return "\x1b"

    use_keyboard(monkeypatch, command)
    evaluator.evaluate(None, {0: env}, sample, 2, 2, 100000, 3, tmp_path)
    assert env.discards == [2, 2]
    assert env.starts == len(env.commands) == 4
    assert env.resets == 6
    result = json.loads((tmp_path / "results.json").read_text())
    assert [(ep["episode"], ep["success"]) for ep in result["episodes"]] == [(1, True), (2, False)]


def test_failed_later_episode_preserves_peer_results_and_closes_all(monkeypatch, tmp_path):
    scripts = [([("policy", 1)], True)] * 2
    envs = {0: Env(0, scripts), 1: Env(1, scripts, fail_episode=2)}

    def command(robots):
        if all(r.status == "READY" for r in robots.values()):
            return "1" if robots[1].episodes else " "

    use_keyboard(monkeypatch, command)
    with pytest.raises(RuntimeError, match="robot disconnected"):
        evaluator.evaluate(None, envs, sample, 2, 2, 100000, 2, tmp_path)
    result = json.loads((tmp_path / "results.json").read_text())
    assert [(ep["robot_id"], ep["episode"]) for ep in result["episodes"]] == [(0, 1), (1, 1)]
    assert all(env.closed for env in envs.values())


def test_max_steps_stops_before_extra_command(monkeypatch, tmp_path):
    env = Env(1, [([("policy", 0)] * 3, False)])
    use_keyboard(monkeypatch, lambda robots: "1")
    with pytest.raises(RuntimeError, match="max_steps=2"):
        evaluator.evaluate(None, {1: env}, sample, 1, 2, 100000, 2, tmp_path)
    assert env.closed and len(env.commands) == 2


def save_training_settings(path, task, monkeypatch):
    sft = fake_pi05(monkeypatch)
    model = dict(model_cls="EXPOLearner", initial_sft_checkpoint="/saved/sft/10000",
                 N=13, n_edit_samples=7, edit_scale=0.125)
    settings = dict(model=model, sft=sft, replan_steps=3,
        task=dict(task_settings(task), edit_action_xyzg=task.edit_action_xyzg,
                  critic_camera_keys=list(task.get("critic_camera_keys", ("base_0_rgb", "left_wrist_0_rgb")))))
    (path / "settings.json").write_text(json.dumps(settings))
    return settings


@pytest.mark.parametrize("camera_keys", [None, ["left_wrist_0_rgb"], ["left_wrist_0_rgb", "base_0_rgb"]])
def test_expo_uses_saved_model_replan_and_task_contract(tmp_path, monkeypatch, camera_keys):
    task = task_config()
    if camera_keys is not None:
        task.critic_camera_keys = camera_keys
    saved = save_training_settings(tmp_path, task, monkeypatch)
    args = SimpleNamespace(policy="expo", weights=None, training_run=tmp_path, replan_steps=None)
    config, replan_steps, pi05 = evaluator.evaluation_config(args, task)
    assert pi05.config is config
    assert config.to_dict() == saved["model"]
    assert replan_steps == 3
    args.replan_steps = 2
    with pytest.raises(ValueError, match="saved replan_steps"):
        evaluator.evaluation_config(args, task)
    args.replan_steps = None
    task.critic_camera_keys = ["base_0_rgb"]
    with pytest.raises(ValueError, match="saved EXPO task settings"):
        evaluator.evaluation_config(args, task)


def test_main_closes_earlier_connection_when_next_constructor_fails(monkeypatch, tmp_path):
    env = Env(0, [])

    def connect(**kwargs):
        if kwargs["port"] == 8103:
            raise OSError("port already in use")
        return env

    fake_pi05(monkeypatch)
    module = types.ModuleType("expo_ft.env.env_client")
    module.EnvClientWrapper = connect
    monkeypatch.setitem(sys.modules, "expo_ft.env.env_client", module)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(evaluator.runpy, "run_path", lambda _: {"get_config": task_config})
    monkeypatch.setattr(evaluator, "load_policy", lambda *args: (sample, {"path": "test-sft"}))
    with pytest.raises(OSError, match="port already in use"):
        evaluator.main(["--policy", "sft", "--sft_checkpoint", str(tmp_path / "sft"),
            "--output_dir", str(tmp_path / "eval"), "--robot_ids", "0", "1"])
    assert env.closed


def test_esc_after_last_discard_preserves_only_other_robot(monkeypatch, tmp_path):
    envs = {i: Env(i, [([("policy", 1)], True)]) for i in (0, 1)}

    def command(robots):
        if all(r.status == "READY" for r in robots.values()):
            return " "
        if all(r.status == "DONE" for r in robots.values()):
            return "f"
        if robots[1].status == "DELETING LAST":
            robots[1].future.result(timeout=2)
            return "\x1b"
        if envs[1].discards:
            return "\x1b"

    use_keyboard(monkeypatch, command)
    evaluator.evaluate(None, envs, sample, 1, 2, 100000, 3, tmp_path)
    result = json.loads((tmp_path / "results.json").read_text())
    assert [row["robot_id"] for row in result["episodes"]] == [0]
    assert result["robots"]["robot1"]["success_rate"] is None
    assert envs[1].discards == [1] and not envs[0].discards
    assert all(env.closed for env in envs.values())
