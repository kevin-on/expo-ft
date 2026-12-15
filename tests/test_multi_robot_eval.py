"""Exercise evaluation with actual rollout workers and fake robot connections."""
import json
import logging
import sys
import types
from types import SimpleNamespace

from ml_collections import ConfigDict
import numpy as np
import pytest

import eval_multi_robot as evaluator
from expo_ft.env.contract import MODEL_KEYS, task_settings


class Env:
    def __init__(self, robot_id, scripts, *, fail_round=None):
        self.robot_id = robot_id
        self.scripts = scripts
        self.fail_round = fail_round
        self.resets = self.starts = 0
        self.closed = False
        self.commands = []

    def reset_only(self):
        self.resets += 1
        self.index = 0
        self.script, self.success = self.scripts[self.resets - 1]

    def start_episode(self):
        self.starts += 1
        return self.get_observation()

    def get_observation(self):
        result = {key: np.array([self.robot_id * 100 + self.index]) for key in MODEL_KEYS}
        result["prompt"] = "pick cube"
        return result

    def step(self, command):
        if self.resets == self.fail_round:
            raise RuntimeError("robot disconnected")
        self.commands.append(np.array(command))
        self.source, self.reward = self.script[self.index]
        self.index += 1
        return np.array([self.index]), self.source

    def get_info_for_step(self):
        done = self.index == len(self.script)
        return done, done and self.success, self.reward, float(not done)

    def close(self):
        self.closed = True


def sample(observation):
    return np.array([[10.0], [11.0]])


def task_config():
    return ConfigDict(dict(env_type="droid", auto_reset_steps=80, control_hz=100000,
        action_space="cartesian_velocity", gripper_action_space="velocity",
        language_instruction="pick cube", edit_action_xyzg=True,
        example_action=np.zeros((1, 7))))


def install_fake_connection(monkeypatch, constructor):
    module = types.ModuleType("expo_ft.env.env_client")
    module.EnvClientWrapper = constructor
    monkeypatch.setitem(sys.modules, "expo_ft.env.env_client", module)


def setup_main(monkeypatch, task, constructor):
    install_fake_connection(monkeypatch, constructor)
    monkeypatch.setattr(evaluator.runpy, "run_path", lambda _: {"get_config": lambda: task})
    monkeypatch.setattr(evaluator, "load_policy", lambda *args: (sample, {"path": "test-sft"}))


@pytest.mark.parametrize("robot_ids", [[0], [1], [0, 1]])
def test_main_maps_selected_robot_ports_videos_and_episode_counts(monkeypatch, tmp_path, caplog, robot_ids):
    caplog.set_level(logging.INFO)
    task = task_config()
    calls, envs = [], []

    def connect(**kwargs):
        calls.append(kwargs)
        robot_id = kwargs["port"] - 9200
        env = Env(robot_id, [([("policy", float(robot_id))], bool(robot_id))] * 2)
        envs.append(env)
        return env

    setup_main(monkeypatch, task, connect)
    output = tmp_path / "evaluation"
    evaluator.main(["--policy", "sft", "--sft_checkpoint", str(tmp_path / "sft"),
        "--output_dir", str(output), "--robot_ids", *map(str, robot_ids),
        "--num_episodes", "2", "--client_host", "127.0.0.1", "--client_port", "9200",
        "--rpc_timeout", "17", "--replan_steps", "2"])

    logs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Robot ") and " episode:" in r.getMessage()]
    assert sorted(int(line.split()[1]) for line in logs) == sorted(robot_ids * 2)
    assert len(calls) == len(robot_ids)
    for robot_id, call, env in zip(robot_ids, calls, envs):
        assert call["host"] == "127.0.0.1"
        assert call["port"] == 9200 + robot_id
        assert call["timeout"] == 17
        assert call["recover"] is False and call["lazy"] is True
        request = call["env_creation_request"]
        assert request["env_usage"] == "eval"
        assert request["expected_robot_id"] == robot_id
        assert request["expected_task_settings"] == task_settings(task)
        np.testing.assert_array_equal(request["example_action"], task.example_action)
        assert request["video_dir"] == str(output / "videos" / f"robot{robot_id}")
        assert env.resets == env.starts == 2  # No reset after the final episode.
        assert env.closed
    settings = json.loads((output / "settings.json").read_text())
    assert settings["robot_ports"] == {str(i): 9200 + i for i in robot_ids}
    result = json.loads((output / "results.json").read_text())
    assert [ep["robot_id"] for ep in result["episodes"]] == robot_ids * 2
    assert [ep["episode"] for ep in result["episodes"]] == [1] * len(robot_ids) + [2] * len(robot_ids)
    assert set(result["robots"]) == {f"robot{i}" for i in robot_ids}
    assert result["overall"]["episodes"] == 2 * len(robot_ids)
    for robot_id in robot_ids:
        assert result["robots"][f"robot{robot_id}"]["episodes"] == 2
        assert result["robots"][f"robot{robot_id}"]["success_rate"] == float(robot_id)


def test_real_rollout_aggregates_returns_and_step_weighted_interventions(tmp_path):
    env0 = Env(0, [([("policy", 1)], True),
                   ([("human", 0), ("policy", 0), ("policy", 0)], False)])
    env1 = Env(1, [([("human", 0), ("human", 1)], True),
                   ([("policy", 0), ("policy", 1)], True)])
    result = evaluator.evaluate([env1, env0], sample, [1, 0], 2, 2, 100000, tmp_path)
    assert [ep["robot_id"] for ep in result["episodes"]] == [1, 0, 1, 0]
    assert [ep["human_steps"] for ep in result["episodes"]] == [2, 0, 0, 1]
    overall = result["overall"]
    assert overall == dict(episodes=4, success_rate=0.75, mean_return=0.75,
        mean_steps=2.0, had_intervention=0.5, success_without_intervention=0.5,
        intervention_rate=3 / 8)
    assert result["robots"]["robot0"]["intervention_rate"] == 1 / 4
    assert result["robots"]["robot1"]["intervention_rate"] == 2 / 4
    assert [command.item() for command in env1.commands] == [10, 0, 10, 11]
    assert [command.item() for command in env0.commands] == [10, 10, 0, 10]
    assert env0.closed and env1.closed
    assert json.loads((tmp_path / "results.json").read_text()) == result


def test_failed_later_round_preserves_completed_results_and_closes_all(tmp_path):
    scripts = [([("policy", 1)], True)] * 2
    envs = [Env(0, scripts), Env(1, scripts, fail_round=2)]
    with pytest.raises(RuntimeError, match="robot disconnected"):
        evaluator.evaluate(envs, sample, [0, 1], 2, 2, 100000, tmp_path)
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["overall"]["episodes"] == 2
    assert [(ep["robot_id"], ep["episode"]) for ep in result["episodes"]] == [(0, 1), (1, 1)]
    assert all(env.closed for env in envs)


def save_training_settings(path, task):
    model = dict(model_cls="EXPOLearner", initial_sft_checkpoint="/saved/sft/10000",
                 N=13, n_edit_samples=7, edit_scale=0.125)
    settings = dict(model=model, replan_steps=3,
        task=dict(task_settings(task), edit_action_xyzg=task.edit_action_xyzg,
                  critic_camera_keys=list(task.get("critic_camera_keys", ("base_0_rgb", "left_wrist_0_rgb")))))
    (path / "settings.json").write_text(json.dumps(settings))
    return settings


def test_expo_uses_saved_model_replan_and_task_contract(tmp_path):
    task = task_config()
    task.critic_camera_keys = ["left_wrist_0_rgb"]
    saved = save_training_settings(tmp_path, task)
    args = SimpleNamespace(policy="expo", training_run=tmp_path, replan_steps=None)
    config, replan_steps = evaluator.evaluation_config(args, task)
    assert config.to_dict() == saved["model"]
    assert replan_steps == 3
    args.replan_steps = 2
    with pytest.raises(ValueError, match="saved replan_steps"):
        evaluator.evaluation_config(args, task)
    args.replan_steps = None
    task.critic_camera_keys = ["base_0_rgb"]
    with pytest.raises(ValueError, match="saved EXPO task settings"):
        evaluator.evaluation_config(args, task)


def test_expo_main_passes_saved_settings_to_loader_and_disables_video(monkeypatch, tmp_path):
    task = task_config()
    saved = save_training_settings(tmp_path, task)
    env = Env(1, [([("policy", 1)], True)])
    requests, loaded = [], []

    def connect(**kwargs):
        requests.append(kwargs)
        return env

    setup_main(monkeypatch, task, connect)

    def load(args, config, actual_task, replan_steps):
        loaded.append((config.to_dict(), actual_task, replan_steps, args.checkpoint_step))
        return sample, {"path": str(tmp_path / "checkpoints"), "step": 420}

    monkeypatch.setattr(evaluator, "load_policy", load)
    output = tmp_path / "eval"
    evaluator.main(["--policy", "expo", "--training_run", str(tmp_path),
        "--checkpoint_step", "420", "--output_dir", str(output), "--robot_ids", "1",
        "--num_episodes", "1", "--no-save_video"])
    assert loaded == [(saved["model"], task, 3, 420)]
    assert requests[0]["env_creation_request"]["video_dir"] == ""
    assert requests[0]["port"] == 8103
    metadata = json.loads((output / "settings.json").read_text())
    assert metadata["model"] == saved["model"]
    assert metadata["replan_steps"] == 3
    assert metadata["checkpoint"]["step"] == 420


def test_main_closes_earlier_connection_when_next_constructor_fails(monkeypatch, tmp_path):
    env = Env(0, [])

    def connect(**kwargs):
        if kwargs["port"] == 8103:
            raise OSError("port already in use")
        return env

    setup_main(monkeypatch, task_config(), connect)
    with pytest.raises(OSError, match="port already in use"):
        evaluator.main(["--policy", "sft", "--sft_checkpoint", str(tmp_path / "sft"),
            "--output_dir", str(tmp_path / "eval"), "--robot_ids", "0", "1"])
    assert env.closed
