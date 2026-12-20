"""Exercise saved SFT recipes and real checkpoint IO without constructing a model."""
import dataclasses
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest

openpi_config = pytest.importorskip("openpi.training.config")
from openpi.shared import normalize
from openpi.training import checkpoint_config, optimizer

from configs.model import multi_robot_pi_config
from configs.task import pick
from eval_multi_robot import evaluation_config
from expo_ft.env.contract import IMAGE_KEYS
from expo_ft.utils.train_utils import build_pi05_config
from expo_ft.training.learner import training_settings


@pytest.fixture
def sft_checkpoint(tmp_path):
    args = [
        "expo_pi05_droid_full_finetune_sft_cartesian_state", "--exp-name", "test",
        "--model.action-horizon", "5", "--model.dtype", "float32",
        "--model.omit-image-keys", "right_wrist_0_rgb", "--data.model-image-resize", "96",
        "--data.repo-id", "test/robot", "--data.assets.asset-id", "robot",
        "--data.assets.assets-dir", str(tmp_path / "original-assets-no-longer-present"),
        "--optimizer.b1", "0.7", "--optimizer.b2", "0.8", "--optimizer.eps", "1e-6",
        "--optimizer.weight-decay", "0.1", "--optimizer.clip-gradient-norm", "4",
        "--lr-schedule.peak-lr", "0.001", "--ema-decay", "0.99",
    ]
    source = openpi_config.cli(args)
    root = tmp_path / "step-100"
    norm = normalize.NormStats(mean=np.arange(7), std=np.ones(7),
                               q01=-np.ones(7), q99=np.ones(7))
    normalize.save(root / "assets/robot", {"state": norm, "actions": norm})
    (root / "assets/config.json").write_text(json.dumps(checkpoint_config.make_record(source, args)))
    params = {"dense": {"kernel": np.array([1.000123, -0.33331], dtype=np.float32),
                        "bias": np.array([0.5, 2], dtype=jnp.bfloat16)}}
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(root / "params", {"params": params})
    config = multi_robot_pi_config.get_config()
    config.initial_sft_checkpoint = str(root)
    return config, source, root, params


def test_sft_model_transforms_norm_and_exact_weights_survive_loading(sft_checkpoint):
    config, source, root, params = sft_checkpoint
    pi05 = build_pi05_config(config)
    restored = pi05.train_config

    assert restored.model == source.model
    assert pi05.resize_size == source.data.model_image_resize
    assert checkpoint_config.describe(restored.freeze_filter) == checkpoint_config.describe(source.freeze_filter)
    assert restored.data == dataclasses.replace(source.data,
        assets=dataclasses.replace(source.data.assets, assets_dir=str(root / "assets")))
    data = restored.data.create_base_config(root / "unused", restored.model)
    np.testing.assert_array_equal(data.norm_stats["state"].mean, np.arange(7))
    assert data.use_quantile_norm

    reference = {"dense": {name: np.zeros_like(value) for name, value in params["dense"].items()}}
    loaded = restored.weight_loader.load(reference)
    assert loaded.keys() == params.keys()
    for name, expected in params["dense"].items():
        np.testing.assert_array_equal(loaded["dense"][name], expected)
        assert loaded["dense"][name].dtype == expected.dtype


def test_actor_and_replays_share_one_sft_restore(sft_checkpoint, monkeypatch):
    from openpi.models import tokenizer
    from expo_ft.agents.vla import pi05
    from expo_ft.data.replay_buffer import create_replay_buffer

    config, _, _, _ = sft_checkpoint
    # Keep the actual OpenPI transforms, without downloading a tokenizer or compiling the model.
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", lambda n: SimpleNamespace(
        tokenize=lambda prompt, state: (np.zeros(n, int), np.ones(n, bool))))
    monkeypatch.setattr(pi05, "pi05_init_train_state", lambda *a, **kw: (
        SimpleNamespace(params={}, ema_params=None), None))
    with patch.object(checkpoint_config, "load", wraps=checkpoint_config.load) as restore, \
            patch.object(normalize, "load", wraps=normalize.load) as load_norm:
        resolved = build_pi05_config(config)
        actor, _, _, _, metadata = pi05.build_pi05(resolved, 42, None, None, None, True, "pick")
        buffers = [create_replay_buffer(resolved, actor.data_config, np.zeros(7), 8, "pick", 3, seed)
                   for seed in (42, 43)]
    restore.assert_called_once()
    load_norm.assert_called_once()
    assert metadata["freeze_encoder"] == resolved.agent_kwargs["freeze_pi05_encoder"]

    obs = {key: np.full((4, 6, 3), 128, np.uint8) for key in IMAGE_KEYS}
    obs.update(cartesian_position=np.arange(6) / 10, gripper_position=np.ones(1),
               prompt=np.asarray("pick"), actions=np.full((5, 7), 0.5))
    inputs = actor.input_model_transforms(actor.input_transforms(obs.copy()))
    for buffer in buffers:
        assert buffer._data_config is actor.data_config
        row = buffer._preprocess_single_transition(dict(obs, rewards=0, masks=1, dones=False))
        assert row["base_image"].shape == (96, 96, 3)
        np.testing.assert_array_equal(row["base_image"], inputs["image"]["base_0_rgb"])
        np.testing.assert_array_equal(row["state"], inputs["state"])
        np.testing.assert_array_equal(row["actions"], inputs["actions"])


def test_sft_eval_uses_saved_recipe_without_online_optimizer(sft_checkpoint):
    _, source, root, _ = sft_checkpoint
    args = SimpleNamespace(policy="sft", sft_checkpoint=root, base_params=None, replan_steps=3)
    _, _, pi05 = evaluation_config(args, pick.get_config())
    assert pi05.train_config.optimizer == source.optimizer
    assert pi05.train_config.lr_schedule == source.lr_schedule
    assert pi05.train_config.model == source.model
    assert pi05.resize_size == source.data.model_image_resize


def test_online_optimizer_overrides_sft_recipe(sft_checkpoint):
    config, source, _, _ = sft_checkpoint
    config.pi05_learning_rate = 7e-5
    config.pi05_adam_b1, config.pi05_adam_b2 = 0.85, 0.97
    config.pi05_adam_eps, config.pi05_weight_decay, config.pi05_clip_gradient_norm = 2e-8, 0.02, 2.0
    restored = build_pi05_config(config).train_config

    assert restored.optimizer == optimizer.AdamW(b1=0.85, b2=0.97, eps=2e-8,
                                                 weight_decay=0.02, clip_gradient_norm=2.0)
    np.testing.assert_allclose(restored.lr_schedule.create()(jnp.array([0, 1, 100_000, 200_000])), 7e-5)
    assert restored.optimizer != source.optimizer
    assert restored.ema_decay is None and source.ema_decay == 0.99


def test_online_resume_and_eval_verify_original_sft_assets(sft_checkpoint, tmp_path):
    config, source, root, _ = sft_checkpoint
    task = pick.get_config()
    task.critic_camera_keys = ["left_wrist_0_rgb", "base_0_rgb"]
    run = tmp_path / "online"
    train = SimpleNamespace(config=config, config_task=task, resume=False, robot_ids=[0, 1], replan_steps=3,
                            num_updates=2, warmup_episodes=1, replay_capacity=200, batch_size=4, utd_ratio=1,
                            offline_ratio=0, num_data=0, seed=42, dataset_path=None,
                            robot_dataset_path=["r0", "r1"])
    evaluate = SimpleNamespace(policy="expo", weights=None, training_run=run, replan_steps=None)

    def settings_for(args):
        return training_settings(args, run, build_pi05_config(args.config).sft_settings)

    settings = settings_for(train)
    assert settings["task"]["critic_camera_keys"] == list(task.critic_camera_keys)
    norm = root / "assets/robot/norm_stats.json"
    original = norm.read_bytes()
    assert settings["sft"] == dict(resolved=checkpoint_config.describe(source),
                                   norm_sha256=hashlib.sha256(original).hexdigest())
    train.resume = True
    assert settings_for(train) == settings
    with patch.object(checkpoint_config, "load", wraps=checkpoint_config.load) as restore:
        _, steps, pi05 = evaluation_config(evaluate, task)
    restore.assert_called_once()
    assert steps == 3 and pi05.sft_settings == settings["sft"]
    for change in (dict(robot_dataset_path=["r1", "r0"]), dict(num_data=10), dict(replay_capacity=400)):
        with pytest.raises(ValueError, match="same model, task, replay"):
            settings_for(SimpleNamespace(**(vars(train) | change)))

    def expect_rejection():
        with pytest.raises(ValueError, match="SFT config or normalization"):
            settings_for(train)
        with pytest.raises(ValueError, match="SFT config or normalization"):
            evaluation_config(evaluate, task)

    path = run / "settings.json"
    path.write_text(json.dumps({k: v for k, v in settings.items() if k != "replay_layout"}))
    with pytest.raises(ValueError, match="same model, task, replay"):
        settings_for(train)
    path.write_text(json.dumps({k: v for k, v in settings.items() if k != "sft"}))
    expect_rejection()
    path.write_text(json.dumps(settings))

    stats = normalize.load(norm.parent)
    stats["state"].mean[:] = 3
    normalize.save(norm.parent, stats)
    expect_rejection()
    norm.write_bytes(original)
    # Replace the recipe with another valid recipe at the same path.
    recipe = root / "assets/config.json"
    args = checkpoint_config.read_record(root)["config_args"]
    args[args.index("--data.model-image-resize") + 1] = "128"
    recipe.write_text(json.dumps(checkpoint_config.make_record(openpi_config.cli(args), args)))
    expect_rejection()


@pytest.mark.parametrize("ema", [False, True])
def test_compact_sft_initializes_online_and_eval_without_original_assets(sft_checkpoint, tmp_path, ema):
    from scripts.export_compact_checkpoint import export_sft

    config, _, root, params = sft_checkpoint
    # Use the real LoRA filter and an Orbax base with no adapter weights.
    args = checkpoint_config.read_record(root)["config_args"]
    args[0] = "expo_pi05_droid_lora_finetune_sft_cartesian_state"
    if not ema:
        args = args[:args.index("--ema-decay")]
    (root / "assets/config.json").write_text(json.dumps(checkpoint_config.make_record(openpi_config.cli(args), args)))
    # Even a frozen value of 7 can become 6.96875 under BF16 EMA arithmetic.
    kernel = np.array([6.96875 if ema else 7], dtype=jnp.bfloat16)
    actor = {"llm": {"kernel": kernel, "lora_a": params["dense"]["kernel"]}}
    base = tmp_path / "base"
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(root / "params", {"params": actor}, force=True)
        checkpointer.save(base, {"params": {"llm": {"kernel": np.array([7], np.float32)}}})
    full = build_pi05_config(config)
    path = tmp_path / "sft.safetensors"
    export_sft(root, path)
    root.rename(tmp_path / "unavailable")
    config.initial_sft_checkpoint = str(path)
    if ema:
        base = None
    else:
        with pytest.raises(ValueError, match="--base_params"):
            build_pi05_config(config)
        assert build_pi05_config(config, resume=True).sft_settings == full.sft_settings
    compact = build_pi05_config(config, base)
    evaluation = SimpleNamespace(policy="sft", sft_checkpoint=path, base_params=base, replan_steps=3)
    _, _, eval_pi05 = evaluation_config(evaluation, pick.get_config())
    assert compact.train_config.optimizer == full.train_config.optimizer
    for pi05 in (compact, eval_pi05):
        assert pi05.sft_settings == full.sft_settings
        restored = pi05.train_config
        assert restored.model == full.train_config.model
        data = restored.data.create_base_config(tmp_path, restored.model)
        np.testing.assert_array_equal(data.norm_stats["state"].mean, np.arange(7))
        loaded = restored.weight_loader.load(actor)
        for name, expected in actor["llm"].items():
            assert loaded["llm"][name].dtype == expected.dtype
            np.testing.assert_array_equal(loaded["llm"][name], expected)


@pytest.mark.parametrize("live_actor", [False, True])
def test_expo_export_uses_rollout_actor_and_target_critic(sft_checkpoint, tmp_path, live_actor, monkeypatch):
    from flax import struct
    import jax

    from eval_multi_robot import load_policy, parse_args
    from expo_ft.agents.alg.expo import EXPOPolicy
    from scripts.export_compact_checkpoint import main as export
    from expo_ft.env.contract import checkpoint_task_settings

    config, _, root, initial = sft_checkpoint
    actor = jax.tree.map(lambda x: x + 1, initial)
    task = pick.get_config()
    run = tmp_path / "online"
    run.mkdir()
    if live_actor:
        export(["sft", "--checkpoint", str(root), "--output", str(tmp_path / "sft.safetensors")])
        config.initial_sft_checkpoint = str(tmp_path / "sft.safetensors")
    sft = build_pi05_config(config).sft_settings
    settings = dict(model=json.loads(config.to_json_best_effort()), task=checkpoint_task_settings(task),
                    sft=sft, replan_steps=3)
    (run / "settings.json").write_text(json.dumps(settings))
    step = run / "checkpoints/43"

    def weight(n):
        return {"kernel": np.array([n], np.float32)}

    with ocp.PyTreeCheckpointer() as writer:
        writer.save(step / "agent", dict(actor_train_state=dict(params=actor if live_actor else {}),
                                         target_critic=dict(params=weight(3))))
        writer.save(step / "params", dict(actor_params=weight(-1) if live_actor else actor,
                                          batch_encoder_params=weight(1), edit_actor_params=weight(2),
                                          critic_params=weight(-3)))
    path = tmp_path / "expo.safetensors"
    command = ["expo", "--training_run", str(run), "--step", "43", "--output", str(path)]
    if live_actor:
        moved = tmp_path / "relocated.safetensors"
        (tmp_path / "sft.safetensors").rename(moved)
        command.extend(["--sft_checkpoint", str(moved)])
    export(command)
    with pytest.raises(SystemExit):
        export(command)
    run.rename(tmp_path / "absent-run")
    root.rename(tmp_path / "absent-sft")
    if live_actor:
        moved.unlink()
    args = parse_args(["--policy", "expo", "--weights", str(path), "--output_dir", str(tmp_path / "eval"),
                       "--control_socket", str(tmp_path / "control.sock")])
    model, replan, pi05 = evaluation_config(args, task)
    assert replan == 3 and model.N == config.N and pi05.sft_settings == sft
    class TinyPolicy(struct.PyTreeNode):
        actor: object = struct.field(pytree_node=False)
        batch_encoder: dict
        edit_actor: dict
        target_critic: dict

        def sample_actions(self, observation, rng):
            values = [self.actor.kernel[0], self.batch_encoder["kernel"][0],
                      self.edit_actor["kernel"][0], self.target_critic["kernel"][0]]
            return np.tile(values + [0] * 3, (3, 1)), rng, {}

    def create(pi05, task, seed, replan_steps, *, mesh):
        loaded = pi05.train_config.weight_loader.load(initial)
        stub = SimpleNamespace(kernel=loaded["dense"]["kernel"],
                               infer_sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]))
        return TinyPolicy(stub, weight(0), weight(0), weight(0))

    monkeypatch.setattr(EXPOPolicy, "create", create)
    sample, identity = load_policy(args, pi05, task, replan)
    assert identity["step"] == 43
    np.testing.assert_array_equal(sample(0, {})[0, :4], [actor["dense"]["kernel"][0], 1, 2, 3])
    args.replan_steps = 4
    with pytest.raises(ValueError, match="saved replan_steps"):
        evaluation_config(args, task)
