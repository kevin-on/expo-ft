"""Export portable inference weights from a completed Orbax checkpoint."""
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import orbax.checkpoint as ocp
from openpi.training import checkpoint_config

from expo_ft.utils import compact_checkpoint
from expo_ft.utils.train_utils import _restore_pi05_params, pure_actor_params, sft_norm_path


def _sft_assets(root):
    if root.is_file():
        record = compact_checkpoint.CompactCheckpoint(root, "sft").metadata
        recipe = record["recipe"]
        return checkpoint_config.restore(recipe), recipe, record["normalization"]
    recipe = checkpoint_config.read_record(root)
    config = checkpoint_config.restore(recipe)
    return config, recipe, sft_norm_path(root, config).read_bytes().decode()


def export_sft(checkpoint, output):
    root = Path(checkpoint).expanduser().resolve()
    config, recipe, norm = _sft_assets(root)
    actor = _restore_pi05_params(root / "params")
    compact_checkpoint.save(output, actor, compact_checkpoint.actor_filter(config),
                            dict(kind="sft", recipe=recipe, normalization=norm))


def _policy_weights(root):
    # Restore only rollout weights to the host. The target critic lives in
    # agent/, whereas params/critic_params is the online critic.
    with ocp.PyTreeCheckpointer() as reader:
        def read(name, item):
            return reader.restore(root / name, args=ocp.args.PyTreeRestore(
                item=item, transforms={},
                restore_args=jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), item)))

        state = reader.metadata(root / "agent")
        weights = reader.metadata(root / "params")
        agent = {"target_critic": {"params": state["target_critic"]["params"]}}
        params = {key: weights[key] for key in ("batch_encoder_params", "edit_actor_params")}
        # When actor_params holds EMA, from_learner uses the live actor in agent/.
        live = state["actor_train_state"]["params"]
        if live:
            agent["actor_train_state"] = {"params": live}
        else:
            params["actor_params"] = weights["actor_params"]
        agent = read("agent", agent)
        params = read("params", params)
    actor = agent["actor_train_state"]["params"] if live else params["actor_params"]
    return pure_actor_params(actor), dict(batch_encoder=params["batch_encoder_params"],
                                          edit_actor=params["edit_actor_params"],
                                          target_critic=agent["target_critic"]["params"])


def export_expo(training_run, step, output, *, sft_checkpoint=None):
    run = Path(training_run).expanduser().resolve()
    saved = json.loads((run / "settings.json").read_text())
    model = saved["model"]
    if model["model_cls"] != "EXPOLearner":
        raise ValueError("Expected EXPO configuration")
    original = model.pop("initial_sft_checkpoint")
    config, recipe, norm = _sft_assets(Path(sft_checkpoint or original).expanduser().resolve())
    norm_hash = hashlib.sha256(norm.encode()).hexdigest()
    if saved["sft"] != dict(resolved=recipe["resolved"], norm_sha256=norm_hash):
        raise ValueError("SFT config or normalization differs from the EXPO run")
    directory = run / "checkpoints"
    if step not in ocp.utils.checkpoint_steps(directory):
        raise ValueError(f"Checkpoint step {step} is not available")
    actor, networks = _policy_weights(directory / str(step))
    metadata = dict(kind="expo", recipe=recipe, normalization=norm, norm_sha256=norm_hash,
                    model=model, task=saved["task"], replan_steps=saved["replan_steps"], step=step)
    compact_checkpoint.save(output, actor, compact_checkpoint.actor_filter(config), metadata, **networks)
