"""Export portable inference weights from a completed Orbax checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import jax
import numpy as np
import orbax.checkpoint as ocp
from openpi.training import checkpoint_config

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_subparsers(dest="kind", required=True)
    sft = sources.add_parser("sft", help="Export an OpenPI SFT step for initialization or evaluation.")
    sft.add_argument("--checkpoint", required=True, type=Path, help="Full SFT step containing params/ and assets/.")
    expo = sources.add_parser("expo", help="Export an online EXPO step for evaluation.")
    expo.add_argument("--training_run", required=True, type=Path, help="Run containing settings.json and checkpoints/.")
    expo.add_argument("--step", required=True, type=int, help="Completed checkpoint number in online transitions.")
    expo.add_argument("--sft_checkpoint", type=Path, help="Original SFT step or compact SFT file if it moved.")
    for command in (sft, expo):
        command.add_argument("--output", type=Path, required=True, help="New .safetensors file.")
    args = parser.parse_args(argv)
    path = args.output.expanduser()
    if path.suffix != ".safetensors" or path.exists():
        parser.error("--output must be a new .safetensors file")
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == "sft":
        export_sft(args.checkpoint, path)
    elif args.kind == "expo":
        export_expo(args.training_run, args.step, path, sft_checkpoint=args.sft_checkpoint)
    else:
        parser.error(f"Unsupported checkpoint kind: {args.kind}")
    print(f"Saved {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
