"""Shared utilities for Pi robot training scripts."""

import dataclasses
import hashlib
import logging
import pathlib
from typing import Any, Dict

import etils.epath as epath
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import wandb
from flax import traverse_util

from openpi.training import config as openpi_config
from openpi.training import weight_loaders as openpi_weight_loaders


def _restore_pi05_params(params_path: str) -> Any:
    """Restore a pi05 param tree, tolerating any of the known top-level wrapper keys.

    openpi train.py saves the tree under ``{"params": ...}``; train_offline_rtc.py
    saves the actor (pi05) weights under ``{"actor_params": ...}``. Mirrors
    openpi's ``restore_params`` but picks whichever key is present.
    """
    path = pathlib.Path(params_path).resolve()
    with ocp.PyTreeCheckpointer() as ckptr:
        metadata = ckptr.metadata(path)
        top = next((k for k in ("params", "actor_params") if k in metadata), None)
        if top is None:
            raise KeyError(
                f"No 'params'/'actor_params' key in checkpoint {path}; "
                f"got {list(metadata)}"
            )
        # orbax requires the restore item to match the full on-disk structure, so
        # restore every top-level key and keep only the one we want.
        item = {k: metadata[k] for k in metadata}
        restored = ckptr.restore(
            path,
            ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(
                    lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item
                ),
            ),
        )[top]
    return pure_actor_params(restored)


def pure_actor_params(restored):
    # nnx.State leaves end with a "value" key; strip it to match the pure dict
    # the reference params use (same convention as openpi's restore_params).
    flat = traverse_util.flatten_dict(restored)
    if flat and all(kp[-1] == "value" for kp in flat):
        flat = {kp[:-1]: v for kp, v in flat.items()}
    return traverse_util.unflatten_dict(flat)


@dataclasses.dataclass(frozen=True)
class FlexibleCheckpointWeightLoader:
    """Drop-in for openpi's ``CheckpointWeightLoader`` that also accepts the
    ``actor_params``-wrapped trees saved by train_offline_rtc.py."""

    params_path: str

    def load(self, params: Any) -> Any:
        loaded = _restore_pi05_params(self.params_path)
        # Merge onto the reference tree, filling missing LoRA weights from init
        # (identical policy to openpi's CheckpointWeightLoader).
        return openpi_weight_loaders._merge_params(loaded, params, missing_regex=".*lora.*")


def init_logging() -> None:
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(checkpoint_dir: epath.Path, resuming: bool, project: str, name: str) -> None:
    wandb_id_file = checkpoint_dir / "wandb_id.txt"
    settings = wandb.Settings(init_timeout=300)  # loaded shared nodes are slow to start wandb-core
    if resuming and wandb_id_file.exists():
        run_id = wandb_id_file.read_text().strip()
        wandb.init(id=run_id, resume="must", project=project, name=name, settings=settings)
    else:
        wandb.init(project=project, name=name, settings=settings)
        wandb_id_file.write_text(wandb.run.id)


def set_compilation_cache_dir(tag: str) -> str:
    """Point JAX's persistent compilation cache at a device-layout-scoped subdir.

    JAX strips the device assignment from its GPU cache key, so a single-device
    executable cached for cuda:1 is replayed with buffers on cuda:0 and fails with
    "replica is assigned to device cuda:1". Entries are only safe to share between
    runs that place the same computation on the same device, so scope the dir by
    driver, learner, and device count (all three decide those placements).
    """
    cache_dir = epath.Path("~/.cache/jax").expanduser() / f"{tag}-n{jax.device_count()}"
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    logging.info("JAX compilation cache: %s", cache_dir)
    return str(cache_dir)


def clear_batch(batch: Dict[str, Any]) -> None:
    """Recursively clear a batch dictionary to free memory."""
    if isinstance(batch, dict):
        for v in batch.values():
            if isinstance(v, dict):
                clear_batch(v)
        batch.clear()


def get_batch_info(batch: Dict[str, Any]) -> Dict[str, float]:
    """Extract basic statistics from a batch dictionary for logging."""
    return {
        "rewards_mean": float(np.mean(batch["rewards"])),
        "rewards_std": float(np.std(batch["rewards"])),
        "rewards_max": float(np.max(batch["rewards"])),
        "rewards_min": float(np.min(batch["rewards"])),
        "masks_mean": float(np.mean(batch["masks"])),
        "masks_std": float(np.std(batch["masks"])),
        "valids_mean": float(np.mean(batch["valids"])),
        "valids_std": float(np.std(batch["valids"])),
        "actions_mean": float(np.mean(batch["actions"])),
        "actions_std": float(np.std(batch["actions"])),
        "actions_max": float(np.max(batch["actions"])),
        "actions_min": float(np.min(batch["actions"])),
        "states_mean": float(np.mean(batch["state"])),
        "states_std": float(np.std(batch["state"])),
        "states_max": float(np.max(batch["state"])),
        "states_min": float(np.min(batch["state"])),
        "base_image_max": float(np.max(batch["image"]["base_0_rgb"])),
        "base_image_min": float(np.min(batch["image"]["base_0_rgb"])),
        "base_image_std": float(np.std(batch["image"]["base_0_rgb"])),
    }


def sft_norm_path(root, config):
    data = config.data
    return root / "assets" / (data.assets.asset_id or data.repo_id) / "norm_stats.json"


class CompactWeightLoader:
    """Supply OpenPI's weight loader with a complete actor, including local frozen weights."""

    def __init__(self, checkpoint, base_params, trainable_filter):
        self.checkpoint = checkpoint
        self.base_params = base_params
        self.trainable_filter = trainable_filter

    def load(self, params):
        base = _restore_pi05_params(self.base_params) if self.checkpoint.metadata["frozen_sha256"] else {}
        return self.checkpoint.restore_actor(base, params, self.trainable_filter)


def compact_model_config(checkpoint, base_params, *, resume=False):
    from openpi.shared import normalize
    from openpi.training import checkpoint_config

    from expo_ft.utils.compact_checkpoint import actor_filter

    record = checkpoint.metadata
    config = checkpoint_config.restore(record["recipe"])
    norm = record["normalization"]
    if not resume and record["frozen_sha256"]:
        if not base_params or not pathlib.Path(base_params).expanduser().is_dir():
            raise ValueError("Compact weights require --base_params pointing to Pi0.5 base params/")
        base_params = pathlib.Path(base_params).expanduser().resolve()

    # Keep the original DROID transform factory. Only the source of its stats changes.
    class EmbeddedData(openpi_config.LeRobotDROIDDataConfig):
        def _load_norm_stats(self, assets_dir, asset_id):
            return normalize.deserialize_json(norm)

    data = EmbeddedData(**{f.name: getattr(config.data, f.name) for f in dataclasses.fields(config.data)})
    loader = CompactWeightLoader(checkpoint, base_params, actor_filter(config))
    settings = dict(resolved=record["recipe"]["resolved"], norm_sha256=hashlib.sha256(norm.encode()).hexdigest())
    return dataclasses.replace(config, data=data, weight_loader=loader, ema_decay=None), settings


def load_sft_checkpoint(checkpoint, base_params=None, *, resume=False):
    """Resolve the same SFT model and preprocessing for full and compact weights."""
    from openpi.training import checkpoint_config

    if not checkpoint:
        raise ValueError("Set initial_sft_checkpoint to an SFT step directory or .safetensors file")
    root = pathlib.Path(checkpoint).expanduser().resolve()
    if root.is_file():
        from expo_ft.utils.compact_checkpoint import CompactCheckpoint

        config, settings = compact_model_config(CompactCheckpoint(root, "sft"), base_params, resume=resume)
    else:
        config = checkpoint_config.load(root)
        norm_path = sft_norm_path(root, config)
        if not (root / "params").is_dir() or not norm_path.is_file():
            raise ValueError("SFT checkpoint must contain params/ and its declared normalization asset")
        settings = dict(resolved=checkpoint_config.describe(config),
                        norm_sha256=hashlib.sha256(norm_path.read_bytes()).hexdigest())
        # The step's params already contain the weights selected for inference.
        config = dataclasses.replace(
            checkpoint_config.with_assets(config, root),
            weight_loader=FlexibleCheckpointWeightLoader(str(root / "params")),
            ema_decay=None,
        )
    if not config.data.use_cartesian_state or config.data.output_action_dim != 7:
        raise ValueError("Multi-robot EXPO requires Cartesian state and 7D velocity actions")
    return config, settings


@dataclasses.dataclass(frozen=True)
class Pi05Config:
    train_config: openpi_config.TrainConfig
    resize_size: int
    agent_kwargs: dict
    sft_settings: dict | None = None


def build_pi05_config(config, base_params=None, *, resume=False):
    """Resolve the Pi05 train state settings once for training or EXPO restore."""
    agent_kwargs = dict(config)
    agent_kwargs.pop("model_cls")
    if "initial_sft_checkpoint" in agent_kwargs:
        from openpi.training import optimizer

        sft_config, settings = load_sft_checkpoint(
            agent_kwargs.pop("initial_sft_checkpoint"), base_params, resume=resume)

        # SFT owns the model and transforms; EXPO owns the online optimizer.
        learning_rate = agent_kwargs.pop("pi05_learning_rate")
        pi05_train_config = dataclasses.replace(
            sft_config,
            lr_schedule=optimizer.CosineDecaySchedule(
                warmup_steps=0, peak_lr=learning_rate, decay_steps=100_000, decay_lr=learning_rate,
            ),
            optimizer=optimizer.AdamW(
                b1=agent_kwargs.pop("pi05_adam_b1"), b2=agent_kwargs.pop("pi05_adam_b2"),
                eps=agent_kwargs.pop("pi05_adam_eps"), weight_decay=agent_kwargs.pop("pi05_weight_decay"),
                clip_gradient_norm=agent_kwargs.pop("pi05_clip_gradient_norm"),
            ),
        )
        return Pi05Config(pi05_train_config, sft_config.data.model_image_resize, agent_kwargs, settings)

    pi05_config_name = agent_kwargs.pop("pi05_config_name")
    pi05_resize_size = agent_kwargs.pop("pi05_resize_size")
    pi05_weight_loader_path = agent_kwargs.pop("pi05_weight_loader_path", "") or None
    pi05_assets_dir = agent_kwargs.pop("pi05_assets_dir", "") or None
    pi05_asset_id = agent_kwargs.pop("pi05_asset_id", "") or None

    pi05_train_config = openpi_config.get_config(
        pi05_config_name, weight_loader_path=pi05_weight_loader_path
    )
    if pi05_weight_loader_path:
        # Use a loader that tolerates both openpi-style ("params") and
        # train_offline_rtc.py-style ("actor_params") checkpoint trees.
        pi05_train_config = dataclasses.replace(
            pi05_train_config,
            weight_loader=FlexibleCheckpointWeightLoader(pi05_weight_loader_path),
        )
    if pi05_assets_dir or pi05_asset_id:
        from openpi.training.config import AssetsConfig
        new_assets = AssetsConfig(
            assets_dir=pi05_assets_dir or pi05_train_config.data.assets.assets_dir,
            asset_id=pi05_asset_id or pi05_train_config.data.assets.asset_id,
        )
        pi05_train_config = dataclasses.replace(
            pi05_train_config,
            data=dataclasses.replace(pi05_train_config.data, assets=new_assets),
        )
    return Pi05Config(pi05_train_config, pi05_resize_size, agent_kwargs)


def _concat_leaves(x, y):
    """tree_map'd concatenation along axis 0 that tolerates None leaves."""
    if x is None:
        return y
    if y is None:
        return x
    return jnp.concatenate([jnp.asarray(x), jnp.asarray(y)], axis=0)


def _shuffle_batch(key, batch):
    """Shuffle a (possibly nested) batch along axis=0 with one shared permutation."""
    leaves, treedef = jax.tree_util.tree_flatten(batch)
    n = leaves[0].shape[0]
    perm = jax.random.permutation(key, n)
    shuffled = [jnp.asarray(x)[perm] for x in leaves]
    return jax.tree_util.tree_unflatten(treedef, shuffled)


def combine_batches(online_batch, offline_batch, rng):
    """Combine online and offline batches: concatenate, then shuffle to mix.

    Batches must already have the desired sizes (proportional to offline_ratio).
    """
    combined = jax.tree_util.tree_map(_concat_leaves, online_batch, offline_batch)
    return _shuffle_batch(rng, combined)
