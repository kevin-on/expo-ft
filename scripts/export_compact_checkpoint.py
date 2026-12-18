"""Export portable inference weights from a completed Orbax checkpoint."""
from pathlib import Path

from openpi.training import checkpoint_config

from expo_ft.utils import compact_checkpoint
from expo_ft.utils.train_utils import _restore_pi05_params, sft_norm_path


def export_sft(checkpoint, output):
    root = Path(checkpoint).expanduser().resolve()
    recipe = checkpoint_config.read_record(root)
    config = checkpoint_config.restore(recipe)
    norm = sft_norm_path(root, config).read_bytes().decode()
    actor = _restore_pi05_params(root / "params")
    compact_checkpoint.save(output, actor, compact_checkpoint.actor_filter(config),
                            dict(kind="sft", recipe=recipe, normalization=norm))
