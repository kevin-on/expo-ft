"""Round-trip the actual storage format independently of GPU placement."""
from flax import nnx
import ml_dtypes
import numpy as np
import pytest

from expo_ft.utils import compact_checkpoint as compact


def test_compact_expo_round_trip_and_base_identity(tmp_path):
    path = tmp_path / "expo.safetensors"
    trainable = nnx.All(nnx.Param, nnx.Not(lambda path, _: path == ("llm", "kernel")))
    actor = {"llm": {"kernel": np.array([0.125], dtype=ml_dtypes.bfloat16),
                     "lora_a": np.array([0.1234567], dtype=np.float32)},
             "img": {"bias": np.array([1.25], dtype=np.float32)}}
    networks = {name: {"kernel": np.array([i], np.float32)}
                for i, name in enumerate(("batch_encoder", "edit_actor", "target_critic"))}
    compact.save(path, actor, trainable, {"kind": "expo", "step": 7}, **networks)
    with pytest.raises(ValueError, match="missing compact networks"):
        compact.save(path, actor, trainable, {"kind": "expo"}, **dict(networks, edit_actor={}))
    checkpoint = compact.CompactCheckpoint(path, "expo")
    assert checkpoint.metadata["step"] == 7
    with pytest.raises(FileExistsError):
        compact.save(path, actor, trainable, {"kind": "expo", "step": 8}, **networks)
    assert compact.CompactCheckpoint(path, "expo").metadata["step"] == 7
    # An external file replacement must not change an in-progress restore.
    path.unlink()
    compact.save(path, {"img": {"bias": np.zeros(1, np.float32)}}, trainable, {"kind": "sft"})
    base = {"llm": {"kernel": np.array([0.125], np.float32)}}
    restored = checkpoint.restore_actor(base, actor, trainable)
    assert restored["llm"]["kernel"].dtype == ml_dtypes.bfloat16
    np.testing.assert_array_equal(restored["llm"]["lora_a"], actor["llm"]["lora_a"])
    np.testing.assert_array_equal(restored["img"]["bias"], actor["img"]["bias"])
    loaded = checkpoint.restore_networks(networks)
    for name in networks:
        np.testing.assert_array_equal(loaded[name]["kernel"], networks[name]["kernel"])

    wrong = dict(actor, llm=dict(actor["llm"], kernel=np.zeros(2, ml_dtypes.bfloat16)))
    with pytest.raises(ValueError, match="Incompatible frozen"):
        checkpoint.restore_actor(base, wrong, trainable)
    base["llm"]["kernel"][0] = 0
    with pytest.raises(ValueError, match="Frozen weights"):
        checkpoint.restore_actor(base, actor, trainable)
    with pytest.raises(ValueError, match="Expected expo"):
        compact.CompactCheckpoint(path, "expo")


def test_compact_sft_preserves_bfloat16_and_rejects_incompatible_template(tmp_path):
    path = tmp_path / "sft.safetensors"
    value = np.array([0.125, -0.33], dtype=ml_dtypes.bfloat16)
    compact.save(path, {"kernel": value}, nnx.Param, {"kind": "sft"})
    checkpoint = compact.CompactCheckpoint(path, "sft")

    def restore(template):
        return checkpoint.restore_actor({}, template, nnx.Param)

    loaded = restore({"kernel": value})["kernel"]
    assert loaded.dtype == value.dtype and loaded.tobytes() == value.tobytes()
    for template in ({"kernel": value.astype(np.float32)}, {"kernel": value[:1]}, {"lora": value}):
        with pytest.raises(ValueError, match="Compact parameter|compact parameters"):
            restore(template)
