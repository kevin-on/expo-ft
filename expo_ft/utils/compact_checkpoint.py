"""Portable inference weights. The local model defines the expected parameter tree."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict
import ml_dtypes
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def actor_filter(config):
    # OpenPI averages even frozen BF16 weights into the SFT EMA. Rounding can
    # change them, so a local base cannot reproduce an EMA actor exactly.
    if config.ema_decay is not None:
        return nnx.Param
    return config.trainable_filter


def _split_actor(actor, trainable_filter):
    trainable = nnx.filterlib.to_predicate(trainable_filter)
    trained, frozen = {}, {}
    for key, value in flatten_dict(actor).items():
        if trainable(key, nnx.VariableState(nnx.Param, value)):
            trained[key] = value
        else:
            frozen[key] = value
    return trained, frozen


def _base_hash(frozen):
    # Match the frozen dtype in pi05_init_train_state, even for FP32 source weights.
    if not frozen:
        return None
    digest = hashlib.sha256()
    for key, value in sorted(frozen.items()):
        digest.update(json.dumps([key, value.shape]).encode())
        digest.update(np.ascontiguousarray(value, dtype=ml_dtypes.bfloat16).view(np.uint8))
    return digest.hexdigest()


def _check_groups(kind, names):
    if kind == "sft":
        expected = {"actor"}
    elif kind == "expo":
        expected = {"actor", "batch_encoder", "edit_actor", "target_critic"}
    else:
        raise ValueError(f"Unsupported checkpoint kind: {kind}")
    if {name.partition("/")[0] for name in names} != expected:
        raise ValueError("Unexpected or missing compact networks")


def save(path, actor, trainable_filter, metadata, **networks):
    """Export pure actor parameters and, for EXPO, the three additional inference networks."""
    path = Path(path)
    trained, frozen = _split_actor(actor, trainable_filter)
    tensors = flatten_dict(dict(actor=unflatten_dict(trained), **networks), sep="/")
    _check_groups(metadata["kind"], tensors)
    record = dict(metadata, frozen_sha256=_base_hash(frozen))
    # Publish only a complete file, without truncating a previous export on failure.
    with TemporaryDirectory(dir=path.parent) as tmp:
        output = Path(tmp) / path.name
        save_file(tensors, output, metadata={"expo_ft": json.dumps(record)})
        output.replace(path)


def _read_tensors(file, template, keys):
    expected = flatten_dict(template, sep="/")
    if keys != expected.keys():
        raise ValueError(f"Unexpected or missing compact parameters: {sorted(keys ^ expected.keys())}")
    result = {}
    for name, ref in expected.items():
        value = file.get_tensor(name)
        if value.shape != ref.shape or value.dtype != ref.dtype:
            raise ValueError(f"Compact parameter shape or dtype mismatch: {name}")
        result[name] = value
    return unflatten_dict(result, sep="/")


class CompactCheckpoint:
    """Keep metadata and tensors on the same mapping even if the export is replaced."""

    def __init__(self, path, kind):
        self.file = safe_open(path, framework="np")
        self.metadata = json.loads(self.file.metadata()["expo_ft"])
        if self.metadata["kind"] != kind:
            raise ValueError(f"Expected {kind} weights, got {self.metadata['kind']}")
        _check_groups(kind, self.file.keys())

    def restore_actor(self, base, reference, trainable_filter):
        trained, frozen = _split_actor(reference, trainable_filter)
        source = flatten_dict(base)
        for key, ref in frozen.items():
            if key not in source or source[key].shape != ref.shape or ref.dtype != ml_dtypes.bfloat16:
                raise ValueError(f"Incompatible frozen parameter: {key}")
            frozen[key] = source[key].astype(ref.dtype, copy=False)
        if _base_hash(frozen) != self.metadata["frozen_sha256"]:
            raise ValueError("Frozen weights do not match the compact checkpoint")
        keys = {key for key in self.file.keys() if key.startswith("actor/")}
        loaded = _read_tensors(self.file, {"actor": unflatten_dict(trained)}, keys)
        return unflatten_dict(frozen | flatten_dict(loaded["actor"]))

    def restore_networks(self, template):
        keys = {key for key in self.file.keys() if not key.startswith("actor/")}
        return _read_tensors(self.file, template, keys)
