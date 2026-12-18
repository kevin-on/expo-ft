"""Exchange only mutable inference weights. The local pytree owns types and structure."""
import hashlib
import json
import time

import jax
import numpy as np

from expo_ft.env.contract import checkpoint_task_settings, environment_request


def policy_template(policy):
    return {
        "actor": policy.actor_state.params.filter(policy.actor.train_config.trainable_filter),
        "batch_encoder": policy.batch_encoder,
        "edit_actor": policy.edit_actor,
        "target_critic": policy.target_critic,
    }


def fingerprint(tree, *, values):
    digest = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
        digest.update(json.dumps([jax.tree_util.keystr(path), leaf.shape, leaf.dtype.name]).encode())
        if values:
            digest.update(np.ascontiguousarray(leaf).view(np.uint8))
    return digest.hexdigest()


def contract(args, views, sft, actor_params, trainable_filter, params):
    _, frozen = actor_params.split(trainable_filter, ...)
    model = json.loads(args.config.to_json_best_effort())
    model.pop("initial_sft_checkpoint")
    task = args.config_task
    settings = dict(
        protocol=1, run_name=args.run_name, robot_ids=args.robot_ids, replan_steps=args.replan_steps,
        model=model, sft=sft, task=checkpoint_task_settings(task), views=views,
        robots=[environment_request(task, i, views, env_usage="train", video_dir="")["expected_task_settings"]
                for i in args.robot_ids],
        image_size=task.image_size, frozen=fingerprint(frozen, values=True),
        weights=fingerprint(params, values=False),
    )
    return json.loads(json.dumps(settings))


def transferred(params, config, *, initial):
    # A resumed worker still needs all non-SFT weights in its first publication.
    params = dict(params)
    if config.N == 1:
        return {"actor": params["actor"]}
    if config.n_edit_samples == 0:
        del params["edit_actor"]
    if not initial and config.freeze_critic_encoder:
        del params["batch_encoder"]
    return params


def weight_buffers(params):
    # NumPy's dtype.str does not distinguish bfloat16 from opaque two-byte values.
    # Both peers have already checked every leaf's key, shape and dtype.
    return [np.ascontiguousarray(x).view(np.uint8).reshape(-1) for x in jax.tree.leaves(jax.device_get(params))]


def install(policy, payload, config, *, initial):
    start = time.monotonic()
    template = policy_template(policy)
    leaves, structure = jax.tree.flatten(transferred(template, config, initial=initial))
    if len(payload) != sum(leaf.nbytes for leaf in leaves):
        raise ValueError("Unexpected policy snapshot length")
    offset = 0
    arrays = []
    for leaf in leaves:
        arrays.append(np.frombuffer(payload, dtype=leaf.dtype, count=leaf.size, offset=offset).reshape(leaf.shape))
        offset += leaf.nbytes
    policy = policy.replace_params(template | structure.unflatten(arrays))
    jax.block_until_ready(policy)
    return policy, time.monotonic() - start
