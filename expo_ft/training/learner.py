"""Replay, optimization and persistence for round-based EXPO training."""
from contextlib import contextmanager
import json
import logging
from pathlib import Path
import pickle

import numpy as np

from expo_ft.env.contract import checkpoint_task_settings, expected_camera_views, validate_action_space


def insert_episodes(batches, episodes):
    for buffer, episode in zip(batches.replay_buffers, episodes, strict=True):
        buffer.insert_episode(episode)
    return sum(len(episode["transitions"]) for episode in episodes)


def update_round(args, agent, batches, episodes, state, steps, replicated_sharding, before_update=None):
    """Update after inserting a complete round, including it in the warmup count."""
    import jax

    combine_rng = np.asarray(state["combine_rng"], dtype=np.uint32)
    completed = state["episodes"] + len(episodes)
    can_update = (completed >= args.warmup_episodes * len(episodes) and steps >= args.batch_size
                  and (args.offline_ratio == 1 or any(b.num_eligible() for b in batches.replay_buffers)))
    updates = args.num_updates if can_update else 0
    metrics = {"round": state["round"] + 1, "episodes": completed, "updates": updates}
    for update in range(updates):
        if before_update:
            before_update(update, updates)
        batch, actor_batch, combine_rng = batches.next_batch(combine_rng)
        agent = agent.replace(rng=jax.device_put(agent.rng, replicated_sharding))
        agent, info = agent.update(agent, batch, args.utd_ratio, actor_batch)
        info = jax.device_get(info)
        if not all(np.isfinite(value).all() for value in jax.tree.leaves(info)):
            raise FloatingPointError(f"Nonfinite learner metric at round {state['round'] + 1}, update {update + 1}")
        metrics.update({f"training/{key}": value for key, value in info.items()})
    if updates:
        jax.block_until_ready(agent)
    control_steps = human_steps = intervened = unassisted_successes = 0
    for robot_id, episode in zip(args.robot_ids, episodes, strict=True):
        length = episode["control_steps"]
        human = sum(row["is_hil"] for row in episode["transitions"])
        had_intervention = human > 0
        unassisted_success = episode["success"] and not had_intervention
        control_steps += length
        human_steps += human
        intervened += had_intervention
        unassisted_successes += unassisted_success
        metrics.update({f"robot{robot_id}/success": float(episode["success"]),
                        f"robot{robot_id}/steps": length,
                        f"robot{robot_id}/rollout_hz": episode["rollout_hz"],
                        f"robot{robot_id}/intervention_rate": human / length,
                        f"robot{robot_id}/had_intervention": float(had_intervention),
                        f"robot{robot_id}/success_without_intervention": float(unassisted_success)})
    metrics.update({"training/intervention_rate": human_steps / control_steps,
                    "training/had_intervention": intervened / len(episodes),
                    "training/success_without_intervention": unassisted_successes / len(episodes)})
    state = dict(round=state["round"] + 1, steps=steps, episodes=completed,
                 combine_rng=np.asarray(combine_rng).tolist())
    return agent, state, metrics


def save_round(args, manager, agent, batches, episodes, state, records_dir, save_checkpoint):
    """Save complete episodes and their RNG state before publishing a model checkpoint."""
    path = records_dir / f"{state['round']:08d}.pkl"
    with path.with_suffix(".tmp").open("wb") as stream:
        pickle.dump(episodes, stream, protocol=pickle.HIGHEST_PROTOCOL)
    path.with_suffix(".tmp").replace(path)

    def rng_state(buffer):
        return np.asarray(buffer.rng).tolist() if hasattr(buffer, "rng") else None

    state["replay_rngs"] = [rng_state(buffer) for buffer in batches.replay_buffers]
    state["offline_rng"] = rng_state(batches.offline_replay_buffer)
    state["robot_rng"] = batches.robot_rng.bit_generator.state
    (records_dir / f"step-{state['steps']:012d}.json").write_text(json.dumps(state) + "\n")
    previous_steps = state["steps"] - sum(len(episode["transitions"]) for episode in episodes)
    save_request = records_dir.parent / "checkpoints" / "save.request"
    manual_save = save_request.is_file()
    if (manual_save or state["steps"] >= args.max_steps or args.checkpoint_interval
            and state["steps"] // args.checkpoint_interval > previous_steps // args.checkpoint_interval):
        save_checkpoint(manager, agent, state["steps"])
        manager.wait_until_finished()
        if manual_save:
            save_request.unlink(missing_ok=True)
            logging.info("Manual checkpoint saved at step %d in %s", state["steps"], save_request.parent)


def restore_round(manager, agent, batches, records_dir, restore_checkpoint, on_episode=None):
    """Restore the replay and counters associated with the latest model's transition count."""
    import jax

    saved_step = max(manager.all_steps())
    state = json.loads((records_dir / f"step-{saved_step:012d}.json").read_text())
    agent = restore_checkpoint(manager, agent, step=saved_step)
    for round_id in range(1, state["round"] + 1):
        with (records_dir / f"{round_id:08d}.pkl").open("rb") as stream:
            episodes = pickle.load(stream)
        for slot, (buffer, episode) in enumerate(zip(batches.replay_buffers, episodes, strict=True)):
            if on_episode:
                on_episode(slot, episode)
            buffer.insert_episode(episode)
    batches.robot_rng.bit_generator.state = state["robot_rng"]
    for buffer, rng in zip([*batches.replay_buffers, batches.offline_replay_buffer],
                           [*state["replay_rngs"], state["offline_rng"]], strict=True):
        if rng is not None:
            buffer.rng = jax.device_put(np.asarray(rng, dtype=np.uint32))
    logging.info("Resuming round %d at %d transitions; later episode records will be replaced", state["round"], saved_step)
    return agent.cache_infer_params(), state


def demo_paths(args):
    if args.robot_dataset_path:
        if args.dataset_path or args.offline_ratio != 0:
            raise ValueError("--robot_dataset_path requires offline_ratio=0 and no --dataset_path")
        if len(args.robot_dataset_path) != len(args.robot_ids) or not all(p.strip() for p in args.robot_dataset_path):
            raise ValueError("Provide one --robot_dataset_path per robot in robot_ids order")
        return args.robot_dataset_path
    if not args.dataset_path or not args.dataset_path.strip():
        raise ValueError("Specify --dataset_path or one --robot_dataset_path per robot")
    return [args.dataset_path]


def initialize_replay(args, paths, camera_keys, pi05, data_config):
    """Seed model-frame demos once, before collecting or restoring online rounds."""
    from expo_ft.data.replay_buffer import create_replay_buffer
    from expo_ft.env.droid_utils import process_droid_dataset

    datasets = []
    for path in paths:
        dataset = process_droid_dataset(path, args.config_task, num_data=args.num_data)
        if not dataset:
            raise ValueError(f"No demonstrations found in {path}")
        datasets.append(dataset)
    rb_args = dict(pi05=pi05, data_config=data_config, example_action=datasets[0][0]["actions"],
                   capacity=args.replay_capacity, task_description=args.config_task.language_instruction,
                   replan_steps=args.replan_steps, critic_camera_keys=camera_keys)
    buffers = [create_replay_buffer(seed=args.seed + slot, **rb_args) for slot in range(len(args.robot_ids))]
    offline = None
    if args.offline_ratio > 0:
        offline = create_replay_buffer(seed=args.seed, **rb_args)
        offline.insert_dataset(datasets[0])
        if not offline.num_eligible():
            raise ValueError("Offline replay needs more transitions than replan_steps")
    else:
        # A single --dataset_path seeds only the first selected buffer.
        for slot, dataset in enumerate(datasets):
            buffers[slot].insert_dataset(dataset)
    return buffers, offline


def training_settings(args, run_dir, sft_settings):
    validate_action_space(args.config_task)
    settings = dict(replay_layout="per_robot", model=json.loads(args.config.to_json_best_effort()),
                    task=checkpoint_task_settings(args.config_task))
    settings.update({key: getattr(args, key) for key in (
        "robot_ids", "replan_steps", "num_updates", "warmup_episodes", "replay_capacity",
        "batch_size", "utd_ratio", "offline_ratio", "num_data", "seed", "dataset_path", "robot_dataset_path")})
    if sft_settings is not None:
        settings["sft"] = sft_settings
    path = run_dir / "settings.json"
    settings["camera_views"] = expected_camera_views(args.robot_ids)
    if args.resume:
        saved = json.loads(path.read_text())
        if "robot_ids" not in saved:
            # Previous v2 runs stored connection count and resolved physical views.
            views = saved.get("camera_views", {})
            if saved.get("num_robot") == 1 and set(views) in ({"0"}, {"1"}):
                saved["robot_ids"] = [int(next(iter(views)))]
            elif saved.get("num_robot") == 2 and set(views) == {"0", "1"}:
                saved["robot_ids"] = [0, 1]
            saved.pop("num_robot", None)
        if saved.get("robot_ids") != settings["robot_ids"]:
            raise ValueError("Resume requires the same ordered robot_ids in settings.json")
        if saved.get("camera_views") != settings["camera_views"]:
            raise ValueError("Resume requires the original robot camera views in settings.json")
        if saved.get("sft") != settings.get("sft"):
            raise ValueError("Missing or mismatched SFT config or normalization in settings.json")
        if saved != settings:
            raise ValueError("Resume requires the same model, task, replay and learning settings")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(settings, indent=2) + "\n")
    return settings


@contextmanager
def open_learner(args, on_episode=None):
    import jax
    import wandb
    from expo_ft.agents import initialize_checkpoint_dir
    from expo_ft.agents.alg.expo_ft import load_agent, restore_checkpoint
    from expo_ft.agents.vla.pi05 import build_pi05
    from expo_ft.data.batch_processor import BatchProcessor
    from expo_ft.data.replay_buffer import _critic_key_to_storage
    from expo_ft.utils.train_utils import build_pi05_config, init_wandb, set_compilation_cache_dir
    import openpi.training.sharding as sharding

    if jax.process_count() != 1 or args.config.model_cls != "EXPOLearner":
        raise ValueError("This entrypoint supports single-process EXPO-FT only")
    if (min(len(args.robot_ids), args.replan_steps, args.max_steps, args.replay_capacity,
            args.batch_size, args.utd_ratio, args.fsdp_devices) < 1
            or min(args.num_updates, args.warmup_episodes, args.checkpoint_interval, args.num_data) < 0
            or not 0 <= args.offline_ratio <= 1 or args.rpc_timeout <= 0
            or args.config_task.control_hz <= 0):
        raise ValueError("Invalid rollout or training settings")
    if args.batch_size % jax.device_count():
        raise ValueError("batch_size must be divisible by the number of devices")
    batch_rows = args.batch_size * args.utd_ratio
    if int(batch_rows * (1 - args.offline_ratio)) + int(batch_rows * args.offline_ratio) != batch_rows:
        raise ValueError("offline_ratio must split the critic batch into whole numbers of samples")
    if args.config_task.env_type != "droid":
        raise ValueError("This entrypoint supports the DROID task format")
    paths = demo_paths(args)
    run_dir = Path(args.output_dir).resolve() / args.run_name
    pi05 = build_pi05_config(args.config)
    settings = training_settings(args, run_dir, pi05.sft_settings)
    camera_keys = tuple(settings["task"]["critic_camera_keys"])
    views = settings["camera_views"]
    records_dir = run_dir / "episodes"
    records_dir.mkdir(exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    manager, resuming = initialize_checkpoint_dir(checkpoint_dir, keep_period=None, overwrite=False, resume=args.resume)
    try:
        if args.resume and not resuming:
            raise ValueError("No completed checkpoint to resume")
        mesh = sharding.make_mesh(args.fsdp_devices)
        data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
        replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        set_compilation_cache_dir("multi-robot-expo")
        task_description = args.config_task.language_instruction
        actor, actor_state, target_params, agent_kwargs, metadata = build_pi05(
            pi05, args.seed, mesh, data_sharding, replicated_sharding, resuming, task_description)
        if not 0 < args.replan_steps <= metadata["action_horizon"] < args.replay_capacity:
            raise ValueError("Require replan_steps <= model action horizon < replay_capacity")
        if args.replay_capacity <= args.config_task.auto_reset_steps:
            raise ValueError("Replay must hold more than one complete robot episode")
        buffers, offline = initialize_replay(args, paths, camera_keys, pi05, actor.data_config)
        batches = BatchProcessor(buffers, offline, data_sharding, args.batch_size, args.utd_ratio,
                                 args.offline_ratio, args.config.get("actor_success_only", False), round_based=True)
        example_buffer = buffers[0] if offline is None else offline
        example = {_critic_key_to_storage(key): example_buffer.dataset_dict[_critic_key_to_storage(key)][0][np.newaxis]
                   for key in camera_keys}
        example.update({key: example_buffer.dataset_dict[key][0][np.newaxis] for key in ("state", "actions")})
        observation, robot_state, action = example_buffer.convert_to_critic_format(example)
        actor.action_dim, actor.state_dim = action.squeeze().shape[-1], robot_state.squeeze().shape[-1]
        agent_kwargs["critic_camera_keys"] = camera_keys
        agent = load_agent(args.seed, observation.squeeze(), action.squeeze(), robot_state.squeeze(),
                           actor, actor_state, target_params, agent_kwargs, metadata,
                           mesh, data_sharding, replicated_sharding, resuming, args.replan_steps,
                           task_description, args.config_task.edit_action_xyzg)
        state = dict(round=0, steps=0, episodes=0, combine_rng=np.asarray(jax.random.PRNGKey(args.seed + 100)).tolist())
        if resuming:
            agent, state = restore_round(manager, agent, batches, records_dir, restore_checkpoint, on_episode)
        init_wandb(checkpoint_dir, resuming, args.project_name, args.run_name)
        wandb.config.update(settings, allow_val_change=resuming)
        yield agent, batches, state, replicated_sharding, views, records_dir, manager
    finally:
        manager.close()


def finish_round(args, manager, agent, batches, episodes, state, metrics, records_dir):
    import wandb
    from expo_ft.agents.alg.expo_ft import save_checkpoint

    save_round(args, manager, agent, batches, episodes, state, records_dir, save_checkpoint)
    wandb.log(metrics, step=state["steps"])
    logging.info("Round %d: %d total steps, %d episodes, %d updates", state["round"],
                 state["steps"], state["episodes"], metrics["updates"])
