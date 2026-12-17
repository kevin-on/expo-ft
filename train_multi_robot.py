"""EXPO-FT on parallel robots: collect complete episodes, then update one learner."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import logging
from pathlib import Path
import pickle
import sys
import threading

from absl import app, flags
from ml_collections import config_flags
import numpy as np

from expo_ft.env.contract import environment_request, expected_camera_views, task_settings, validate_action_space
from expo_ft.env.rollout import collect_round, wait_for_workers
from expo_ft.env.training_dashboard import TrainingDashboard

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "configs/model/multi_robot_pi_config.py", "EXPO-FT model config.", lock_config=False)
config_flags.DEFINE_config_file("config_task", "configs/task/pick.py", "Shared task config.", lock_config=False)
flags.DEFINE_string("dataset_path", None, "One demonstration dataset for the first selected buffer or the offline mixer.")
flags.DEFINE_multi_string("robot_dataset_path", [], "One model-frame demo dataset per robot, in robot_ids order.")
flags.DEFINE_string("run_name", None, "Run directory name.", required=True)
flags.DEFINE_string("output_dir", "logs", "Run directory parent.")
flags.DEFINE_string("project_name", "expo-ft", "WandB project; WANDB_MODE=disabled disables upload.")
flags.DEFINE_multi_integer("robot_ids", [0, 1], "Ordered physical robot IDs: --robot_ids 0, 1, or 0 1.",
                           lower_bound=0, upper_bound=1)
flags.register_validator("robot_ids", lambda ids: bool(ids) and len(ids) == len(set(ids)),
                         message="robot_ids must be nonempty and unique")
flags.DEFINE_string("client_host", "0.0.0.0", "Listen address.")
flags.DEFINE_integer("client_port", 8102, "Robot i connects to client_port + i.")
flags.DEFINE_float("rpc_timeout", 300.0, "Timeout for connecting or receiving a robot response.")
flags.DEFINE_integer("replan_steps", 8, "Executed actions per policy chunk.")
flags.DEFINE_integer("num_updates", 3, "agent.update calls per eligible ROUND, independent of robot count; zero disables updates.")
flags.DEFINE_integer("warmup_episodes", 10, "Completed episodes per robot before updates, including the current round.")
flags.DEFINE_integer("max_steps", 500_000, "Total online replay transitions; finish the round that reaches this limit.")
flags.DEFINE_integer("replay_capacity", None, "Transitions per robot, including seeded demonstrations.", required=True)
flags.DEFINE_integer("batch_size", 64, "Global minibatch size.")
flags.DEFINE_integer("utd_ratio", 20, "Critic minibatches inside each agent.update call.")
flags.DEFINE_float("offline_ratio", 0.0, "Offline sampling fraction; zero seeds demos once into online replay.")
flags.DEFINE_integer("num_data", 0, "Maximum demo episodes per dataset path; zero loads all.")
flags.DEFINE_integer("seed", 42, "Initial RNG seed.")
flags.DEFINE_integer("fsdp_devices", 1, "FSDP devices within this single process.")
flags.DEFINE_integer("checkpoint_interval", 10_000, "Save when a completed round crosses N total transitions, and at the end; zero saves only at the end.")
flags.DEFINE_boolean("resume", False, "Resume the latest completed checkpoint in this run.")
flags.DEFINE_boolean("rollout_dashboard", False, "Show interactive training controls in the terminal.")
flags.DEFINE_enum("rollout_mode", "auto", ["auto", "manual"], "Initial rollout mode. Manual requires --rollout_dashboard.")
flags.DEFINE_string("rollout_log", None, "Log file when using the dashboard (default: RUN_DIR/rollout.log).")


def parse_flags(argv):
    """Accept eval-style ID lists while preserving absl/config-file overrides."""
    expanded = []
    reading_ids = False
    for arg in argv:
        if arg.startswith("--"):
            reading_ids = arg.split("=", 1)[0] == "--robot_ids"
        elif reading_ids and expanded[-1] != "--robot_ids":
            arg = f"--robot_ids={arg}"
        expanded.append(arg)
    return app.parse_flags_with_usage(expanded)


def training_rounds(args, agent, batches, envs, state, replicated_sharding, reset_workers, dashboard=None):
    """Yield only at complete round boundaries; callers handle logs and persistence."""
    import jax

    infer_lock = threading.Lock()
    combine_rng = np.asarray(state["combine_rng"], dtype=np.uint32)

    def begin_resets():
        if dashboard:
            dashboard.check()
            return [reset_workers.submit(dashboard.reset_for_round, i, env.reset_only) for i, env in enumerate(envs)]
        return [reset_workers.submit(env.reset_only) for env in envs]

    def sample(observation):
        nonlocal agent
        with infer_lock:
            actions, agent, _ = agent.sample_actions(observation)
            return np.array(jax.device_get(actions), copy=True)

    resets = begin_resets() if state["steps"] < args.max_steps else []
    while state["steps"] < args.max_steps:
        wait_for_workers(resets, dashboard)
        if dashboard:
            dashboard.ready(state["round"] + 1, [reset.result() for reset in resets])
        episodes = collect_round(envs, sample, args.replan_steps, args.config_task.control_hz, dashboard,
                                 robot_ids=args.robot_ids)
        round_steps = sum(len(episode["transitions"]) for episode in episodes)
        for buffer, episode in zip(batches.replay_buffers, episodes, strict=True):
            buffer.insert_episode(episode)

        steps = state["steps"] + round_steps
        completed = state["episodes"] + len(episodes)
        resets = begin_resets() if steps < args.max_steps else []
        can_update = (completed >= args.warmup_episodes * len(envs) and steps >= args.batch_size
                      and (args.offline_ratio == 1 or any(b.num_eligible() for b in batches.replay_buffers)))
        updates = args.num_updates if can_update else 0
        metrics = {"round": state["round"] + 1, "episodes": completed, "updates": updates}
        for update in range(updates):
            if dashboard:
                dashboard.check()
                dashboard.phase = f"Update {update + 1}/{updates}"
            for reset in resets:
                if reset.done():
                    reset.result()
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
        if dashboard:
            if updates:
                dashboard.policy_step = steps
            dashboard.phase = "Saving round"
        yield agent, episodes, state, metrics
        if dashboard:
            dashboard.phase = "Waiting for resets"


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


def restore_round(manager, agent, batches, records_dir, restore_checkpoint, dashboard=None):
    """Restore the replay and counters associated with the latest model's transition count."""
    import jax

    saved_step = max(manager.all_steps())
    state = json.loads((records_dir / f"step-{saved_step:012d}.json").read_text())
    agent = restore_checkpoint(manager, agent, step=saved_step)
    for round_id in range(1, state["round"] + 1):
        with (records_dir / f"{round_id:08d}.pkl").open("rb") as stream:
            episodes = pickle.load(stream)
        for slot, (buffer, episode) in enumerate(zip(batches.replay_buffers, episodes, strict=True)):
            if dashboard:
                dashboard.robots[slot].record_episode(episode)
            buffer.insert_episode(episode)
    if dashboard:
        dashboard.round = state["round"]
        # Warmup and collection-only checkpoints still have a transition count.
        dashboard.policy_step = saved_step if int(agent.critic.step) > 0 else 0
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


def initialize_replay(args, paths, camera_keys):
    """Seed model-frame demos once, before collecting or restoring online rounds."""
    from expo_ft.data.replay_buffer import create_replay_buffer
    from expo_ft.env.droid_utils import process_droid_dataset

    datasets = []
    for path in paths:
        dataset = process_droid_dataset(path, args.config_task, num_data=args.num_data)
        if not dataset:
            raise ValueError(f"No demonstrations found in {path}")
        datasets.append(dataset)
    example_action = datasets[0][0]["actions"][np.newaxis]
    rb_args = dict(config=args.config, example_action=example_action, capacity=args.replay_capacity,
                   task_description=args.config_task.language_instruction, replan_steps=args.replan_steps,
                   delay=0, critic_camera_keys=camera_keys)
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


def training_settings(args, run_dir, camera_keys):
    validate_action_space(args.config_task)
    settings = dict(replay_layout="per_robot", model=json.loads(args.config.to_json_best_effort()),
                    task=dict(task_settings(args.config_task), edit_action_xyzg=args.config_task.edit_action_xyzg,
                              critic_camera_keys=list(camera_keys)))
    settings.update({key: getattr(args, key) for key in (
        "robot_ids", "replan_steps", "num_updates", "warmup_episodes", "replay_capacity",
        "batch_size", "utd_ratio", "offline_ratio", "num_data", "seed", "dataset_path", "robot_dataset_path")})
    if "initial_sft_checkpoint" in args.config:
        from expo_ft.utils.train_utils import sft_settings

        settings["sft"] = sft_settings(args.config.initial_sft_checkpoint)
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


def main(_):
    import jax
    import wandb
    from expo_ft.agents import initialize_checkpoint_dir
    from expo_ft.agents.alg.batch_utils import CRITIC_CAMERA_KEYS
    from expo_ft.agents.alg.expo_ft import load_agent, restore_checkpoint, save_checkpoint
    from expo_ft.agents.vla.pi05 import build_pi05
    from expo_ft.data.batch_processor import BatchProcessor
    from expo_ft.data.replay_buffer import _critic_key_to_storage
    from expo_ft.env.env_client import EnvClientWrapper
    from expo_ft.utils.train_utils import init_logging, init_wandb, set_compilation_cache_dir
    import openpi.training.sharding as sharding

    init_logging()
    args = FLAGS
    dashboard = None
    if args.rollout_dashboard:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ValueError("Rollout dashboard requires an interactive terminal (ssh -tt, srun --pty)")
        dashboard = TrainingDashboard(args.robot_ids, args.config_task.auto_reset_steps, args.rollout_mode)
    elif args.rollout_mode == "manual":
        raise ValueError("Manual rollout requires --rollout_dashboard")
    elif args.rollout_mode != "auto":
        raise ValueError(f"Unsupported rollout mode: {args.rollout_mode}")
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
    camera_keys = tuple(args.config_task.get("critic_camera_keys", CRITIC_CAMERA_KEYS))
    settings = training_settings(args, run_dir, camera_keys)
    views = settings["camera_views"]
    records_dir = run_dir / "episodes"
    records_dir.mkdir(exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    manager, resuming = initialize_checkpoint_dir(checkpoint_dir, keep_period=None, overwrite=False, resume=args.resume)
    envs = []
    reset_workers = ThreadPoolExecutor(max_workers=len(args.robot_ids), thread_name_prefix="robot-reset")
    try:
        if args.resume and not resuming:
            raise ValueError("No completed checkpoint to resume")
        mesh = sharding.make_mesh(args.fsdp_devices)
        data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
        replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        set_compilation_cache_dir("multi-robot-expo")
        task_description = args.config_task.language_instruction
        actor, actor_state, target_params, agent_kwargs, metadata = build_pi05(
            args.config, args.seed, mesh, data_sharding, replicated_sharding, resuming, task_description)
        if not 0 < args.replan_steps <= metadata["action_horizon"] < args.replay_capacity:
            raise ValueError("Require replan_steps <= model action horizon < replay_capacity")
        if args.replay_capacity <= args.config_task.auto_reset_steps:
            raise ValueError("Replay must hold more than one complete robot episode")
        buffers, offline = initialize_replay(args, paths, camera_keys)
        batches = BatchProcessor(buffers, offline, data_sharding, args.batch_size, args.utd_ratio,
                                 args.offline_ratio, args.config.get("actor_success_only", False), False)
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
            agent, state = restore_round(manager, agent, batches, records_dir, restore_checkpoint, dashboard)
        init_wandb(checkpoint_dir, resuming, args.project_name, args.run_name)
        wandb.config.update(settings, allow_val_change=resuming)
        for robot_id in args.robot_ids:
            envs.append(EnvClientWrapper(host=args.client_host, port=args.client_port + robot_id,
                env_creation_request=environment_request(
                    args.config_task, robot_id, views, env_usage="train",
                    video_dir=run_dir / "videos" / f"robot{robot_id}", episode_offset=state["round"]),
                lazy=True, timeout=args.rpc_timeout))

        session = dashboard.run(Path(args.rollout_log or run_dir / "rollout.log")) if dashboard else nullcontext()
        with session:
            for agent, episodes, state, metrics in training_rounds(
                    args, agent, batches, envs, state, replicated_sharding, reset_workers, dashboard):
                save_round(args, manager, agent, batches, episodes, state, records_dir, save_checkpoint)
                wandb.log(metrics, step=state["steps"])
                logging.info("Round %d: %d total steps, %d episodes, %d updates", state["round"],
                             state["steps"], state["episodes"], metrics["updates"])
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                logging.exception("Could not close robot environment")
        try:
            reset_workers.shutdown(wait=True, cancel_futures=True)
        finally:
            manager.close()


if __name__ == "__main__":
    app.run(main, flags_parser=parse_flags)
