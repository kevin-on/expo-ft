"""Evaluate SFT or a saved multi-robot EXPO run through the existing rollout clients."""
import argparse
import curses
import dataclasses
import json
import logging
from pathlib import Path
import runpy
import sys
import threading

from ml_collections import ConfigDict
import numpy as np

from expo_ft.env.contract import IMAGE_KEYS, expected_camera_views, task_settings
from expo_ft.env.robot_eval import evaluate


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("sft", "expo"), required=True)
    parser.add_argument("--sft_checkpoint", type=Path, help="Full SFT step directory (SFT evaluation).")
    parser.add_argument("--training_run", type=Path, help="EXPO run containing settings.json and checkpoints/.")
    parser.add_argument("--checkpoint_step", type=int, help="EXPO transition count; defaults to latest.")
    parser.add_argument("--config_task", default="configs/task/pick.py")
    parser.add_argument("--robot_ids", type=int, nargs="+", choices=(0, 1), default=[0, 1])
    parser.add_argument("--num_episodes", type=int, default=10, help="Completed episodes per selected robot.")
    parser.add_argument("--output_dir", type=Path, required=True, help="New directory for this evaluation.")
    parser.add_argument("--client_host", default="0.0.0.0")
    parser.add_argument("--client_port", type=int, default=8102, help="Robot i connects to this port + i.")
    parser.add_argument("--rpc_timeout", type=float, default=300)
    parser.add_argument("--replan_steps", type=int, help="SFT default 8; EXPO uses the saved training value.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fsdp_devices", type=int, default=1)
    parser.add_argument("--client_video_dir", type=Path, help="Absolute video root on WS (default: OUTPUT_DIR/videos).")
    parser.add_argument("--save_video", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.client_video_dir is not None and not args.client_video_dir.is_absolute():
        parser.error("client_video_dir must be an absolute path on the workstation")
    if len(set(args.robot_ids)) != len(args.robot_ids):
        parser.error("robot_ids must be unique")
    if min(args.num_episodes, args.fsdp_devices, args.rpc_timeout) <= 0:
        parser.error("num_episodes, fsdp_devices and rpc_timeout must be positive")
    if args.policy == "sft":
        if args.sft_checkpoint is None or args.training_run is not None or args.checkpoint_step is not None:
            parser.error("SFT requires --sft_checkpoint and does not use EXPO checkpoint options")
    elif args.policy == "expo":
        if args.training_run is None or args.sft_checkpoint is not None:
            parser.error("EXPO requires --training_run and its saved SFT configuration")
    else:
        parser.error(f"Unsupported policy: {args.policy}")
    return args


def evaluation_config(args, task):
    from configs.model import multi_robot_pi_config

    if task.env_type != "droid" or min(task.control_hz, task.auto_reset_steps) <= 0:
        raise ValueError("Evaluation requires a DROID task with positive control_hz and auto_reset_steps")
    if (task.action_space, task.gripper_action_space) != ("cartesian_velocity", "velocity"):
        raise ValueError("Evaluation requires Cartesian velocity and gripper velocity")
    if args.policy == "sft":
        config = multi_robot_pi_config.get_config()
        config.initial_sft_checkpoint = str(args.sft_checkpoint.expanduser().resolve())
        replan_steps = 8 if args.replan_steps is None else args.replan_steps
    elif args.policy == "expo":
        saved = json.loads((args.training_run / "settings.json").read_text())
        expected = dict(task_settings(task), edit_action_xyzg=task.edit_action_xyzg,
                        critic_camera_keys=list(task.get("critic_camera_keys", ("base_0_rgb", "left_wrist_0_rgb"))))
        if saved["task"] != expected:
            raise ValueError("Evaluation task must match the saved EXPO task settings")
        config = ConfigDict(saved["model"])
        replan_steps = saved["replan_steps"]
        if args.replan_steps is not None and args.replan_steps != replan_steps:
            raise ValueError("EXPO evaluation must use the saved replan_steps")
        if "initial_sft_checkpoint" in config:
            from expo_ft.utils.train_utils import sft_settings

            if saved.get("sft") != sft_settings(config.initial_sft_checkpoint):
                raise ValueError("Missing or mismatched SFT config or normalization in settings.json")
    else:
        raise ValueError(f"Unsupported policy: {args.policy}")
    if config.model_cls != "EXPOLearner" or replan_steps <= 0:
        raise ValueError("Expected EXPO configuration and positive replan_steps")
    return config, replan_steps


def load_policy(args, config, task, replan_steps):
    """Return a sampler and checkpoint identity; no dataset or replay is needed."""
    import jax
    from expo_ft.agents.vla.pi05 import Pi05Agent, build_pi05
    from expo_ft.utils.train_utils import build_pi05_config
    from openpi.training import sharding

    if jax.process_count() != 1:
        raise ValueError("Evaluation supports a single process")
    mesh = sharding.make_mesh(args.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    kwargs, sft_config, resize, _ = build_pi05_config(config)
    if replan_steps > sft_config.model.action_horizon:
        raise ValueError("replan_steps exceeds the SFT action horizon")
    action_dim = sft_config.data.output_action_dim
    image_size = task.get("image_size") or (resize, resize)
    dummy = {key: np.full((*image_size, 3), 127, np.uint8) for key in IMAGE_KEYS}
    dummy.update(cartesian_position=np.zeros(6), gripper_position=np.zeros(1),
                 prompt=task.language_instruction)

    if args.policy == "sft":
        actor, state, _ = Pi05Agent.initialize(
            sft_config, mesh, jax.random.PRNGKey(args.seed), resume=False,
            data_sharding=data_sharding, replicated_sharding=replicated,
            default_prompt=task.language_instruction,
            freeze_pi05_encoder=kwargs.get("freeze_pi05_encoder", False),
        )
        actor.action_dim = action_dim
        state = jax.device_put(dataclasses.replace(state, opt_state=()), actor.infer_sharding)

        def sample(rng, observation):
            key, rng = jax.random.split(rng)
            inputs = actor.process_raw_inputs(observation, action_dim, resize)
            actions, _ = actor.sample_actions(inputs, state, key, train=False, num_samples=1)
            return actor.process_transformed_outputs(actions)[0], rng

        checkpoint = dict(path=str(args.sft_checkpoint.expanduser().resolve()))
    elif args.policy == "expo":
        from expo_ft.agents import initialize_checkpoint_dir
        from expo_ft.agents.alg.batch_utils import CRITIC_CAMERA_KEYS, stack_critic_cameras
        from expo_ft.agents.alg.expo_ft import load_agent, restore_checkpoint

        directory = (args.training_run / "checkpoints").expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        manager, _ = initialize_checkpoint_dir(directory, keep_period=None, overwrite=False, resume=True)
        try:
            steps = tuple(manager.all_steps())
            if not steps:
                raise ValueError("No completed EXPO checkpoint")
            step = max(steps) if args.checkpoint_step is None else args.checkpoint_step
            if step not in steps:
                raise ValueError(f"Checkpoint step {step} is not available")
            actor, state, target, kwargs, metadata = build_pi05(
                config, args.seed, mesh, data_sharding, replicated, True, task.language_instruction)
            # Match training's padded state and critic image shapes using the saved transforms.
            inputs = actor.process_raw_inputs(dummy.copy(), action_dim, resize)
            cameras = tuple(task.get("critic_camera_keys", CRITIC_CAMERA_KEYS))
            observation = stack_critic_cameras(inputs["image"], cameras)[0]
            robot_state = inputs["state"][0]
            actor.action_dim, actor.state_dim = action_dim, robot_state.shape[-1]
            kwargs["critic_camera_keys"] = cameras
            agent = load_agent(args.seed, observation, np.zeros(action_dim), robot_state,
                               actor, state, target, kwargs, metadata, mesh, data_sharding,
                               replicated, True, replan_steps, task.language_instruction,
                               task.edit_action_xyzg)
            agent = restore_checkpoint(manager, agent, step=step)
            agent = agent.cache_infer_params()
        finally:
            manager.close()

        def sample(rng, observation):
            actions, sampled_agent, _ = agent.replace(rng=rng).sample_actions(observation)
            return actions, sampled_agent.rng

        checkpoint = dict(path=str(directory), step=step)
    else:
        raise ValueError(f"Unsupported policy: {args.policy}")

    def checked_sample(rng, observation):
        actions, rng = sample(rng, observation)
        actions = np.array(jax.device_get(actions), copy=True)
        if (actions.ndim != 2 or actions.shape[1] != 7 or actions.shape[0] < replan_steps
                or not np.isfinite(actions).all()):
            raise ValueError(f"Policy must return finite (T, 7) actions with T >= {replan_steps}; got {actions.shape}")
        return actions, rng

    # Compile the actual inference path and wait for its output before robots can start.
    key = jax.device_put(jax.random.PRNGKey(args.seed), actor.infer_sharding)
    checked_sample(key, dummy)
    rngs = {robot_id: jax.random.fold_in(key, robot_id) for robot_id in args.robot_ids}
    lock = threading.Lock()

    def locked_sample(robot_id, observation):
        with lock:
            actions, rngs[robot_id] = checked_sample(rngs[robot_id], observation)
            return actions

    return locked_sample, checkpoint


def main(argv=None):
    args = parse_args(argv)
    from expo_ft.env.env_client import EnvClientWrapper

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("Evaluation needs an interactive terminal (use ssh -tt).")
    curses.set_escdelay(25)
    task = runpy.run_path(args.config_task)["get_config"]()
    views = expected_camera_views(args.robot_ids)
    config, replan_steps = evaluation_config(args, task)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(filename=args.output_dir / "eval.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    video_root = args.client_video_dir or args.output_dir / "videos"
    print("Loading checkpoint and warming up inference...", flush=True)
    sample, checkpoint = load_policy(args, config, task, replan_steps)
    settings = dict(policy=args.policy, checkpoint=checkpoint, seed=args.seed,
                    replan_steps=replan_steps, num_episodes=args.num_episodes,
                    client_video_dir=str(video_root) if args.save_video else None,
                    task=task_settings(task), model=json.loads(config.to_json_best_effort()),
                    robot_ports={str(i): args.client_port + i for i in args.robot_ids})
    (args.output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    envs = {}
    try:
        for robot_id in args.robot_ids:
            envs[robot_id] = EnvClientWrapper(host=args.client_host, port=args.client_port + robot_id,
                env_creation_request=dict(env_usage="eval", example_action=task.example_action,
                    expected_robot_id=robot_id,
                    expected_camera_views=views,
                    expected_task_settings=task_settings(task),
                    video_dir=str(video_root / f"robot{robot_id}") if args.save_video else ""),
                recover=False, lazy=True, timeout=args.rpc_timeout)
        curses.wrapper(evaluate, envs, sample, args.num_episodes, replan_steps,
                       task.control_hz, task.auto_reset_steps, args.output_dir)
    finally:
        for env in envs.values():
            env.close()


if __name__ == "__main__":
    main()
