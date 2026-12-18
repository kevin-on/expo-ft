"""Robot connections, parallel resets and inference for round-based training."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import logging
from pathlib import Path
import sys
import threading

import numpy as np

from expo_ft.env.contract import environment_request
from expo_ft.env.rollout import collect_round, wait_for_workers
from expo_ft.env.training_dashboard import TrainingDashboard


def create_dashboard(args):
    dashboard = None
    if args.rollout_dashboard:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ValueError("Rollout dashboard requires an interactive terminal (ssh -tt, srun --pty)")
        dashboard = TrainingDashboard(args.robot_ids, args.config_task.auto_reset_steps, args.rollout_mode)
    elif args.rollout_mode == "manual":
        raise ValueError("Manual rollout requires --rollout_dashboard")
    elif args.rollout_mode != "auto":
        raise ValueError(f"Unsupported rollout mode: {args.rollout_mode}")
    return dashboard


def restore_dashboard(dashboard, state, agent):
    dashboard.round = state["round"]
    # Warmup and collection-only checkpoints still have a transition count.
    dashboard.policy_step = state["steps"] if int(agent.critic.step) > 0 else 0


class Collection:
    def __init__(self, args, envs, reset_workers, dashboard=None):
        self.args = args
        self.envs = envs
        self.reset_workers = reset_workers
        self.dashboard = dashboard
        self.resets = []

    def start_resets(self):
        if self.dashboard:
            self.dashboard.check()
            self.resets = [self.reset_workers.submit(self.dashboard.reset_for_round, i, env.reset_only)
                           for i, env in enumerate(self.envs)]
        else:
            self.resets = [self.reset_workers.submit(env.reset_only) for env in self.envs]

    def before_update(self, update, updates):
        if self.dashboard:
            self.dashboard.check()
            self.dashboard.phase = f"Update {update + 1}/{updates}"
        for reset in self.resets:
            if reset.done():
                reset.result()

    def collect(self, round_id, policy, rng):
        import jax

        infer_lock = threading.Lock()

        def sample(observation):
            nonlocal rng
            with infer_lock:
                actions, rng, _ = policy.sample_actions(observation, rng)
                return np.array(jax.device_get(actions), copy=True)

        wait_for_workers(self.resets, self.dashboard)
        if self.dashboard:
            self.dashboard.ready(round_id, [reset.result() for reset in self.resets])
        episodes = collect_round(self.envs, sample, self.args.replan_steps, self.args.config_task.control_hz,
                                 self.dashboard, robot_ids=self.args.robot_ids)
        return episodes, rng


@contextmanager
def open_collection(args, dashboard, views, episode_offset):
    from expo_ft.env.env_client import EnvClientWrapper

    run_dir = Path(args.output_dir).resolve() / args.run_name
    envs = []
    reset_workers = ThreadPoolExecutor(max_workers=len(args.robot_ids), thread_name_prefix="robot-reset")
    try:
        for robot_id in args.robot_ids:
            envs.append(EnvClientWrapper(host=args.client_host, port=args.client_port + robot_id,
                env_creation_request=environment_request(
                    args.config_task, robot_id, views, env_usage="train",
                    video_dir=run_dir / "videos" / f"robot{robot_id}", episode_offset=episode_offset),
                lazy=True, timeout=args.rpc_timeout))

        session = dashboard.run(Path(args.rollout_log or run_dir / "rollout.log")) if dashboard else nullcontext()
        with session:
            yield Collection(args, envs, reset_workers, dashboard)
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                logging.exception("Could not close robot environment")
        reset_workers.shutdown(wait=True, cancel_futures=True)
