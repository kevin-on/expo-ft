"""Robot connections, parallel resets and inference for round-based training."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import logging
from pathlib import Path
import threading

import numpy as np

from expo_ft.env.contract import environment_request
from expo_ft.env.control_socket import serve_control
from expo_ft.env.rollout import collect_round, wait_for_workers
from expo_ft.env.training_control import TrainingControl, TrainingStopped


def create_control(args):
    return TrainingControl(args.robot_ids, args.config_task.auto_reset_steps, args.rollout_mode, args.run_name)


def restore_control(control, state, agent):
    control.round = state["round"]
    # Warmup and collection-only checkpoints still have a transition count.
    control.policy_step = state["steps"] if int(agent.critic.step) > 0 else 0


class Collection:
    def __init__(self, args, envs, reset_workers, control):
        self.args = args
        self.envs = envs
        self.reset_workers = reset_workers
        self.control = control
        self.resets = []

    def start_resets(self):
        self.control.check()
        self.resets = [self.reset_workers.submit(self.control.reset_for_round, i, env.reset_only)
                       for i, env in enumerate(self.envs)]

    def before_update(self, update, updates):
        self.control.check()
        self.control.phase = f"Update {update + 1}/{updates}"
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

        wait_for_workers(self.resets, self.control)
        self.control.ready(round_id, [reset.result() for reset in self.resets])
        episodes = collect_round(self.envs, sample, self.args.replan_steps, self.args.config_task.control_hz, self.control)
        return episodes, rng


@contextmanager
def open_collection(args, control, views, episode_offset):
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

        log_path = Path(args.rollout_log or run_dir / "rollout.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger()
        with closing(logging.FileHandler(log_path)) as handler, serve_control(args.control_socket, control.command):
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
            try:
                yield Collection(args, envs, reset_workers, control)
            except TrainingStopped:
                logging.info("Training stopped by operator")
            finally:
                control.stop()
                logger.removeHandler(handler)
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                logging.exception("Could not close robot environment")
        reset_workers.shutdown(wait=True, cancel_futures=True)
