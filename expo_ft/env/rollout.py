"""Collect one complete episode per robot with a caller-owned policy."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import logging
import threading
import time

import numpy as np

from expo_ft.env.contract import model_inputs


def collect_episode(env, sample_actions, replan_steps, control_hz, *, robot_id, stopped,
                    progress=None, max_steps=None):
    """Collect one episode after reset. The caller owns cancellation and the policy."""
    if stopped.is_set():
        return
    observation = model_inputs(env.start_episode())
    plan = deque()
    transitions = []
    action_type = "policy"
    last_dispatch = None
    first_dispatch = reported_at = None
    reported_steps = 0
    while not stopped.is_set():
        if not plan and action_type != "human":
            # Pi05 preprocessing mutates its input; replay keeps the raw observation.
            plan.extend(sample_actions(deepcopy(observation))[:replan_steps])
        # RPC and inference time are part of the control period.
        if last_dispatch is not None:
            remaining = 1 / control_hz - (time.monotonic() - last_dispatch)
            if stopped.wait(max(0, remaining)):
                return
        if stopped.is_set():
            return
        command = plan.popleft() if plan else np.zeros_like(action)
        last_dispatch = time.monotonic()
        if first_dispatch is None:
            first_dispatch = reported_at = last_dispatch
        elif last_dispatch - reported_at >= 1:
            hz = (len(transitions) - reported_steps) / (last_dispatch - reported_at)
            logging.info("Robot %d: %.1f Hz (target %.1f)", robot_id, hz, control_hz)
            reported_at, reported_steps = last_dispatch, len(transitions)
        action, action_type = env.step(command)
        if action_type == "human":
            plan.clear()
        next_observation = env.get_observation()
        if progress is not None:
            progress.step_times.append(time.monotonic())
            progress.steps = len(transitions) + 1
        next_observation = model_inputs(next_observation)
        done, success, reward, mask = env.get_info_for_step()
        transitions.append(dict(
            observations=observation, actions=action, rewards=reward,
            masks=mask, dones=done, is_hil=action_type == "human",
        ))
        observation = next_observation
        if stopped.is_set():
            return
        if done:
            elapsed = last_dispatch - first_dispatch
            hz = (len(transitions) - 1) / elapsed if elapsed > 0 else None
            logging.info("Robot %d episode: %s Hz (target %.1f)",
                         robot_id, f"{hz:.1f}" if hz is not None else "—", control_hz)
            return dict(transitions=transitions, success=bool(success), rollout_hz=hz)
        if max_steps is not None and len(transitions) >= max_steps:
            raise RuntimeError(f"Robot {robot_id} did not terminate at max_steps={max_steps}")


def collect_round(envs, sample_actions, replan_steps, control_hz, *, robot_ids=None):
    """Return complete episodes in connection order; discard the round on failure.

    Each worker owns its environment and action plan. The caller must serialize
    sample_actions and its policy/RNG changes, finish resets before entering,
    and update only after this returns. robot_ids labels the control-rate logs;
    omitted labels default to connection order.
    """
    stopped = threading.Event()

    with ThreadPoolExecutor(max_workers=len(envs)) as workers:
        try:
            episodes = [
                workers.submit(collect_episode, env, sample_actions, replan_steps, control_hz,
                               robot_id=i if robot_ids is None else robot_ids[i], stopped=stopped)
                for i, env in enumerate(envs)
            ]
            for episode in as_completed(episodes):
                episode.result()
            return [episode.result() for episode in episodes]
        except BaseException:
            stopped.set()
            # Close before joining: another worker may be blocked in accept/recv.
            for env in envs:
                try:
                    env.close()
                except Exception:
                    logging.exception("Could not close robot environment")
            raise
