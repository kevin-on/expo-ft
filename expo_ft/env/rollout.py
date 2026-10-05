"""Collect one complete episode per robot with a caller-owned policy."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import logging
import threading
import time

import numpy as np

from expo_ft.env.contract import model_inputs


def collect_round(envs, sample_actions, replan_steps, control_hz):
    """Return complete episodes in connection order; discard the round on failure.

    Each worker owns its environment and action plan. The caller must serialize
    sample_actions and its policy/RNG changes, and update only after this returns.
    """
    stopped = threading.Event()

    def collect(env):
        if stopped.is_set():
            return
        observation = model_inputs(env.reset())
        plan = deque()
        transitions = []
        action_type = "policy"
        last_dispatch = None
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
            action, action_type = env.step(command)
            if action_type == "human":
                plan.clear()
            next_observation = model_inputs(env.get_observation())
            done, success, reward, mask = env.get_info_for_step()
            transitions.append(dict(
                observations=observation, actions=action, rewards=reward,
                masks=mask, dones=done, is_hil=action_type == "human",
            ))
            observation = next_observation
            if done:
                return dict(transitions=transitions, success=bool(success))

    with ThreadPoolExecutor(max_workers=len(envs)) as workers:
        try:
            episodes = [workers.submit(collect, env) for env in envs]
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
