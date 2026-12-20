"""Collect one complete episode per robot with a caller-owned policy."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from copy import deepcopy
import logging
import time

import numpy as np

from expo_ft.env.contract import EpisodeStartCancelled, model_inputs


def home_status(result):
    """Recovery is a notice. Only a blocked robot needs an explicit reset."""
    state = result["state"]
    if state == "ready":
        return "READY", ""
    if state == "recovered":
        return "READY", result["message"]
    if state == "blocked":
        return "BLOCKED", result["message"]
    raise ValueError(f"Unknown joint home state: {state}")


def live_hz(step_times):
    times = step_times.copy()  # The worker can append during a redraw.
    if len(times) < 2:
        return None
    elapsed = time.monotonic() - times[0]  # Include the wait for the next step.
    return (len(times) - 1) / elapsed if elapsed > 0 else None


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
    control_steps = reported_steps = 0
    while not stopped.is_set():
        polling = action_type == "human"
        if not plan and not polling:
            # Pi05 preprocessing mutates its input; replay keeps the raw observation.
            plan.extend(sample_actions(deepcopy(observation))[:replan_steps])
        # RPC and inference time are part of the control period.
        if last_dispatch is not None:
            remaining = 1 / control_hz - (time.monotonic() - last_dispatch)
            if stopped.wait(max(0, remaining)):
                return
        if stopped.is_set():
            return
        command = np.zeros_like(action) if polling else plan.popleft()
        last_dispatch = time.monotonic()
        if first_dispatch is None:
            first_dispatch = reported_at = last_dispatch
        elif last_dispatch - reported_at >= 1:
            hz = (control_steps - reported_steps) / (last_dispatch - reported_at)
            logging.info("Robot %d: %.1f Hz (target %.1f)", robot_id, hz, control_hz)
            reported_at, reported_steps = last_dispatch, control_steps
        action, action_type = env.step(command)
        if stopped.is_set():
            return
        if not np.isfinite(action).all():
            raise ValueError(f"Robot {robot_id} returned a nonfinite executed action")
        control_steps += 1
        if action_type == "human":
            is_hil = True
            plan.clear()
        elif action_type == "policy":
            is_hil = False
        else:
            raise ValueError(f"Unsupported action type: {action_type}")
        handoff = polling and not is_hil
        next_observation = env.get_observation()
        if progress is not None:
            progress.record_step(time.monotonic(), is_hil, handoff=handoff)
        next_observation = model_inputs(next_observation)
        done, success, reward, mask = env.get_info_for_step()
        if handoff:
            # The release poll has no policy action. Keep its outcome on the last human action.
            previous = transitions[-1]
            previous["rewards"] = previous["rewards"] + reward
            if done:
                previous.update(dones=True, masks=mask)
        else:
            transitions.append(dict(
                observations=observation, actions=action, rewards=reward,
                masks=mask, dones=done, is_hil=is_hil,
            ))
        observation = next_observation
        if stopped.is_set():
            return
        if done:
            elapsed = last_dispatch - first_dispatch
            hz = (control_steps - 1) / elapsed if elapsed > 0 else None
            logging.info("Robot %d episode: %s Hz (target %.1f)",
                         robot_id, f"{hz:.1f}" if hz is not None else "—", control_hz)
            return dict(transitions=transitions, control_steps=control_steps, success=bool(success), rollout_hz=hz)
        if max_steps is not None and control_steps >= max_steps:
            raise RuntimeError(f"Robot {robot_id} did not terminate at max_steps={max_steps}")


def wait_for_workers(futures, control):
    """Propagate the first failure or quit even when a worker is blocked in an RPC."""
    pending = set(futures)
    while pending:
        done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
        for future in done:
            future.result()
        control.check()


def collect_round(envs, sample_actions, replan_steps, control_hz, control):
    """Return complete episodes in connection order; discard the round on failure.

    Each worker owns its environment and action plan. The caller must serialize
    sample_actions and its policy/RNG changes, finish resets before entering,
    and update only after this returns.
    """
    def collect(i, env):
        while True:
            progress = control.wait_for_start(i, env.reset_only)
            try:
                episode = collect_episode(env, sample_actions, replan_steps, control_hz,
                                          robot_id=control.robot_ids[i], stopped=progress.stopped, progress=progress)
            except EpisodeStartCancelled as exc:
                control.home_checked(i, exc.result)
                continue
            if control.finish(i, episode):
                return episode
            env.discard_episode(control.round)
            home = control.reset_for_round(i, env.reset_only)
            control.home_checked(i, home)

    with ExitStack() as cleanup, ThreadPoolExecutor(max_workers=len(envs)) as workers:
        try:
            episodes = [workers.submit(collect, i, env) for i, env in enumerate(envs)]
            wait_for_workers(episodes, control)
            return [episode.result() for episode in episodes]
        except BaseException:
            discarding = control.stop()
            # Keep sockets with accepted deletes until their workers exit.
            # Close the others now to interrupt blocked accept/recv.
            for i, env in enumerate(envs):
                if i in discarding:
                    cleanup.callback(env.close)
                    continue
                try:
                    env.close()
                except Exception:
                    logging.exception("Could not close robot environment")
            raise
