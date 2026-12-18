"""One complete rollout round per learner update phase, with no per-step network traffic."""
from contextlib import ExitStack
import json
import logging
import time

import jax
import numpy as np
from openpi_client import msgpack_numpy

from expo_ft.env.contract import expected_camera_views, validate_action_space
from expo_ft.env.training_dashboard import TrainingStopped
from expo_ft.training.collection import create_dashboard, open_collection
from expo_ft.training.learner import finish_round, insert_episodes, open_learner, update_round
from . import snapshot
from .protocol import receive_async, session


def run_learner(args, rollout_link, session_id):
    """Own replay, updates, RNG advancement across phases and all durable state."""
    history = [dict(successes=0, transitions=0, last="-") for _ in args.robot_ids]

    def on_episode(slot, episode):
        record = history[slot]
        record["successes"] += int(episode["success"])
        record["transitions"] += len(episode["transitions"])
        record["last"] = "SUCCESS" if episode["success"] else "FAIL"

    with session(rollout_link, session_id) as peer, ExitStack() as stack:
        learner, batches, state, replicated, views, records_dir, manager = open_learner(args, stack, on_episode)
        sft = json.loads((records_dir.parent / "settings.json").read_text())["sft"]
        local = snapshot.contract(args, views, sft, learner.actor_train_state.params,
                                  learner.actor.train_config.trainable_filter, learner.policy_params())
        hello, _ = peer.receive("hello", None)
        if hello["contract"] != local:
            mismatches = [k for k, v in local.items() if hello["contract"].get(k) != v]
            raise ValueError(f"Rollout and learner settings differ: {mismatches}")
        version = state["steps"] if int(learner.critic.step) else 0
        peer.send("start", None, completed=state["round"], steps=state["steps"],
                  limit=args.max_steps, history=history, version=version)
        first_round = state["round"] + 1
        publish = True
        while state["steps"] < args.max_steps:
            round_id = state["round"] + 1
            request, _ = peer.receive(("ready", "cancelled"), round_id)
            if request["kind"] == "cancelled":
                return state
            started = time.monotonic()
            weights = []
            if publish:
                params = snapshot.transferred(learner.policy_params(), args.config, initial=round_id == first_round)
                weights = snapshot.weight_buffers(params)
                del params
            exported = time.monotonic()
            size = sum(map(len, weights))
            peer.send("policy", round_id, *weights, version=version, rng=np.asarray(learner.rng).tolist())
            del weights
            installed, _ = peer.receive("installed", round_id)
            if installed["version"] != version:
                raise ValueError("Wrong installed policy version")
            ready = time.monotonic()
            result, payload = peer.receive(("episodes", "cancelled"), round_id)
            if result["kind"] == "cancelled":
                peer.send("stopped", round_id)
                return state
            if result["version"] != version or result["robot_ids"] != list(args.robot_ids):
                raise ValueError("Unexpected episode policy version or robot order")
            episodes = msgpack_numpy.unpackb(payload)
            del payload
            if len(episodes) != len(views) or any(
                    not ep["transitions"] or not ep["transitions"][-1]["dones"] for ep in episodes):
                raise ValueError("Expected one complete episode per robot")
            learner = learner.replace(rng=jax.device_put(np.asarray(result["rng"], np.uint32), replicated))
            steps = state["steps"] + insert_episodes(batches, episodes)

            def check_worker(update, updates):
                peer.send("check", round_id, update=update, updates=updates)
                reply, _ = peer.receive(("ready", "cancelled"), round_id)
                if reply["kind"] == "cancelled":
                    raise TrainingStopped

            # Insertion admits the next physical reset. Check it at the same boundaries as local training.
            peer.send("accepted", round_id, steps=steps)
            reply, _ = peer.receive(("ready", "cancelled"), round_id)
            if reply["kind"] == "cancelled":
                return state
            updating = time.monotonic()
            try:
                learner, state, metrics = update_round(
                    args, learner, batches, episodes, state, steps, replicated, check_worker)
            except TrainingStopped:
                return state
            metrics.update({"split/policy_bytes": size, "split/export_seconds": exported - started,
                            "split/publish_seconds": ready - exported, "split/install_seconds": installed["seconds"],
                            "split/update_seconds": time.monotonic() - updating})
            publish = bool(metrics["updates"])
            if publish:
                version = steps
            peer.send("saving", round_id, version=version)
            finish_round(args, manager, learner, batches, episodes, state, metrics, records_dir)
            peer.send("finished", round_id)
        peer.send("stop", state["round"])
        peer.receive("stopped", state["round"])
        return state


def _collect(robots, peer, round_id, policy, rng):
    # A learner abort can arrive while the operator is waiting to start a robot.
    accepted = receive_async(peer, ("accepted", "stopped"), round_id)

    def stop_on_failure(reply):
        if reply.exception() is not None:
            discarding = robots.dashboard.stop() if robots.dashboard else ()
            for i, env in enumerate(robots.envs):
                if i not in discarding:
                    env.close()

    accepted.add_done_callback(stop_on_failure)
    try:
        if not robots.resets:
            robots.start_resets()
        episodes, rng = robots.collect(round_id, policy, rng)
    except TrainingStopped:
        # Drain the outstanding read before either endpoint can close or be reused.
        if accepted.done():
            accepted.result()
        peer.send("cancelled", round_id)
        accepted.result()
        return None
    except Exception:
        if accepted.done():
            accepted.result()
        raise
    return episodes, rng, accepted


def run_rollout_worker(args, learner_link, session_id):
    """Own the inference GPU, robot connections, dashboard and reset workers."""
    from expo_ft.agents.alg.expo import EXPOPolicy
    from expo_ft.utils.train_utils import build_pi05_config, set_compilation_cache_dir

    with session(learner_link, session_id) as peer:
        dashboard = create_dashboard(args)
        if args.config.model_cls != "EXPOLearner" or args.config_task.env_type != "droid":
            raise ValueError("Split training requires EXPO with a DROID task")
        if args.rpc_timeout <= 0 or args.config_task.control_hz <= 0:
            raise ValueError("Require positive rpc_timeout and control_hz")
        validate_action_space(args.config_task)
        views = expected_camera_views(args.robot_ids)
        set_compilation_cache_dir("expo-rollout")
        pi05 = build_pi05_config(args.config, args.base_params)
        policy = EXPOPolicy.create(pi05, args.config_task, args.seed, args.replan_steps)
        identity = snapshot.contract(args, views, pi05.sft_settings, policy.actor_state.params,
                                     policy.actor.train_config.trainable_filter, snapshot.policy_template(policy))
        peer.send("hello", None, contract=identity)
        start, _ = peer.receive("start", None)
        completed, steps, limit = start["completed"], start["steps"], start["limit"]
        if dashboard:
            dashboard.round = completed
            dashboard.policy_step = start["version"]
            for robot, record in zip(dashboard.robots, start["history"], strict=True):
                robot.episodes = completed
                robot.successes = record["successes"]
                robot.transitions = record["transitions"]
                robot.last = record["last"]

        version = None
        expected_version = start["version"]
        with open_collection(args, dashboard, views, completed) as robots:
            while steps < limit:
                round_id = completed + 1
                if dashboard:
                    dashboard.check()
                peer.send("ready", round_id)
                update, payload = peer.receive("policy", round_id)
                incoming = update["version"]
                if incoming != expected_version:
                    raise ValueError("Unexpected rollout policy version")
                install_time = 0.0
                if incoming != version:
                    policy, install_time = snapshot.install(policy, payload, args.config, initial=version is None)
                    version = incoming
                elif payload:
                    raise ValueError("Duplicate policy snapshot")
                del payload
                peer.send("installed", round_id, version=version, seconds=install_time)
                if dashboard:
                    dashboard.policy_step = version
                    dashboard.phase = "Waiting for resets"
                rng = jax.device_put(np.asarray(update["rng"], np.uint32), policy.actor.infer_sharding)
                collected = _collect(robots, peer, round_id, policy, rng)
                if collected is None:
                    return steps
                episodes, rng, accepted = collected
                del collected
                round_steps = sum(len(ep["transitions"]) for ep in episodes)
                if dashboard:
                    dashboard.phase = "Waiting for learner"
                sent = time.monotonic()
                payload = msgpack_numpy.packb(episodes)
                peer.send("episodes", round_id, payload, version=version, robot_ids=list(args.robot_ids),
                          rng=np.asarray(rng).tolist())
                logging.info("Round %d: %d episode bytes sent in %.3fs", round_id, len(payload), time.monotonic() - sent)
                del payload, episodes
                # As in local training, only check for quit at reset and update boundaries
                # after collection. A final round without updates still gets saved.
                accepted, _ = accepted.result()
                if accepted["steps"] != steps + round_steps:
                    raise ValueError("Rollout and learner step counts differ")
                if accepted["steps"] < limit:
                    robots.start_resets()
                peer.send("ready", round_id)
                while True:
                    # Once admitted, quit at the next update boundary. A save in progress
                    # must finish before reporting the committed transition count.
                    message, _ = peer.receive(("check", "saving"), round_id)
                    if message["kind"] == "saving":
                        expected_version = message["version"]
                        if dashboard:
                            dashboard.phase = "Saving round"
                            dashboard.policy_step = expected_version
                        break
                    if message["kind"] != "check":
                        raise ValueError(f"Unexpected update message: {message['kind']}")
                    robots.before_update(message["update"], message["updates"])
                    peer.send("ready", round_id)
                peer.receive("finished", round_id)
                if dashboard:
                    dashboard.phase = "Waiting for resets"
                steps = accepted["steps"]
                completed = round_id
            peer.receive("stop", completed)
        # The dashboard suppresses TrainingStopped when the user quits mid-round.
        if steps < limit:
            peer.send("cancelled", completed + 1)
        else:
            peer.send("stopped", completed)
        return steps
