"""Rollout client for RL training / eval.

Dials the learner/eval host (which listens) and serves environment operations over
that connection — a direct app-owned socket (no SSH tunnel). We dial because the
robot workstation can't accept inbound connections while the learner/eval host can.
Supports operations: create_env, reset, reset_only, start_episode, discard_episode, step, get_observation, get_info_for_step, render.
"""

import asyncio
import dataclasses
import logging
import os
import socket
import time
from typing import Dict, Any, Optional

import numpy as np
import websockets
import websockets.asyncio.client as _client
from openpi_client import msgpack_numpy

from client.real_utils.config import check_cameras, load_task_config
from client.real_utils.model_frame import ModelFrame
from expo_ft.env.contract import camera_views, validate_task

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import tyro


@dataclasses.dataclass
class Args:
    """Configuration arguments for the rollout client.

    Dials the learner/eval host (which listens) and serves environment operations
    over that connection. A direct app-owned socket (no SSH tunnel), so TCP_NODELAY
    keeps per-step latency flat.
    """

    robot_config: Optional[str] = None
    launch_controllers: bool = False
    """Start controllers on a standalone DROID server instead of attaching with a robot profile."""
    host: str = "localhost"
    port: int = 8102
    config_task_path: str = "configs/task/pick.py"
    step_timing_threshold_ms: float = 30.0


_env_storage: Dict[str, Any] = {}
_config_task_path: Optional[str] = None
_task_config: Optional[Any] = None
# Monotonic suffix so each create_env yields a distinct env_id. Without this, two trainers that share
# one server (same env_name+env_usage) collide on a single env instance and corrupt each other's
# rollouts. Per-job unique ports (see train_robo_car_launch.sh) prevent sharing; this isolates envs
# even if a port is ever reused.
_env_create_counter: int = 0
_step_timing_threshold_ms: float = 30.0

# Profile training opens the device before robot setup. Legacy clients open it on first use.
_spacemouse_policy: Optional[Any] = None
_HUMAN_OVERRIDE_NORM_THRESHOLD = 1e-4


def _spacemouse(task_config):
    global _spacemouse_policy
    if _spacemouse_policy is None:
        from client.real_utils.spacemouse import spacemouse_policy
        _spacemouse_policy = spacemouse_policy(task_config)
    return _spacemouse_policy


def _get_human_override_action(task_config: Optional[Any] = None, *, include_gripper=False) -> tuple:
    """Return (action_7d or None, is_human). Assumes 7D action space."""
    action_7d, info = _spacemouse(task_config).forward(None, include_info=True)
    is_active = np.linalg.norm(action_7d[:6]) > _HUMAN_OVERRIDE_NORM_THRESHOLD
    if include_gripper:
        is_active = is_active or info.get("button_pressed", False) or info.get("gripper_changed", False)
    return (action_7d, True) if is_active else (None, False)


async def _handle_environment_request(websocket, frame=None, *, robot_profile=False):
    """Serve environment operation requests over the dialed connection until it closes."""
    global _task_config, _env_create_counter
    logger = logging.getLogger(__name__)
    packer = msgpack_numpy.Packer()

    # Disable Nagle on this socket: tiny response frames (info/step) otherwise stall
    # ~40ms on the delayed-ACK timer. Effective on a direct app-owned socket.
    try:
        sock = websocket.transport.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except Exception as e:
        logger.warning("Could not set TCP_NODELAY on socket: %s", e)

    try:
        while True:
            try:
                request = msgpack_numpy.unpackb(await websocket.recv())
                operation = request.get("operation")
                
                if operation == "create_env":
                    task_config = _task_config if robot_profile else load_task_config(_config_task_path)
                    if robot_profile or "expected_robot_id" in request:
                        validate_task(task_config, request.get("expected_task_settings"))
                        expected_id = request["expected_robot_id"]
                        actual_id = task_config.get("robot_id")
                        if expected_id is not None and expected_id != actual_id:
                            raise ValueError(f"Robot ID mismatch: expected {expected_id}, got {actual_id}")
                        expected = request.get("expected_camera_views", {}).get(str(actual_id))
                        actual = camera_views(task_config)
                        if expected != actual:
                            raise ValueError(f"Robot {actual_id} camera mismatch: expected {expected}, got {actual}")
                    _task_config = task_config
                    env_name = task_config.env_name
                    env_usage = request["env_usage"]
                    if env_usage not in ("train", "eval"):
                        raise ValueError(f"Unsupported env_usage: {env_usage}")
                    _env_create_counter += 1
                    env_id = f"{env_name}_{env_usage}_{_env_create_counter}"
                    
                    logger.info(f"Creating environment {env_id}...")
                    env_kwargs = dict(task_config)
                    env_kwargs["video_dir"] = request.get("video_dir") or ""
                    if env_usage == "train":
                        env_kwargs["episode_offset"] = request.get("episode_offset", 0)
                    env_kwargs["env_usage"] = env_usage
                    profile_eval = robot_profile and env_usage == "eval"
                    if profile_eval and not env_kwargs["video_dir"]:
                        env_kwargs["record_camera"] = None
                    enable_mouse = (not profile_eval and task_config.env_type == "droid"
                                    and task_config.get("enable_spacemouse", True))
                    if robot_profile:
                        check_cameras(env_kwargs)
                        if enable_mouse:
                            _spacemouse(task_config)
                    env = task_config.env(**env_kwargs)
                    env.enable_spacemouse = enable_mouse
                    _env_storage[env_id] = env
                    logger.info(f"Environment {env_id} created successfully")
                    
                    task_description = task_config.language_instruction
                    response = {"status": "success", "env_id": env_id, "task_description": task_description}
                    if robot_profile:
                        response["robot_id"] = actual_id
                    await websocket.send(packer.pack(response))
                    logger.info(f"Sent create_env response for {env_id}")
                    
                elif operation == "reset":
                    env_id = request["env_id"]
                    env = _env_storage.get(env_id)
                    
                    if env is None:
                        response = {"status": "error", "message": f"Environment {env_id} not found"}
                    else:
                        obs = env.reset()
                        if frame is not None:
                            obs = frame.observation(obs)
                        response = {
                            "status": "success",
                            "observation": obs,
                            "done": False,
                        }
                    await websocket.send(packer.pack(response))
                    
                elif operation in ("reset_only", "start_episode", "discard_episode"):
                    env_id = request["env_id"]
                    env = _env_storage.get(env_id)
                    if env is None:
                        response = {"status": "error", "message": f"Environment {env_id} not found"}
                    elif operation == "reset_only":
                        response = {"status": "success", "home": env.reset_for_episode()}
                    elif operation == "start_episode":
                        home, obs = env.start_episode()
                        response = {"status": "success", "home": home}
                        if obs is not None:
                            response["observation"] = frame.observation(obs) if frame is not None else obs
                    elif operation == "discard_episode":
                        env.discard_episode(request["episode"])
                        response = {"status": "success"}
                    await websocket.send(packer.pack(response))

                elif operation == "step":
                    step_rpc_start = time.perf_counter()
                    env_id = request["env_id"]
                    sent_action = np.array(request["action"])
                    env = _env_storage.get(env_id)
                    
                    if env is None:
                        response = {"status": "error", "message": f"Environment {env_id} not found"}
                    else:
                        sent_action = sent_action.astype(np.float64)
                        if not np.isfinite(sent_action).all():
                            logger.warning(
                                "Action contains NaN/Inf; replacing with zeros. "
                                "Check policy inputs (observations, encoder), training stability, or checkpoint."
                            )
                            sent_action = np.where(np.isfinite(sent_action), sent_action, 0.0)
                        real_action = frame.action(sent_action) if frame is not None else sent_action.copy()
                        action_type = "policy"
                        is_human = False
                        t_human0 = time.perf_counter()
                        if env.enable_spacemouse:
                            sm_action, is_human = _get_human_override_action(
                                _task_config, include_gripper=robot_profile)
                            if is_human and sm_action is not None:
                                real_action[:6] = sm_action[:6]
                                real_action[6] = sm_action[6]
                                action_type = "human"
                        human_ms = (time.perf_counter() - t_human0) * 1000.0
                        sent_is_invalid = np.allclose(sent_action, -1.0)
                        if is_human or not sent_is_invalid:
                            t_env_step0 = time.perf_counter()
                            step_result = env.step(real_action)
                            env_step_ms = (time.perf_counter() - t_env_step0) * 1000.0
                            executed_action = np.array(
                                step_result["executed_action"],
                                dtype=np.float64,
                            )
                        else:
                            env_step_ms = 0.0
                            executed_action = real_action

                        if frame is not None:
                            executed_action = frame.action(executed_action)
                        response = {
                            "status": "success",
                            "action": executed_action.tolist(),
                            "action_type": action_type,
                        }
                    t_send0 = time.perf_counter()
                    await websocket.send(packer.pack(response))
                    step_rpc_ms = (time.perf_counter() - step_rpc_start) * 1000.0
                    send_ms = (time.perf_counter() - t_send0) * 1000.0
                    if operation == "step" and step_rpc_ms >= _step_timing_threshold_ms:
                        logger.warning(
                            "[timing][server step] env_id=%s total=%.1fms human=%.1f env_step=%.1f send=%.1f "
                            "action_type=%s invalid=%s",
                            env_id,
                            step_rpc_ms,
                            human_ms if env is not None else 0.0,
                            env_step_ms if env is not None else 0.0,
                            send_ms,
                            action_type if env is not None else "missing_env",
                            sent_is_invalid if env is not None else False,
                        )

                elif operation == "get_observation":
                    env_id = request["env_id"]
                    env = _env_storage.get(env_id)

                    if env is None:
                        response = {"status": "error", "message": f"Environment {env_id} not found"}
                    else:
                        obs = env.get_observation()
                        if frame is not None:
                            obs = frame.observation(obs)
                        # Piggyback termination/detection on the (large) obs response so the
                        # client doesn't need a separate tiny get_info_for_step round-trip.
                        done, success, reward, mask = env.get_info_for_step()
                        response = {
                            "status": "success",
                            "observation": obs,
                            "done": bool(done),
                            "success": bool(success),
                            "reward": float(reward),
                            "mask": float(mask),
                        }
                    await websocket.send(packer.pack(response))

                elif operation == "get_info_for_step":
                    env_id = request["env_id"]
                    env = _env_storage.get(env_id)
                    
                    if env is None:
                        response = {"status": "error", "message": f"Environment {env_id} not found"}
                    else:
                        done, success, reward, mask = env.get_info_for_step()
                        response = {
                            "status": "success",
                            "done": bool(done),
                            "success": bool(success),
                            "reward": float(reward),
                            "mask": float(mask),
                        }
                    await websocket.send(packer.pack(response))

                elif operation == "render":
                    env_id = request["env_id"]
                    env = _env_storage.get(env_id)

                    if env is None:
                        response = {"status": "error", "message": f"Environment {env_id} not found"}
                    elif not hasattr(env, "render"):
                        response = {"status": "error", "message": "Environment does not support render"}
                    else:
                        response = {
                            "status": "success",
                            "frame": np.asarray(env.render()),
                        }
                    await websocket.send(packer.pack(response))

                else:
                    response = {"status": "error", "message": f"Unknown operation: {operation}"}
                    await websocket.send(packer.pack(response))
            
            except websockets.exceptions.ConnectionClosed:
                logger.debug(f"Connection closed by client {websocket.remote_address}")
                break
            except Exception as e:
                logger.error(f"Error handling request: {e}", exc_info=True)
                try:
                    response = {"status": "error", "message": str(e)}
                    await websocket.send(packer.pack(response))
                except websockets.exceptions.ConnectionClosed:
                    logger.debug("Connection closed while sending error response")
                    break
                
    except websockets.exceptions.ConnectionClosed:
        logger.debug(f"Connection closed: {websocket.remote_address}")
    except Exception as e:
        logger.error(f"Unexpected error in request handler: {e}", exc_info=True)


async def _run_client(
    host: str,
    port: int,
    config_task_path: Optional[str],
    step_timing_threshold_ms: float,
    robot_config: Optional[str] = None,
    launch_controllers: bool = False,
):
    """Dial the learner/eval host (which listens) and serve operations over that
    connection. Legacy mode redials on disconnect; robot-profile mode exits after
    a connected session ends so an interrupted episode cannot resume."""
    global _config_task_path, _step_timing_threshold_ms, _task_config
    _config_task_path = config_task_path
    frame = None
    logger = logging.getLogger(__name__)
    if robot_config:
        _task_config = load_task_config(config_task_path, robot_config)
        _task_config.launch_controller = launch_controllers
        frame = ModelFrame(_task_config.get("model_frame"), require_explicit=True)
        if frame.mirror_robot_coordinates and _task_config.action_space != "cartesian_velocity":
            raise ValueError("Mirrored robots require cartesian_velocity actions")
        logger.info("Workstation config: robot_profile=%s task=%s settings=%s",
                    robot_config, config_task_path, _task_config.to_dict())
    _step_timing_threshold_ms = step_timing_threshold_ms
    uri = f"ws://{host}:{port}"
    connected = False
    while True:
        try:
            logger.info("Dialing learner/eval server at %s ...", uri)
            async with _client.connect(
                uri,
                compression=None,
                max_size=None,
                ping_interval=None,
                ping_timeout=None,
                close_timeout=100,
            ) as websocket:
                connected = True
                logger.info("Connected to %s; serving operations.", uri)
                try:
                    await _handle_environment_request(websocket, frame, robot_profile=bool(robot_config))
                finally:
                    if robot_config:
                        environments = list(_env_storage.values())
                        _env_storage.clear()
                        for env in environments:
                            try:
                                env.close()
                            except Exception as e:
                                logger.warning("Could not close robot environment: %s", e)
            if robot_config:
                return
            logger.info("Connection closed; redialing in 5s ...")
        except (OSError, websockets.exceptions.WebSocketException) as e:
            if robot_config and connected:
                raise
            logger.info("Server not reachable (%s); retrying in 5s ...", e)
        await asyncio.sleep(5)


async def main_async(args: Args) -> None:
    """Main async entry point."""
    await _run_client(
        args.host,
        args.port,
        args.config_task_path,
        args.step_timing_threshold_ms,
        args.robot_config,
        args.launch_controllers,
    )

def main(args: Args) -> None:
    """Main entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logging.getLogger("websockets.server").setLevel(logging.WARNING)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)
