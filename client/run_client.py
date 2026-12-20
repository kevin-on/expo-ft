"""Rollout client for RL training / eval.

Dials the learner/eval host (which listens) and serves environment operations over
that connection — a direct app-owned socket (no SSH tunnel). We dial because the
robot workstation can't accept inbound connections while the learner/eval host can.
Supports operations: create_env, reset, reset_only, start_episode, step, get_observation, get_info_for_step, render.
"""

import asyncio
import dataclasses
import logging
import json
import os
import select
import socket
import termios
import threading
import time
import tty
from typing import Dict, Any, Optional

import numpy as np
from expo_ft.dashboard import serve
from expo_ft.env.model_frame import ModelFrame
from client.dashboard import Dashboard
from client.real_utils.frame_timing import action_frame_timing
from client.real_utils.reset_guard import check_episode_start, reset_for_episode
import websockets
import websockets.asyncio.client as _client
from websockets.protocol import State
from openpi_client import msgpack_numpy

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import tyro

def load_task_config(config_path: Optional[str]):
    """Load task config from a FILE PATH (or a dotted module path), like config_flags.

    A .py path is loaded by location, not turned into a dotted module name: config file
    names carry speed factors ("hang0.5speed.py") and a dot in the stem is a package
    separator to __import__, so the dotted route cannot import them at all.
    """
    if config_path is None:
        return None

    if config_path.endswith('.py'):
        import importlib.util
        path = os.path.abspath(config_path)
        if not os.path.exists(path):
            raise ImportError(f"Task config '{config_path}' does not exist (looked at {path})")
        # A name, not a module path: the stem may hold dots, and nothing imports it back.
        spec = importlib.util.spec_from_file_location(
            f"_task_config_{os.path.splitext(os.path.basename(path))[0]}", path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            raise ImportError(f"Failed to load task config from '{config_path}': {e}")
    else:
        try:
            module = __import__(config_path.replace('/', '.'), fromlist=['get_config'])
        except Exception as e:
            raise ImportError(f"Failed to load task config from '{config_path}': {e}")

    return module.get_config()


@dataclasses.dataclass
class Args:
    """Configuration arguments for the rollout client.

    Dials the learner/eval host (which listens) and serves environment operations
    over that connection. A direct app-owned socket (no SSH tunnel), so TCP_NODELAY
    keeps per-step latency flat.
    """

    host: str = "localhost"
    port: int = 8102
    config_task_path: str = "configs/task/pick.py"
    step_timing_threshold_ms: float = 30.0
    robot_config: Optional[str] = None
    # CPU encoding threads per MP4 writer (not a process-wide CPU cap).
    video_encoder_threads: int = 2
    # Optional private Unix socket for the independent WS cube recorder.
    cube_snapshot_socket: Optional[str] = None
    # Optional read-only Unix socket for physical robot state and native camera frames.
    dashboard_socket: Optional[str] = None


_cube_snapshot_bridge = None
_env_storage: Dict[str, Any] = {}
_eval_env_ids: set[str] = set()
_config_task_path: Optional[str] = None
_task_config: Optional[Any] = None
_robot_config: dict = {}
_video_encoder_threads: int = 2
# Monotonic suffix so each create_env yields a distinct env_id. Without this, two trainers that share
# one server (same env_name+env_usage) collide on a single env instance and corrupt each other's
# rollouts. Per-job unique ports (see train_robo_car_launch.sh) prevent sharing; this isolates envs
# even if a port is ever reused.
_env_create_counter: int = 0
_step_timing_threshold_ms: float = 30.0

# Human-in-the-loop: lazy spacemouse for droid envs
_spacemouse_policy: Optional[Any] = None
_HUMAN_OVERRIDE_NORM_THRESHOLD = 1e-4


class _ResetPause:
    """Read Space only during reset; leave robot RPCs on their original thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._paused = False
        self._resetting = True
        self._error = None
        self._fd = None
        self._attrs = None
        self._thread = None
        self._logger = logging.getLogger(__name__)

    def __enter__(self):
        try:
            self._fd = os.open("/dev/tty", os.O_RDONLY | os.O_NONBLOCK)
            self._attrs = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd, termios.TCSANOW)
            # Keys entered during rollout must not pause a later reset.
            termios.tcflush(self._fd, termios.TCIFLUSH)
        except (OSError, termios.error) as exc:
            self.__exit__(None, None, None)
            self._logger.warning("[RESET] Space unavailable: %s", exc)
        self._logger.info("[RESET_START]")
        if self._fd is not None:
            self._thread = threading.Thread(target=self._read_keys, daemon=True)
            self._thread.start()
        return self

    def _read_keys(self):
        try:
            while not self._stop.is_set():
                ready, _, _ = select.select([self._fd], [], [], 0.05)
                if not ready:
                    continue
                try:
                    keys = os.read(self._fd, 1024)
                except BlockingIOError:
                    continue
                if not keys:
                    raise OSError("TTY closed")
                for key in keys:
                    if key == ord(" "):
                        with self._lock:
                            if self._stop.is_set():
                                return
                            self._paused = not self._paused
                            self._logger.info(
                                "[%s] %s", "PAUSE" if self._paused else "RESUME",
                                "resetting" if self._resetting else "ready",
                            )
        except (OSError, ValueError) as exc:
            with self._lock:
                self._error = exc

    def reset_done(self):
        with self._lock:
            self._resetting = False
            self._logger.info("[RESET_DONE] %s", "paused" if self._paused else "ready")

    def finish_if_ready(self):
        with self._lock:
            if self._error is not None:
                raise RuntimeError("Reset pause input failed") from self._error
            if self._paused:
                return False
            self._stop.set()
            return True

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._fd is not None:
            try:
                if self._attrs is not None:
                    termios.tcsetattr(self._fd, termios.TCSANOW, self._attrs)
                    termios.tcflush(self._fd, termios.TCIFLUSH)
            finally:
                os.close(self._fd)
                self._fd = None


async def _reset_with_pause(env, websocket):
    with _ResetPause() as pause:
        obs = env.reset()
        pause.reset_done()
        while not pause.finish_if_ready():
            if websocket.state is State.CLOSED:
                raise ConnectionError("Connection closed during reset pause")
            # Yield so websocket keepalive/close handling continues while paused.
            await asyncio.sleep(0.05)
        return obs


def _get_human_override_action(task_config: Optional[Any] = None) -> tuple:
    """Return (action_7d or None, is_human). Assumes 7D action space."""
    global _spacemouse_policy
    if not getattr(task_config, "enable_spacemouse", True):
        return None, False
    try:
        if _spacemouse_policy is None:
            from client.real_utils.spacemouse import SpaceMousePolicy
            _spacemouse_policy = SpaceMousePolicy(
                max_lin_vel=task_config.collect_max_lin_vel,
                max_rot_vel=task_config.collect_max_rot_vel,
                device_number=getattr(task_config, "spacemouse_device_number", 0),
                device_path=getattr(task_config, "spacemouse_device_path", None),
                device_model=getattr(task_config, "spacemouse_model", None),
            )
        action_7d, info = _spacemouse_policy.forward(None, include_info=True)
        is_active = (np.linalg.norm(action_7d[:6]) > _HUMAN_OVERRIDE_NORM_THRESHOLD
                     or info.get("button_pressed", False))
        return (action_7d, True) if is_active else (None, False)
    except Exception as e:
        logging.getLogger(__name__).warning("Spacemouse unavailable (%s), using policy action.", e)
        return None, False


def _override_action(env, external):
    """Both sources supply a physical 7D command before workspace clipping."""
    manual, active = _get_human_override_action(_task_config)
    if external is None or not external.enabled:
        return manual, active
    action = None
    if not active:
        action = external.action(env)
        # Input may arrive during computation, even when an override was cancelled.
        manual, active = _get_human_override_action(_task_config)
    if active:
        external.cancel()
        return manual, True
    if action is None:
        return None, False
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("Expected a finite 7D intervention action")
    return action, True


def _pack_observation_response(response, timing, packer):
    """Pack image arrays once, then append timing to the same MessagePack map.

    packer uses autoreset=False. Packing time excludes the final bytes copy and
    tiny timing entry, which necessarily occur after its measurement.
    """
    packer.reset()
    started = time.perf_counter()
    packer.pack_map_header(len(response) + 1)
    for key, value in response.items():
        packer.pack(key)
        packer.pack(value)
    timing["response_pack_ms"] = (time.perf_counter() - started) * 1000
    packer.pack("observation_timing")
    packer.pack(timing)
    result = packer.bytes()
    packer.reset()
    return result


def _model_observation(env, observation):
    return getattr(env, '_model_frame', ModelFrame()).observation(observation)


async def _handle_environment_request(websocket, dashboard=None, intervention=None):
    """Serve environment operation requests over the dialed connection until it closes."""
    global _task_config, _env_create_counter
    logger = logging.getLogger(__name__)
    packer = msgpack_numpy.Packer()
    timing_packer = msgpack_numpy.Packer(autoreset=False)
    training_id = None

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
                
                external = intervention if training_id is not None and request.get("env_id") == training_id else None
                if external is not None and operation in ("reset", "reset_only", "discard_episode"):
                    external.reset()

                if operation == "create_env":
                    if request.get('coordinate_protocol') != 'ws-model-frame-v1':
                        raise ValueError('Restart both WS and inference with ws-model-frame-v1 code')
                    task_config = load_task_config(_config_task_path)
                    for key, value in _robot_config.items():
                        current = task_config.get(key)
                        if isinstance(current, np.ndarray):
                            value = np.asarray(value, dtype=current.dtype)
                        task_config[key] = value
                    if request.get("expected_camera_views"):
                        from expo_ft.env.sft_eval import validate_camera_views
                        validate_camera_views(task_config, request["expected_camera_views"])
                    if request.get("expected_task_settings"):
                        from expo_ft.env.sft_eval import validate_eval_task
                        validate_eval_task(task_config, request["expected_task_settings"])
                    _task_config = task_config
                    env_name = task_config.env_name
                    env_usage = request["env_usage"]
                    _env_create_counter += 1
                    env_id = f"{env_name}_{env_usage}_{_env_create_counter}"
                    
                    logger.info(f"Creating environment {env_id}...")
                    env_kwargs = dict(task_config)
                    env_kwargs["video_dir"] = request.get("video_dir") or ""
                    env_kwargs["env_usage"] = env_usage
                    env_kwargs["video_encoder_threads"] = _video_encoder_threads
                    coordinated_eval = env_usage == "eval" and request.get("coordinated_eval", False)
                    if (env_usage == "train" or coordinated_eval) and request.get("async_video", False):
                        env_kwargs["async_video"] = True
                    frame = ModelFrame(task_config.get('model_frame'), require_explicit=True)
                    external = intervention if env_usage == "train" else None
                    if external is not None:
                        if training_id is not None:
                            raise ValueError("External intervention requires one training environment per client")
                        env_kwargs["extra_camera_views"] = external.camera_views
                    env = task_config.env(**env_kwargs)
                    if external is not None:
                        training_id = env_id
                    env._coordinated_eval = coordinated_eval
                    env._model_frame = frame
                    _env_storage[env_id] = env
                    if _cube_snapshot_bridge is not None:
                        _cube_snapshot_bridge.register(env_id, env)
                    if dashboard is not None:
                        dashboard.register(env_id, env)
                    if env_usage == "eval" and task_config.env_type == "droid" and not coordinated_eval:
                        _eval_env_ids.add(env_id)
                    logger.info(f"Environment {env_id} created successfully")
                    
                    task_description = task_config.language_instruction
                    response = {"status": "success", "env_id": env_id, "task_description": task_description, "coordinate_protocol": "ws-model-frame-v1"}
                    await websocket.send(packer.pack(response))
                    logger.info(f"Sent create_env response for {env_id}")
                    
                elif operation == "reset":
                    env_id = request["env_id"]
                    env = _env_storage.get(env_id)
                    
                    if env is None:
                        response = {"status": "error", "message": f"Environment {env_id} not found"}
                    else:
                        if env_id in _eval_env_ids:
                            obs = await _reset_with_pause(env, websocket)
                        else:
                            obs = env.reset()
                        response = {
                            "status": "success",
                            "observation": _model_observation(env, obs),
                            "observation_metadata": getattr(env, "observation_metadata", {}),
                            "done": False,
                        }
                    await websocket.send(packer.pack(response))
                    
                elif operation in ("reset_only", "start_episode"):
                    env_id = request["env_id"]
                    env = _env_storage.get(env_id)
                    if env is None:
                        response = {"status": "error", "message": f"Environment {env_id} not found"}
                    elif env_id in _eval_env_ids:
                        response = {"status": "error", "message": "Deferred reset is for training only"}
                    elif operation == "reset_only":
                        # Runs on the existing RPC thread, just like ordinary reset.
                        # No camera frame/episode video frame is captured while waiting.
                        guard = reset_for_episode(env)
                        if external is not None and guard["state"] in ("ready", "recovered"):
                            external.reset(ready=True)
                        response = {"status": "success", "reset_guard": guard}
                    else:
                        # Fresh initial frame; no success detector or terminal handling
                        # before the first action. get_observation records this frame.
                        guard = check_episode_start(env)
                        response = {"status": "success", "reset_guard": guard}
                        if external is not None and guard["state"] != "ready":
                            external.reset(ready=guard["state"] == "recovered")
                        if guard['state'] == 'ready':
                            begin_episode = getattr(env, 'begin_episode', None)
                            if begin_episode is not None:
                                begin_episode()
                            response.update(observation=_model_observation(env, env.get_observation()),
                                            observation_metadata=getattr(env, "observation_metadata", {}))
                            if dashboard is not None:
                                response["initial_id"] = dashboard.remember_start(env_id, env)
                    await websocket.send(packer.pack(response))

                elif operation == "discard_episode":
                    env = _env_storage.get(request["env_id"])
                    if env is None:
                        response = {"status": "error", "message": "Environment not found"}
                    elif not hasattr(env, 'discard_episode'):
                        response = {"status": "error", "message": "Active episode discard is unsupported"}
                    else:
                        response = {"status": "success", "discarded": env.discard_episode()}
                    await websocket.send(packer.pack(response))

                elif operation == "discard_last_episode":
                    env = _env_storage.get(request["env_id"])
                    if env is None or not getattr(env, '_coordinated_eval', False):
                        response = {"status": "error", "message": "Discard requires coordinated eval"}
                    else:
                        response = {"status": "success", "discarded": env.discard_last_episode()}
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
                        frame = getattr(env, "_model_frame", ModelFrame())
                        real_action = frame.action(sent_action)
                        action_type = "policy"
                        is_human = False
                        t_human0 = time.perf_counter()
                        if _task_config is not None and _task_config.env_type == "droid":
                            override, is_human = _override_action(env, external)
                            if is_human:
                                real_action[:] = override
                                action_type = "human"
                        human_ms = (time.perf_counter() - t_human0) * 1000.0
                        sent_is_invalid = np.allclose(sent_action, -1.0)
                        if is_human or not sent_is_invalid:
                            t_env_step0 = time.perf_counter()
                            fallback_send_ms = time.time_ns()/1e6
                            step_result = env.step(real_action)
                            sent_ms = getattr(env, 'last_action_send_ms', fallback_send_ms)
                            env_step_ms = (time.perf_counter() - t_env_step0) * 1000.0
                            executed_action = np.array(
                                step_result["executed_action"],
                                dtype=np.float64,
                            )
                        else:
                            env_step_ms = 0.0
                            executed_action = real_action
                            sent_ms = None

                        frame_timing = action_frame_timing(request.get('observation_metadata'), sent_ms, action_type)
                        logger.info('[timing][frame action] env_id=%s %s', env_id, json.dumps(frame_timing))
                        response = {
                            "action_timing": frame_timing,
                            "status": "success",
                            "action": frame.action(executed_action).tolist(),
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
                    observation_started = time.perf_counter()
                    env_id = request["env_id"]
                    env = _env_storage.get(env_id)

                    if env is None:
                        response = {"status": "error", "message": f"Environment {env_id} not found"}
                    else:
                        obs = env.get_observation()
                        observation_finished = time.perf_counter()
                        # Piggyback termination/detection on the (large) obs response so the
                        # client doesn't need a separate tiny get_info_for_step round-trip.
                        done, success, reward, mask = env.get_info_for_step()
                        if external is not None and done:
                            external.reset()
                        info_finished = time.perf_counter()
                        response = {
                            "status": "success",
                            "observation": _model_observation(env, obs),
                            "observation_metadata": getattr(env, "observation_metadata", {}),
                            "done": bool(done),
                            "success": bool(success),
                            "reward": float(reward),
                            "mask": float(mask),
                        }
                    timing = {}
                    if env is not None:
                        timing = dict(
                            environment=dict(getattr(env, "observation_timing", {})),
                            get_observation_ms=(observation_finished - observation_started) * 1000,
                            termination_ms=(info_finished - observation_finished) * 1000,
                            processing_ms=(time.perf_counter() - observation_started) * 1000,
                        )
                    await websocket.send(_pack_observation_response(response, timing, timing_packer))

                elif operation == "get_info_for_step":
                    env_id = request["env_id"]
                    env = _env_storage.get(env_id)
                    
                    if env is None:
                        response = {"status": "error", "message": f"Environment {env_id} not found"}
                    else:
                        done, success, reward, mask = env.get_info_for_step()
                        if external is not None and done:
                            external.reset()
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
    finally:
        if intervention is not None:
            intervention.reset()
        if dashboard is not None:
            dashboard.clear()
        if _cube_snapshot_bridge is not None:
            _cube_snapshot_bridge.clear()
        for env in _env_storage.values():
            env.close()
        _env_storage.clear()
        _eval_env_ids.clear()


async def _run_client(
    host: str,
    port: int,
    config_task_path: Optional[str],
    step_timing_threshold_ms: float,
    dashboard=None,
    intervention=None,
):
    """Dial the learner/eval host (which listens) and serve operations over that
    connection; redial on disconnect. Direct app-owned socket, so TCP_NODELAY is
    effective and per-step latency stays flat."""
    global _config_task_path, _step_timing_threshold_ms
    _config_task_path = config_task_path
    _step_timing_threshold_ms = step_timing_threshold_ms
    logger = logging.getLogger(__name__)
    uri = f"ws://{host}:{port}"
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
                logger.info("Connected to %s; serving operations.", uri)
                await _handle_environment_request(websocket, dashboard, intervention)
            logger.info("Connection closed; redialing in 5s ...")
        except (OSError, websockets.exceptions.WebSocketException) as e:
            logger.info("Server not reachable (%s); retrying in 5s ...", e)
        await asyncio.sleep(5)


async def main_async(args: Args, intervention=None) -> None:
    """Main async entry point."""
    global _robot_config, _video_encoder_threads, _cube_snapshot_bridge
    if args.video_encoder_threads < 1:
        raise ValueError("video_encoder_threads must be positive")
    _video_encoder_threads = args.video_encoder_threads
    if args.robot_config:
        with open(args.robot_config) as file:
            _robot_config = json.load(file)
    socket_path = args.cube_snapshot_socket or os.environ.get("EXPO_CUBE_SNAPSHOT_SOCKET")
    if socket_path:
        from client.cube_tracker.bridge import SnapshotBridge
        _cube_snapshot_bridge = SnapshotBridge(socket_path).start()
        logging.getLogger(__name__).info("Cube snapshots available at %s", socket_path)
    try:
        dashboard = Dashboard() if args.dashboard_socket else None
        with serve(args.dashboard_socket, dashboard.request if dashboard else None):
            await _run_client(
                args.host, args.port, args.config_task_path, args.step_timing_threshold_ms,
                dashboard=dashboard, intervention=intervention,
            )
    finally:
        if _cube_snapshot_bridge is not None:
            _cube_snapshot_bridge.close()
            _cube_snapshot_bridge = None

def main(args: Args, *, intervention=None) -> None:
    """Main entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logging.getLogger("websockets.server").setLevel(logging.WARNING)
    asyncio.run(main_async(args, intervention))


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)
