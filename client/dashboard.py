"""Read physical observations and native camera frames from the active client."""

import logging
import threading
import uuid


class Dashboard:
    def __init__(self):
        self._lock = threading.Lock()
        self._environments = {}
        self._initial = {}

    def register(self, env_id, env):
        # READY may precede the first observation. Start the configured producer
        # once at setup, sharing it with rollout and the optional cube recorder.
        try:
            env.camera_reader.start_background_reading()
        except Exception as error:
            logging.getLogger(__name__).warning("Dashboard camera buffer unavailable: %s", error)
        with self._lock:
            self._environments[env_id] = env

    def clear(self):
        with self._lock:
            self._environments.clear()

    def remember_start(self, env_id, env):
        """Retain the owned, physical side image. Encoding stays off the RPC thread."""
        raw = getattr(env, "prev_obs", None)
        if not raw:
            return None
        frame = raw.get("image", {}).get(env.side_camera_id)
        if frame is None:
            return None
        metadata = getattr(env, "observation_metadata", {})
        key = uuid.uuid4().hex
        info = dict(environment_id=env_id, camera_id=env.side_camera_id, initial_id=key,
                    frame_timestamp_ms=metadata.get("frame_received_ms", {}).get("side"),
                    buffer_sequence=metadata.get("buffer_sequence"))
        with self._lock:
            self._initial[key] = (frame, info)
            if len(self._initial) > 4:
                self._initial.pop(next(iter(self._initial)))
        return key

    def request(self, action, view=None, initial_id=None):
        if initial_id is not None and (action != "frame" or view != "side"):
            raise ValueError("Initial frame requires the physical side view")
        if action == "status":
            if view is not None:
                raise ValueError("status takes no arguments")
            return {"state": self.robot_state()}, b""
        if action == "frame":
            if initial_id is None:
                frame, meta = self.camera_frame(view)
            else:
                with self._lock:
                    frame, stored = self._initial[initial_id]
                    meta = stored.copy()
            match frame.shape:
                case _, _, 3:
                    pixel_format = "BGR"
                case _, _, 4:
                    pixel_format = "BGRA"
                case _:
                    raise ValueError(f"Expected a BGR or BGRA frame, got {frame.shape}")
            meta.update(shape=list(frame.shape), dtype=str(frame.dtype), pixel_format=pixel_format)
            return {"frame": meta}, frame.tobytes()
        raise ValueError(f"Unknown dashboard action: {action}")

    def _environment(self):
        if len(self._environments) != 1:
            raise RuntimeError("Dashboard requires exactly one active environment")
        return next(iter(self._environments.items()))

    def robot_state(self):
        """Last physical observation, which can predate a deferred reset."""
        with self._lock:
            env_id, env = self._environment()
            obs = env.prev_obs
        if obs is None:
            return None
        state = obs["robot_state"]
        return dict(
            environment_id=env_id,
            observed_ms=obs["timestamp"]["robot_state"]["read_end"],
            cartesian_position=list(state["cartesian_position"]),
            gripper_position=state["gripper_position"],
            joint_positions=list(state["joint_positions"]),
        )

    def camera_frame(self, view):
        """Return an owned BGR/BGRA frame from the selected physical eye."""
        with self._lock:
            env_id, env = self._environment()
        if view == "side":
            camera_id = env.side_camera_id
        elif view == "wrist":
            camera_id = env.wrist_camera_id
        else:
            raise ValueError(f"Unknown camera view: {view}")
        frame, stamps = env.camera_reader.snapshot(camera_id, after_ms=None)
        with self._lock:
            if self._environment()[1] is not env:
                raise RuntimeError("Environment changed during dashboard capture")
        serial = camera_id.rsplit("_", 1)[0]
        return frame, dict(
            environment_id=env_id,
            camera_id=camera_id,
            frame_timestamp_ms=stamps[serial + "_frame_received"],
            buffer_sequence=stamps["buffer_sequence"],
        )
