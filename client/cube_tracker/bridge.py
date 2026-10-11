"""Opt-in private Unix socket exposing existing raw side frames, not robot RPCs."""

import json
import logging
import os
from pathlib import Path
import socket
import socketserver
import threading
import time

MAX_IMAGE_BYTES = 32 * 1024 * 1024


def _line(stream):
    line = stream.readline(65537)
    if not line.endswith(b"\n") or len(line) > 65536:
        raise ValueError("Invalid snapshot message")
    return json.loads(line)


class SnapshotBridge:
    def __init__(self, path):
        self.path = Path(path).expanduser().absolute()
        self._lock = threading.Lock()
        self._environments = {}
        self._server = self._thread = None

    def register(self, env_id, env):
        # Prime the EXISTING configured producer once during environment setup:
        # manual mode may not request any observation before the first Capture.
        # An optional recorder failure must not change create_env RPC behavior.
        try:
            env.camera_reader.start_background_reading()
        except Exception as error:
            logging.getLogger(__name__).warning("Cube buffer unavailable: %s", error)
        with self._lock:
            self._environments[env_id] = env

    def clear(self):
        with self._lock:
            self._environments.clear()

    def capture(self):
        requested_ms = time.time_ns() / 1e6
        with self._lock:
            if len(self._environments) != 1:
                raise RuntimeError(
                    "Exactly one active environment is required in this client"
                )
            env_id, env = next(iter(self._environments.items()))
        camera_id = env.side_camera_id
        frame, stamps = env.camera_reader.snapshot(
            camera_id, after_ms=requested_ms, timeout=3
        )
        with self._lock:
            if self._environments.get(env_id) is not env:
                raise RuntimeError("Environment changed during capture; retry")
        serial = camera_id.rsplit("_", 1)[0]
        return encode_snapshot(frame, dict(
            camera_id=camera_id,
            frame_timestamp_ms=stamps[serial + "_frame_received"],
            requested_ms=requested_ms,
            buffer_sequence=stamps.get("buffer_sequence"),
            environment_id=env_id,
        ))

    def start(self):
        parent = self.path.parent
        parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if parent.stat().st_uid != os.getuid() or parent.stat().st_mode & 0o077:
            raise ValueError(
                "Snapshot socket directory must be owned by you and mode 0700"
            )
        # Never unlink an existing socket: it may belong to a live robot client.
        bridge = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.request.settimeout(5)
                try:
                    request = _line(self.rfile)
                    if request != {"operation": "capture"}:
                        raise ValueError("Only capture is supported")
                    meta, png = bridge.capture()
                    response = dict(ok=True, metadata=meta, image_bytes=len(png))
                except Exception as error:
                    response, png = dict(ok=False, error=str(error)), b""
                try:
                    self.wfile.write(json.dumps(response).encode() + b"\n" + png)
                except OSError:
                    pass

        self._server = socketserver.UnixStreamServer(str(self.path), Handler)
        os.chmod(self.path, 0o600)
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True, name="cube-snapshot"
        )
        self._thread.start()
        return self

    def close(self):
        self.clear()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._thread.join()
            self.path.unlink(missing_ok=True)
            self._server = None


def encode_snapshot(frame, metadata):
    # Imported only when this optional endpoint is actually used. Raw SDK
    # frames are BGR/BGRA, prior to policy resize/crop/mirror or video changes.
    import cv2

    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError("Expected BGR/BGRA side-camera image")
    frame = frame[:, :, :3]
    ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Snapshot PNG encoding failed")
    metadata = dict(metadata,
        width=frame.shape[1],
        height=frame.shape[0],
        raw_unmirrored=True,
        client_pid=os.getpid(),
    )
    return metadata, encoded.tobytes()


def request_snapshot(path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(6)
        try:
            sock.connect(str(path))
        except (FileNotFoundError, ConnectionRefusedError) as exc:
            raise RuntimeError(
                "Waiting for robot client. Start the prepared client with cube snapshots "
                "enabled, then wait for camera environment initialization."
            ) from exc
        sock.sendall(b'{"operation":"capture"}\n')
        with sock.makefile("rb") as stream:
            response = _line(stream)
            if not response.get("ok"):
                raise RuntimeError(response.get("error", "Snapshot failed"))
            size = response["image_bytes"]
            if not isinstance(size, int) or not 0 < size <= MAX_IMAGE_BYTES:
                raise ValueError("Invalid snapshot size")
            png = stream.read(size)
            if len(png) != size:
                raise RuntimeError("Incomplete snapshot")
    return response["metadata"], png
