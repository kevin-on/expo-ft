"""WS-only cube recorder. Start with python -m client.cube_tracker.server --help."""

import os

# This is a separate process, not the robot client: bound numeric worker pools.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
from datetime import datetime, timezone
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit
import uuid

import cv2
import numpy as np
from .bridge import request_snapshot
from .estimator import estimate, validate_calibration


def atomic_write(path, data):
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class Recorder:
    def __init__(self, root, calibrations, sockets, offline_frames=None):
        self.root = Path(root).expanduser().absolute()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lockfile = (self.root / ".recorder.lock").open("a")
        try:
            fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.calibrations, self.sockets = calibrations, sockets
            self.offline_frames = offline_frames or {}
            self.capture_lock = threading.Lock()
            self.records_lock = threading.Lock()
            for cal in calibrations.values():
                validate_calibration(cal)
            config_path = self.root / "calibration.json"
            if config_path.exists():
                if json.loads(config_path.read_text()) != calibrations:
                    raise ValueError(
                        "Save root has different calibration; use a new save root"
                    )
            else:
                atomic_write(config_path, json.dumps(calibrations, indent=2).encode())
            settings_path = self.root / "session.json"
            self.settings = (
                json.loads(settings_path.read_text())
                if settings_path.exists()
                else {"experiment_name": ""}
            )
            (self.root / "images").mkdir(exist_ok=True)
            records_path = self.root / "records.jsonl"
            self.records = (
                [
                    json.loads(line)
                    for line in records_path.read_text().splitlines()
                    if line
                ]
                if records_path.exists()
                else []
            )
        except Exception:
            self.lockfile.close()
            raise

    def close(self):
        self.lockfile.close()

    def state(self):
        with self.records_lock:
            records = list(self.records)
        return dict(
            robots=list(self.calibrations),
            calibrations=self.calibrations,
            records=records,
            save_root=str(self.root),
            offline=bool(self.offline_frames),
            experiment_name=self.settings["experiment_name"],
        )

    def active_records(self):
        superseded = {r.get("supersedes") for r in self.records}
        return [
            r
            for r in self.records
            if not r.get("deleted") and r["capture_id"] not in superseded
        ]

    def save_records(self, records):
        # Publish in-memory state only after the durable file replacement succeeds.
        with self.records_lock:
            atomic_write(
                self.root / "records.jsonl",
                "".join(
                    json.dumps(r, allow_nan=False) + "\n" for r in records
                ).encode(),
            )
            self.records = records

    def edit(self, capture_id, *, outcome=None, deleted=None):
        with self.capture_lock:
            current = next(
                (r for r in self.records if r["capture_id"] == capture_id), None
            )
            if current is None:
                raise ValueError("Unknown capture")
            if outcome is not None:
                if outcome not in ("unlabeled", "success", "failure"):
                    raise ValueError("Invalid outcome")
                if current not in self.active_records() or current["result"] is None:
                    raise ValueError(
                        "Recapture a valid position before marking its outcome"
                    )
            if deleted is not None and type(deleted) is not bool:
                raise ValueError("deleted must be a boolean")
            edited = dict(current, updated_at=datetime.now(timezone.utc).isoformat())
            if outcome is not None:
                edited["outcome"] = outcome
                edited["success"] = (
                    None if outcome == "unlabeled" else outcome == "success"
                )
            if deleted is not None:
                edited["deleted"] = deleted
            self.save_records([edited if r is current else r for r in self.records])
            return edited

    def clear(self):
        with self.capture_lock:
            timestamp = datetime.now(timezone.utc).isoformat()
            self.save_records(
                [dict(r, deleted=True, updated_at=timestamp) for r in self.records]
            )
        return {"cleared": True}

    def settings_update(self, experiment_name):
        if not isinstance(experiment_name, str) or len(experiment_name) > 1024:
            raise ValueError("Experiment name must be text, at most 1024 characters")
        with self.capture_lock:
            settings = {"experiment_name": experiment_name}
            atomic_write(self.root / "session.json", json.dumps(settings).encode())
            self.settings = settings
        return settings

    def capture(self, robot, replace_id=None):
        if robot not in self.calibrations:
            raise ValueError("Unknown robot")
        if not self.capture_lock.acquire(blocking=False):
            raise RuntimeError("A capture is already in progress")
        try:
            if replace_id:
                previous = [r for r in self.active_records() if r["robot_id"] == robot]
                if not previous or previous[-1]["capture_id"] != replace_id:
                    raise ValueError(
                        "Recapture must reference the latest record for this robot"
                    )
                if previous[-1].get("outcome", "unlabeled") != "unlabeled":
                    raise ValueError(
                        "Use Capture for a new position after marking an outcome"
                    )
            cal = self.calibrations[robot]
            requested = time.time_ns() / 1e6
            if robot in self.offline_frames:
                png = Path(self.offline_frames[robot]).read_bytes()
                meta = dict(
                    camera_id=cal["camera_id"],
                    offline=True,
                    frame_timestamp_ms=None,
                    requested_ms=requested,
                    raw_unmirrored=True,
                )
            else:
                meta, png = request_snapshot(self.sockets[robot])
                if meta["frame_timestamp_ms"] <= meta["requested_ms"]:
                    raise ValueError("Snapshot predates capture request")
            if (
                meta["camera_id"] != cal["camera_id"]
                or meta.get("raw_unmirrored") is not True
            ):
                raise ValueError(
                    "Snapshot camera/eye or coordinate convention differs from calibration"
                )
            image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            if image is None or list(image.shape[:2][::-1]) != cal["image_size"]:
                raise ValueError(
                    "Snapshot resolution differs from calibration; recalibrate"
                )
            result, error = None, None
            try:
                result = estimate(image, cal)
            except ValueError as exc:
                error = str(exc)
            capture_id = uuid.uuid4().hex
            image_path = "images/" + capture_id + ".png"
            record = dict(
                capture_id=capture_id,
                robot_id=robot,
                recorded_at=datetime.now(timezone.utc).isoformat(),
                calibration_id=cal["calibration_id"],
                image_path=image_path,
                source=meta,
                result=result,
                error=error,
                supersedes=replace_id,
                outcome="unlabeled",
                success=None,
            )
            atomic_write(self.root / image_path, png)
            try:
                self.save_records(self.records + [record])
            except Exception:
                (self.root / image_path).unlink(missing_ok=True)
                raise
            return record
        finally:
            self.capture_lock.release()


def make_server(recorder, port=8765):
    page = Path(__file__).with_name("index.html")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, content_type="application/json"):
            if content_type == "application/json":
                body = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.reply(200, page.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self.reply(200, recorder.state())
            elif re.fullmatch(r"/images/[a-f0-9]{32}\.png", path):
                file = recorder.root / path.lstrip("/")
                if file.is_file():
                    self.reply(200, file.read_bytes(), "image/png")
                else:
                    self.reply(404, dict(error="Image not found"))
            else:
                self.reply(404, dict(error="Not found"))

        def do_POST(self):
            if self.path not in (
                "/api/capture",
                "/api/record",
                "/api/settings",
                "/api/clear",
            ):
                self.reply(404, dict(error="Not found"))
                return
            # No CORS; this custom header prevents cross-site form/fetch writes.
            if self.headers.get("X-Cube-Tracker") != "1":
                self.reply(403, dict(error="Use the cube recorder page"))
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/capture":
                    result = recorder.capture(
                        str(data["robot"]), data.get("replace_id")
                    )
                elif self.path == "/api/record":
                    result = recorder.edit(
                        data["capture_id"],
                        outcome=data.get("outcome"),
                        deleted=data.get("deleted"),
                    )
                elif self.path == "/api/settings":
                    result = recorder.settings_update(data["experiment_name"])
                else:
                    result = recorder.clear()
                self.reply(200, result)
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, dict(error=str(exc)))
            except Exception as exc:
                self.reply(503, dict(error=str(exc)))

        def log_message(self, fmt, *args):
            if self.command == "POST":
                super().log_message(fmt, *args)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save-root", type=Path, required=True)
    ap.add_argument("--robots", nargs="+", choices=["0", "1"], default=["0", "1"])
    ap.add_argument(
        "--calibration-dir", type=Path, default=Path("configs/cube_tracker")
    )
    ap.add_argument(
        "--socket-dir", type=Path, default=Path(f"/tmp/expo-cube-tracker-{os.getuid()}")
    )
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--offline-frame",
        action="append",
        default=[],
        metavar="ROBOT=PNG",
        help="Explicit offline demo; requires a saved frame for every selected robot",
    )
    args = ap.parse_args()
    offline = dict(value.split("=", 1) for value in args.offline_frame)
    if offline and set(offline) != set(args.robots):
        ap.error("Offline mode requires a frame for every selected robot")
    cv2.setNumThreads(1)
    calibrations = {
        r: json.loads((args.calibration_dir / f"robot-{r}.json").read_text())
        for r in args.robots
    }
    sockets = {r: args.socket_dir / f"robot-{r}.sock" for r in args.robots}
    recorder = Recorder(args.save_root, calibrations, sockets, offline)
    server = make_server(recorder, args.port)
    print(
        f"Cube recorder: http://127.0.0.1:{server.server_port} | saving to {recorder.root}",
        flush=True,
    )
    if offline:
        print("OFFLINE DEMO: saved images only; timestamps are not live.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        recorder.close()


if __name__ == "__main__":
    main()
