"""WS-only cube recorder. Start with python -m client.cube_tracker.server --help."""

import os

# This is a separate process, not the robot client: bound numeric worker pools.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import copy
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
from .estimator import calibrate, estimate, validate_calibration

GEOMETRY_PATH = Path(__file__).resolve().parents[2] / "configs/cube_tracker/geometry.json"


def shared_calibration(cal, source_root):
    """Keep capture images in their run; shared config contains the reusable fit."""
    result = copy.deepcopy(cal)
    result.pop("corner_samples", None)
    result["calibration_source_root"] = str(source_root)
    return result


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
    def __init__(self, root, calibrations, sockets, offline_frames=None, geometry=None,
                 calibration_dir=None):
        self.root = Path(root).expanduser().absolute()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lockfile = (self.root / ".recorder.lock").open("a")
        try:
            fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.calibrations, self.sockets = copy.deepcopy(calibrations), sockets
            self.geometry = copy.deepcopy(geometry) if geometry is not None else json.loads(GEOMETRY_PATH.read_text())
            self.offline_frames = offline_frames or {}
            self.calibration_dir = Path(calibration_dir).resolve() if calibration_dir is not None else None
            if self.offline_frames:
                self.calibration_dir = None  # Offline demos never replace live calibration.
            self.capture_lock = threading.Lock()
            self.records_lock = threading.Lock()
            for cal in calibrations.values():
                validate_calibration(cal)
            config_path = self.root / "calibration.json"
            original = calibrations
            if config_path.exists():
                original = json.loads(config_path.read_text())
                if set(original) != set(calibrations) or any(
                    original[r][k] != calibrations[r][k]
                    for r in calibrations
                    for k in ("camera_id", "image_size", "robot_edge", "K", "cube_size_mm")
                ):
                    raise ValueError(
                        "Save root has different calibration; use a new save root"
                    )
            else:
                atomic_write(config_path, json.dumps(calibrations, indent=2).encode())
            # Keep calibration.json as the original session calibration. A single
            # atomic state file commits the new active calibration, its history
            # and corner captures together; old trajectory coordinates never change.
            self.calibration_history = {c["calibration_id"]: c for c in original.values()}
            self.calibration_progress = {}
            state_path = self.root / "calibration_state.json"
            if state_path.exists():
                saved = json.loads(state_path.read_text())
                for robot, cal in saved["active"].items():
                    validate_calibration(cal)
                    if robot not in calibrations or any(
                        cal[k] != calibrations[robot][k] for k in ("camera_id", "image_size", "robot_edge", "K")
                    ):
                        raise ValueError("Saved calibration camera differs from this session")
                if set(saved["active"]) != set(calibrations):
                    raise ValueError("Saved calibration robot selection differs from this session")
                self.calibrations = saved["active"]
                self.calibration_history = saved["history"]
                self.calibration_progress = saved["progress"]
            if self.calibration_dir is not None:
                # Common config owns future captures, including resumed runs.
                # Keep old fits by ID for already recorded positions.
                for robot, cal in calibrations.items():
                    if self.calibrations[robot]["calibration_id"] != cal["calibration_id"]:
                        self.calibration_progress.pop(robot, None)
                    self.calibration_history.setdefault(cal["calibration_id"], copy.deepcopy(cal))
                self.save_calibration_state(copy.deepcopy(calibrations), self.calibration_history,
                                            self.calibration_progress)
            settings_path = self.root / "session.json"
            self.settings = (
                json.loads(settings_path.read_text())
                if settings_path.exists()
                else {"experiment_name": ""}
            )
            (self.root / "images").mkdir(exist_ok=True)
            (self.root / "calibration-images").mkdir(exist_ok=True)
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
            calibrations = copy.deepcopy(self.calibrations)
            history = copy.deepcopy(self.calibration_history)
            progress = copy.deepcopy(self.calibration_progress)
        return dict(
            robots=list(calibrations),
            calibrations=calibrations,
            calibration_history=history,
            calibration_progress=progress,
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

    def snapshot(self, robot):
        """Read the existing client's fresh raw frame; never open a camera here."""
        cal = self.calibrations[robot]
        requested = time.time_ns() / 1e6
        if robot in self.offline_frames:
            png = Path(self.offline_frames[robot]).read_bytes()
            meta = dict(camera_id=cal["camera_id"], offline=True,
                        frame_timestamp_ms=None, requested_ms=requested, raw_unmirrored=True)
        else:
            meta, png = request_snapshot(self.sockets[robot])
            if meta["frame_timestamp_ms"] <= meta["requested_ms"]:
                raise ValueError("Snapshot predates capture request")
        if meta["camera_id"] != cal["camera_id"] or meta.get("raw_unmirrored") is not True:
            raise ValueError("Snapshot camera/eye or coordinate convention differs from calibration")
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        if image is None or list(image.shape[:2][::-1]) != cal["image_size"]:
            raise ValueError("Snapshot resolution differs from calibration; recalibrate")
        return meta, png, image

    def save_calibration_state(self, active, history, progress):
        with self.records_lock:
            atomic_write(self.root / "calibration_state.json", json.dumps(
                dict(active=active, history=history, progress=progress),
                indent=2, allow_nan=False,
            ).encode())
            self.calibrations, self.calibration_history, self.calibration_progress = active, history, progress

    def calibration(self, robot, action):
        if robot not in self.calibrations:
            raise ValueError("Unknown robot")
        if action not in ("start", "capture", "cancel"):
            raise ValueError("Unknown calibration action")
        if not self.capture_lock.acquire(blocking=False):
            raise RuntimeError("A capture is already in progress")
        try:
            progress = copy.deepcopy(self.calibration_progress)
            active = copy.deepcopy(self.calibrations)
            history = copy.deepcopy(self.calibration_history)
            if action == "cancel":
                progress.pop(robot, None)
            elif action == "start":
                progress[robot] = dict(status="capturing", count=0, samples=[],
                                       started_at=datetime.now(timezone.utc).isoformat())
            else:
                draft = progress.get(robot)
                if not draft or draft["status"] != "capturing" or draft["count"] >= 4:
                    raise ValueError("Start calibration before capturing corners")
                meta, png, image = self.snapshot(robot)
                image_path = "calibration-images/" + uuid.uuid4().hex + ".png"
                atomic_write(self.root / image_path, png)
                draft["samples"].append(dict(corner=draft["count"], image_path=image_path, source=meta))
                draft["count"] += 1
                try:
                    if draft["count"] == 4:
                        images = [cv2.imread(str(self.root / s["image_path"])) for s in draft["samples"][:-1]] + [image]
                        if any(im is None for im in images):
                            raise ValueError("A saved corner image is missing; restart calibration")
                        try:
                            new_cal = calibrate(images, dict(active[robot], **self.geometry))
                            new_cal["geometry_source"] = self.geometry["geometry_source"]
                            validate_calibration(new_cal)
                        except ValueError as exc:
                            # Failed fits retain the old active calibration and all
                            # four source frames. A restart begins a separate draft.
                            draft.update(status="error", error=str(exc))
                        else:
                            new_cal["corner_samples"] = copy.deepcopy(draft["samples"])
                            active[robot] = new_cal
                            history[new_cal["calibration_id"]] = new_cal
                            draft.update(status="complete", calibration_id=new_cal["calibration_id"],
                                         quality=new_cal.get("calibration_quality"),
                                         completed_at=datetime.now(timezone.utc).isoformat())
                    self.save_calibration_state(active, history, progress)
                except Exception:
                    (self.root / image_path).unlink(missing_ok=True)
                    raise
                if draft["status"] == "complete" and self.calibration_dir is not None:
                    # Run history/photos are already durable. Keep them even if
                    # writing shared config fails, and surface the failure.
                    atomic_write(self.calibration_dir / f"robot-{robot}.json", json.dumps(
                        shared_calibration(active[robot], self.root), indent=2, allow_nan=False,
                    ).encode() + b"\n")
                return progress[robot]
            self.save_calibration_state(active, history, progress)
            return progress.get(robot, {"status": "cancelled"})
        finally:
            self.capture_lock.release()

    def capture(self, robot, replace_id=None):
        if robot not in self.calibrations:
            raise ValueError("Unknown robot")
        if not self.capture_lock.acquire(blocking=False):
            raise RuntimeError("A capture is already in progress")
        try:
            if self.calibration_progress.get(robot, {}).get("status") in ("capturing", "error"):
                raise ValueError("Finish or cancel calibration before capturing a trajectory")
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
            meta, png, image = self.snapshot(robot)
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
            elif re.fullmatch(r"/(?:images|calibration-images)/[a-f0-9]{32}\.png", path):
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
                "/api/calibration",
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
                elif self.path == "/api/calibration":
                    result = recorder.calibration(str(data["robot"]), data["action"])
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
        "--calibration-dir", type=Path, default=GEOMETRY_PATH.parent,
        help="Shared per-robot calibration configs; successful calibration updates these files",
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
    recorder = Recorder(args.save_root, calibrations, sockets, offline,
                        calibration_dir=args.calibration_dir)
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
