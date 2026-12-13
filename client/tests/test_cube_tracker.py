"""Synthetic images / fake producers / loopback sockets only. No device access."""

import copy
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
from droid.camera_utils.wrappers.latest_frame import LatestFrame
from droid.camera_utils.wrappers.multi_camera_wrapper import MultiCameraWrapper
from client.cube_tracker.bridge import SnapshotBridge, request_snapshot
from client.cube_tracker.estimator import cube, estimate, project
from client.cube_tracker.server import Recorder, make_server

ROOT = Path(__file__).resolve().parents[2]


class SnapshotTests(unittest.TestCase):
    def test_snapshot_does_not_start_producer(self):
        read = Mock()
        slot = LatestFrame(read)
        with self.assertRaisesRegex(RuntimeError, "not running"):
            slot.get(start=False)
        read.assert_not_called()
        w = MultiCameraWrapper.__new__(MultiCameraWrapper)
        w._latest = None
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            w.snapshot("s_left", after_ms=0)
        read.assert_not_called()

    def test_priming_and_rollout_share_the_same_producer(self):
        calls = []

        def read():
            calls.append(threading.current_thread().ident)
            return {"image": {}}, {"s_frame_received": time.time_ns() / 1e6}

        slot = LatestFrame(read, fps=1)
        try:
            slot.start()
            producer = slot.thread
            slot.get()
            slot.start()
            slot.get()
            self.assertIs(slot.thread, producer)
            self.assertEqual(calls, [producer.ident])
        finally:
            slot.close()

    def test_request_freshness_is_local_and_copy_is_owned(self):
        slot = LatestFrame(Mock(), timeout=0.1)
        slot.thread = Mock()  # Already running producer; feed synthetic publications.
        now = time.time_ns() / 1e6
        slot.after_ms = now - 100
        image = np.zeros((3, 4, 4), np.uint8)
        slot.value = ({"image": {"s_left": image}}, {"s_frame_received": now - 20})
        with self.assertRaises(TimeoutError):
            slot.get(
                start=False,
                after_ms=now,
                timestamp_key="s_frame_received",
                timeout=0.01,
            )
        self.assertEqual(slot.after_ms, now - 100)
        self.assertIs(slot.get()[0]["image"]["s_left"], image)
        w = MultiCameraWrapper.__new__(MultiCameraWrapper)
        w._latest, w._recording, w._calibrating = slot, False, False
        frame, _ = w.snapshot("s_left", after_ms=now - 50)
        frame[:] = 25
        self.assertTrue((image == 0).all())
        slot.read.assert_not_called()
        slot.stop_event.set()
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            w.snapshot("s_left", after_ms=now - 50)

    def test_waits_for_selected_camera_and_not_a_new_selection_time(self):
        slot = LatestFrame(Mock(), timeout=0.1)
        slot.thread = Mock()
        now = time.time_ns() / 1e6
        slot.value = ({}, {"s_frame_received": now - 20, "w_frame_received": now - 500})
        done = []
        t = threading.Thread(
            target=lambda: done.append(
                slot.get(start=False, after_ms=now, timestamp_key="s_frame_received")
            )
        )
        t.start()
        time.sleep(0.015)
        self.assertEqual(done, [])
        with slot.condition:
            slot.value = (
                {},
                {
                    "s_frame_received": time.time_ns() / 1e6,
                    "w_frame_received": now - 500,
                },
            )
            slot.condition.notify_all()
        t.join(1)
        self.assertEqual(len(done), 1)
        self.assertIsNone(slot.after_ms)
        slot.read.assert_not_called()

    def test_socket_capture_and_disconnect_without_robot_operations(self):
        image = np.full((12, 20, 4), [2, 80, 240, 255], np.uint8)
        reader = Mock()
        reader.snapshot.side_effect = lambda cam, after_ms, timeout: (
            image.copy(),
            {"s_frame_received": after_ms + 1, "buffer_sequence": 4},
        )
        env = SimpleNamespace(
            side_camera_id="s_left",
            camera_reader=reader,
            reset=Mock(),
            get_observation=Mock(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.sock"
            bridge = SnapshotBridge(path).start()
            try:
                with self.assertRaisesRegex(RuntimeError, "Exactly one"):
                    request_snapshot(path)
                bridge.register("env1", env)
                meta, png = request_snapshot(path)
                decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
                np.testing.assert_array_equal(decoded, image[:, :, :3])
                self.assertGreater(meta["frame_timestamp_ms"], meta["requested_ms"])
                self.assertEqual(meta["camera_id"], "s_left")
                self.assertTrue(meta["raw_unmirrored"])
                bridge.clear()
                with self.assertRaisesRegex(RuntimeError, "Exactly one"):
                    request_snapshot(path)
                env.reset.assert_not_called()
                env.get_observation.assert_not_called()
                # Do not remove or replace another client's live endpoint.
                with self.assertRaises(OSError):
                    SnapshotBridge(path).start()
                self.assertTrue(path.exists())
            finally:
                bridge.close()
            self.assertFalse(path.exists())


class EstimatorTests(unittest.TestCase):
    def test_recovers_known_synthetic_cube_pose(self):
        cal = json.loads((ROOT / "configs/cube_tracker/robot-0.json").read_text())
        K = np.array(cal["K"], float)
        rv = np.array([0.8, 0.1, 0.15])
        tv = np.array([0.0, 0.0, 650.0])
        floor = np.array(
            [[-100, -100, 0], [100, -100, 0], [100, 100, 0], [-100, 100, 0]], float
        )
        cal["plate_corners_px"] = project(floor, rv, tv, K).tolist()
        expected = [22.0, -17.0, 0.37]
        uv = project(cube(expected, 30), rv, tv, K)
        image = np.zeros((1080, 1920, 3), np.uint8)
        cv2.fillConvexPoly(
            image,
            cv2.convexHull(uv.astype("float32")).round().astype("int32"),
            (0, 140, 255),
        )
        result = estimate(image, cal)
        self.assertAlmostEqual(result["x_mm"], 22, delta=1.5)
        self.assertAlmostEqual(result["y_mm"], -17, delta=1.5)
        self.assertAlmostEqual(result["angle_deg_mod90"], np.degrees(0.37), delta=4)
        self.assertGreater(result["silhouette_iou"], 0.95)
        with self.assertRaisesRegex(ValueError, "No orange"):
            estimate(np.zeros_like(image), cal)
        with self.assertRaisesRegex(ValueError, "resolution"):
            estimate(image[:720], cal)


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cal = json.loads((ROOT / "configs/cube_tracker/robot-0.json").read_text())
        self.image = np.zeros((1080, 1920, 3), np.uint8)
        self.png = cv2.imencode(".png", self.image)[1].tobytes()
        self.metadata = dict(
            camera_id=self.cal["camera_id"],
            requested_ms=1,
            frame_timestamp_ms=2,
            raw_unmirrored=True,
        )
        self.r = Recorder(
            Path(self.tmp.name) / "records", {"0": self.cal}, {"0": "unused.sock"}
        )
        self.addCleanup(self.r.close)

    def test_records_failures_recaptures_and_restart(self):
        with (
            patch(
                "client.cube_tracker.server.request_snapshot",
                return_value=(self.metadata, self.png),
            ),
            patch(
                "client.cube_tracker.server.estimate",
                side_effect=ValueError("Cube hidden"),
            ),
        ):
            first = self.r.capture("0")
            self.assertIsNone(first["result"])
            self.assertEqual(first["error"], "Cube hidden")
            second = self.r.capture("0", first["capture_id"])
            self.assertEqual(second["supersedes"], first["capture_id"])
            self.assertTrue((self.r.root / first["image_path"]).exists())
            with self.assertRaisesRegex(ValueError, "latest"):
                self.r.capture("0", first["capture_id"])
        self.r.close()
        reopened = Recorder(self.r.root, {"0": self.cal}, {"0": "unused.sock"})
        try:
            self.assertEqual(len(reopened.state()["records"]), 2)
        finally:
            reopened.close()
        changed = copy.deepcopy(self.cal)
        changed["cube_size_mm"] = 31
        with self.assertRaisesRegex(ValueError, "different calibration"):
            Recorder(self.r.root, {"0": changed}, {"0": "unused.sock"})

    def test_camera_mismatch_and_failed_write_leave_no_record(self):
        mismatch = dict(self.metadata, camera_id="other_right")
        with patch(
            "client.cube_tracker.server.request_snapshot",
            return_value=(mismatch, self.png),
        ):
            with self.assertRaisesRegex(ValueError, "camera/eye"):
                self.r.capture("0")
        self.assertEqual(self.r.records, [])
        with (
            patch(
                "client.cube_tracker.server.request_snapshot",
                return_value=(self.metadata, self.png),
            ),
            patch(
                "client.cube_tracker.server.estimate", return_value={"status": "fit"}
            ),
            patch(
                "client.cube_tracker.server.atomic_write",
                side_effect=OSError("Disk full"),
            ),
        ):
            with self.assertRaises(OSError):
                self.r.capture("0")
        self.assertEqual(self.r.records, [])
        self.assertFalse(self.r.capture_lock.locked())

    def test_outcome_deletion_settings_and_restart(self):
        with (
            patch(
                "client.cube_tracker.server.request_snapshot",
                return_value=(self.metadata, self.png),
            ),
            patch(
                "client.cube_tracker.server.estimate", return_value={"status": "fit"}
            ),
        ):
            record = self.r.capture("0")
            ident = record["capture_id"]
            self.r.edit(ident, outcome="success")
            self.assertTrue(self.r.active_records()[0]["success"])
            with self.assertRaisesRegex(ValueError, "new position"):
                self.r.capture("0", ident)
            # A failed disk write must not mutate the previously saved result.
            with patch(
                "client.cube_tracker.server.atomic_write",
                side_effect=OSError("Disk full"),
            ):
                with self.assertRaises(OSError):
                    self.r.edit(ident, outcome="failure")
            self.assertTrue(self.r.active_records()[0]["success"])
            self.r.edit(ident, outcome="failure")
            self.r.edit(ident, deleted=True)
            self.assertEqual(self.r.active_records(), [])
            self.r.edit(ident, deleted=False)
            self.r.settings_update("test-run/checkpoints/4999")
        self.r.close()
        reopened = Recorder(self.r.root, {"0": self.cal}, {"0": "unused.sock"})
        try:
            self.assertEqual(
                reopened.state()["experiment_name"], "test-run/checkpoints/4999"
            )
            self.assertEqual(len(reopened.active_records()), 1)
            self.assertFalse(reopened.active_records()[0]["success"])
            reopened.clear()
            self.assertEqual(reopened.active_records(), [])
        finally:
            reopened.close()

    def test_four_corners_apply_without_rewriting_records_and_survive_restart(self):
        revised = dict(self.cal, calibration_id="four-corners-new", plate_size_mm=185.12892,
                       plate_dimensions_mm=[185.12892, 185.12892])
        with (patch("client.cube_tracker.server.request_snapshot", return_value=(self.metadata, self.png)),
              patch("client.cube_tracker.server.estimate", return_value={"status": "fit"}),
              patch("client.cube_tracker.server.calibrate", return_value=revised) as fit):
            old = self.r.capture("0")
            self.r.calibration("0", "start")
            for _ in range(2):
                self.r.calibration("0", "capture")
            fit.assert_not_called()
            self.assertEqual(self.r.calibrations["0"], self.cal)
            self.r.close()
            self.r = Recorder(self.r.root, {"0": self.cal}, {"0": "unused.sock"})
            self.addCleanup(self.r.close)
            self.assertEqual(self.r.state()["calibration_progress"]["0"]["count"], 2)
            with self.assertRaisesRegex(ValueError, "Finish or cancel"):
                self.r.capture("0")
            self.r.calibration("0", "capture")
            result = self.r.calibration("0", "capture")
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(fit.call_args.args[0]), 4)
            self.assertEqual(fit.call_args.args[1]["cube_size_mm"], 30)
            self.assertEqual(fit.call_args.args[1]["calibration_plate_dimensions_mm"], [185.12892] * 2)
            self.assertEqual(self.r.records, [old])
            fresh = self.r.capture("0")
            self.assertEqual(fresh["calibration_id"], "four-corners-new")
            self.assertEqual(old["calibration_id"], self.cal["calibration_id"])
            self.r.close()
            self.r = Recorder(self.r.root, {"0": self.cal}, {"0": "unused.sock"})
            self.addCleanup(self.r.close)
            self.assertEqual(self.r.calibrations["0"]["calibration_id"], "four-corners-new")
            self.assertEqual(self.r.calibration_history[old["calibration_id"]], self.cal)
            self.assertEqual(len(self.r.records), 2)
            self.assertEqual(len(self.r.calibrations["0"]["corner_samples"]), 4)

    def test_shared_calibration_reused_by_new_and_resumed_runs(self):
        shared = Path(self.tmp.name) / "shared"
        shared.mkdir()
        self.r.calibration_dir = shared
        revised = dict(self.cal, calibration_id="shared-fit")
        with (patch("client.cube_tracker.server.request_snapshot", return_value=(self.metadata, self.png)),
              patch("client.cube_tracker.server.estimate", return_value={"status": "fit"}),
              patch("client.cube_tracker.server.calibrate", return_value=revised)):
            old = self.r.capture("0")
            self.r.calibration("0", "start")
            for _ in range(4):
                self.r.calibration("0", "capture")
        current = json.loads((shared / "robot-0.json").read_text())
        self.assertEqual(current["calibration_id"], "shared-fit")
        self.assertNotIn("corner_samples", current)
        self.r.close()
        for root in (self.r.root, Path(self.tmp.name) / "new-run"):
            recorder = Recorder(root, {"0": current}, {"0": "unused.sock"}, calibration_dir=shared)
            try:
                self.assertEqual(recorder.calibrations["0"], current)
                if root == self.r.root:
                    self.assertEqual(recorder.records, [old])
                    self.assertEqual(recorder.calibration_history[old["calibration_id"]], self.cal)
            finally:
                recorder.close()

    def test_rejected_calibration_keeps_previous_active_and_cancel_unblocks_capture(self):
        with (patch("client.cube_tracker.server.request_snapshot", return_value=(self.metadata, self.png)),
              patch("client.cube_tracker.server.calibrate", side_effect=ValueError("Wrong corner order"))):
            self.r.calibration("0", "start")
            for _ in range(4):
                result = self.r.calibration("0", "capture")
            self.assertEqual(result["status"], "error")
            self.assertEqual(self.r.calibrations["0"], self.cal)
            self.assertEqual(self.r.records, [])
            self.r.calibration("0", "cancel")
            self.assertNotIn("0", self.r.state()["calibration_progress"])
            self.assertEqual(self.r.capture("0")["error"], "No orange candidate")

    def test_calibration_persistence_failure_does_not_install_fit(self):
        with patch("client.cube_tracker.server.request_snapshot", return_value=(self.metadata, self.png)):
            self.r.calibration("0", "start")
            for _ in range(3):
                self.r.calibration("0", "capture")
            from client.cube_tracker.server import atomic_write
            def fail_state(path, data):
                if path.name == "calibration_state.json":
                    raise OSError("Disk full")
                atomic_write(path, data)
            with (patch("client.cube_tracker.server.calibrate", return_value=dict(self.cal, calibration_id="new")),
                  patch("client.cube_tracker.server.atomic_write", side_effect=fail_state)):
                with self.assertRaisesRegex(OSError, "Disk full"):
                    self.r.calibration("0", "capture")
            self.assertEqual(self.r.calibrations["0"], self.cal)
            self.assertEqual(self.r.calibration_progress["0"]["count"], 3)
            self.assertEqual(len(list((self.r.root / "calibration-images").glob("*.png"))), 3)
            self.assertFalse(self.r.capture_lock.locked())

    def test_http_capture_state_and_path_restrictions(self):
        server = make_server(self.r, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url) as f:
                self.assertIn(b"Cube capture", f.read())
            request = Request(
                url + "/api/capture",
                data=b'{"robot":"0"}',
                headers={"Content-Type": "application/json", "X-Cube-Tracker": "1"},
            )
            with (
                patch(
                    "client.cube_tracker.server.request_snapshot",
                    return_value=(self.metadata, self.png),
                ),
                patch(
                    "client.cube_tracker.server.estimate",
                    return_value={"status": "review"},
                ),
            ):
                with urlopen(request) as f:
                    record = json.load(f)
            with urlopen(
                Request(
                    url + "/api/record",
                    data=json.dumps(
                        {"capture_id": record["capture_id"], "outcome": "failure"}
                    ).encode(),
                    headers={"Content-Type": "application/json", "X-Cube-Tracker": "1"},
                )
            ) as f:
                self.assertIs(json.load(f)["success"], False)
            with urlopen(url + "/api/state") as f:
                self.assertEqual(len(json.load(f)["records"]), 1)
            with urlopen(Request(url + "/api/calibration", data=b'{"robot":"0","action":"start"}',
                                 headers={"X-Cube-Tracker": "1"})) as f:
                self.assertEqual(json.load(f)["count"], 0)
            with urlopen(Request(url + "/api/calibration", data=b'{"robot":"0","action":"cancel"}',
                                 headers={"X-Cube-Tracker": "1"})) as f:
                self.assertEqual(json.load(f)["status"], "cancelled")
            with urlopen(url + "/" + record["image_path"]) as f:
                self.assertEqual(f.read(), self.png)
            for path in ["/images/../../calibration.json", "/records.jsonl"]:
                with self.assertRaises(HTTPError):
                    urlopen(url + path)
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(url + "/api/capture", data=b"{}"))
            self.assertEqual(error.exception.code, 403)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
