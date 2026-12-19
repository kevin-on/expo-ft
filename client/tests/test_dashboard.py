"""Dashboard reads use existing observations and the configured camera buffer."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import socket
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from client import run_client
from client.dashboard import Dashboard


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.reader = Mock(spec=["start_background_reading", "snapshot"])
        self.env = SimpleNamespace(camera_reader=self.reader, prev_obs=None,
                                   side_camera_id="s_left", wrist_camera_id="w_right")
        self.dashboard = Dashboard()
        self.dashboard.register("r1", self.env)

    def test_physical_observation_keeps_its_original_timestamp(self):
        self.assertEqual(self.dashboard.request("status"), ({"state": None}, b""))
        pose = [0.4, 0.2, 0.3, 1, 2, 3]
        self.env.prev_obs = dict(
            robot_state=dict(cartesian_position=pose, gripper_position=0.5,
                             joint_positions=list(range(7))),
            timestamp={"robot_state": {"read_end": 1234}},
        )
        state = self.dashboard.robot_state()
        self.assertEqual(self.dashboard.request("status"), ({"state": state}, b""))
        self.assertEqual(state, dict(environment_id="r1", observed_ms=1234,
                                     cartesian_position=pose, gripper_position=0.5,
                                     joint_positions=list(range(7))))
        state["cartesian_position"][1] = -0.2
        self.assertEqual(self.dashboard.robot_state()["cartesian_position"][1], 0.2)

    def test_ready_frames_use_native_selected_eyes_before_any_observation(self):
        side = np.arange(80, dtype=np.uint8).reshape(4, 5, 4)
        wrist = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        stamps = dict(s_frame_received=20, w_frame_received=21, buffer_sequence=5)
        self.reader.snapshot.side_effect = [(side, stamps), (wrist, stamps)]
        for view, eye, expected, stamp, pixel_format in (
            ("side", "s_left", side, 20, "BGRA"), ("wrist", "w_right", wrist, 21, "BGR")
        ):
            header, image = self.dashboard.request("frame", view)
            self.assertEqual(image, expected.tobytes())
            self.assertEqual(header["frame"], dict(
                environment_id="r1", camera_id=eye, frame_timestamp_ms=stamp, buffer_sequence=5,
                shape=list(expected.shape), dtype="uint8", pixel_format=pixel_format,
            ))
        with self.assertRaises(ValueError):
            self.dashboard.request("frame", "unknown")
        self.assertEqual(self.reader.method_calls, [
            call.start_background_reading(),
            call.snapshot("s_left", after_ms=None),
            call.snapshot("w_right", after_ms=None),
        ])

    def test_initial_side_image_is_keyed_by_attempt(self):
        ids = []
        for i in range(5):
            frame = np.full((3, 4, 4), i, np.uint8)
            self.env.prev_obs = {"image": {"s_left": frame}}
            ids.append(self.dashboard.remember_start("r1", self.env))
        self.dashboard.clear()
        with self.assertRaises(KeyError):
            self.dashboard.request("frame", "side", ids[0])
        for i in range(1, 5):
            header, image = self.dashboard.request("frame", "side", ids[i])
            self.assertEqual(image, bytes([i]) * 48)
            self.assertEqual(header["frame"]["initial_id"], ids[i])
        self.reader.snapshot.assert_not_called()

    def test_disconnect_during_capture_drops_the_old_frame(self):
        def reconnect(*args, **kwargs):
            self.dashboard.clear()
            self.dashboard.register("r2", SimpleNamespace(camera_reader=self.reader))
            return None, {}

        self.reader.snapshot.side_effect = reconnect
        with self.assertRaisesRegex(RuntimeError, "changed"):
            self.dashboard.camera_frame("side")
        self.dashboard.register("r1", self.env)
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            self.dashboard.robot_state()
        self.dashboard.clear()
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            self.dashboard.camera_frame("side")


@patch.dict(os.environ, EXPO_CUBE_SNAPSHOT_SOCKET="")
class ClientSocketTests(unittest.TestCase):
    def test_disabled_by_default(self):
        with patch.object(run_client, "_run_client") as run:
            asyncio.run(run_client.main_async(run_client.Args()))
        self.assertIsNone(run.await_args.kwargs["dashboard"])

    def test_socket_exposes_the_active_client_and_rejects_robot_commands(self):
        frame = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        reader = Mock()
        reader.snapshot.return_value = frame, dict(s_frame_received=20, buffer_sequence=5)

        def request(**data):
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(2)
                sock.connect(path)
                sock.sendall(json.dumps(data).encode() + b"\n")
                with sock.makefile("rb") as stream:
                    return json.loads(stream.readline()), stream.read()

        async def run(*args, dashboard, intervention):
            self.assertIsNone(intervention)
            dashboard.register("r1", SimpleNamespace(camera_reader=reader, side_camera_id="s_left", wrist_camera_id="w_right", prev_obs=None))
            self.assertEqual(request(action="status"), (dict(ok=True, image_bytes=0, state=None), b""))
            header, image = request(action="frame", view="side")
            self.assertTrue(header["ok"])
            self.assertEqual(header["image_bytes"], frame.nbytes)
            self.assertEqual(header["frame"]["camera_id"], "s_left")
            self.assertEqual(image, frame.tobytes())
            self.assertFalse(request(action="reset")[0]["ok"])
            waiting, resume = threading.Event(), threading.Event()

            def snapshot(camera_id, after_ms):
                if camera_id == "s_left":
                    waiting.set()
                    resume.wait(3)
                return frame, dict(s_frame_received=20, w_frame_received=21, buffer_sequence=5)

            reader.snapshot.side_effect = snapshot
            with ThreadPoolExecutor(1) as pool:
                side = pool.submit(request, action="frame", view="side")
                try:
                    self.assertTrue(waiting.wait(1))
                    self.assertTrue(request(action="status")[0]["ok"])
                    self.assertTrue(request(action="frame", view="wrist")[0]["ok"])
                    self.assertFalse(side.done())
                finally:
                    resume.set()
                self.assertTrue(side.result()[0]["ok"])
            dashboard.clear()
            self.assertFalse(request(action="frame", view="side")[0]["ok"])

        with tempfile.TemporaryDirectory() as directory, patch.object(run_client, "_run_client", run):
            path = os.path.join(directory, "ws.sock")
            asyncio.run(run_client.main_async(run_client.Args(dashboard_socket=path)))
            self.assertFalse(os.path.exists(path))
        self.assertEqual(reader.snapshot.call_args_list, [
            call("s_left", after_ms=None), call("s_left", after_ms=None), call("w_right", after_ms=None),
        ])
