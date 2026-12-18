"""Dashboard reads use existing observations and the configured camera buffer."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

import numpy as np

from client.dashboard import Dashboard


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.reader = Mock(spec=["start_background_reading", "snapshot"])
        self.env = SimpleNamespace(camera_reader=self.reader, prev_obs=None,
                                   side_camera_id="s_left", wrist_camera_id="w_right")
        self.dashboard = Dashboard()
        self.dashboard.register("r1", self.env)

    def test_physical_observation_keeps_its_original_timestamp(self):
        self.assertIsNone(self.dashboard.robot_state())
        pose = [0.4, 0.2, 0.3, 1, 2, 3]
        self.env.prev_obs = dict(
            robot_state=dict(cartesian_position=pose, gripper_position=0.5,
                             joint_positions=list(range(7))),
            timestamp={"robot_state": {"read_end": 1234}},
        )
        state = self.dashboard.robot_state()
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
        for view, eye, expected, stamp in (
            ("side", "s_left", side, 20), ("wrist", "w_right", wrist, 21)
        ):
            frame, meta = self.dashboard.camera_frame(view)
            np.testing.assert_array_equal(frame, expected)
            self.assertEqual(meta, dict(environment_id="r1", camera_id=eye,
                                        frame_timestamp_ms=stamp, buffer_sequence=5))
        with self.assertRaises(ValueError):
            self.dashboard.camera_frame("unknown")
        self.assertEqual(self.reader.method_calls, [
            call.start_background_reading(),
            call.snapshot("s_left", after_ms=None),
            call.snapshot("w_right", after_ms=None),
        ])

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
