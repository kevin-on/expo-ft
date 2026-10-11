"""Collection capture using synthetic frames only; no cameras or robot RPCs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from client import collect_data as collect
from client.cube_tracker.bridge import request_snapshot
from client.cube_tracker.collection import CollectionSnapshotBridge


class CollectionCubeTests(unittest.TestCase):
    def test_fresh_owned_raw_frame_and_attempt_identity_over_socket(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = CollectionSnapshotBridge(Path(tmp) / 'r.sock', 'side_right').start()
            try:
                with self.assertRaisesRegex(RuntimeError, 'after reset'):
                    request_snapshot(bridge.path)
                attempt = bridge.begin()
                raw = np.full((5, 8, 4), [10, 90, 200, 255], np.uint8)
                obs = {'image': {'side_right': raw}}
                # No pending request => no retained/copied image.
                bridge.publish(obs, time.time_ns() / 1e6)
                self.assertIsNone(bridge.frame)
                with ThreadPoolExecutor(1) as worker:
                    future = worker.submit(request_snapshot, bridge.path)
                    deadline = time.monotonic() + 2
                    while bridge.pending is None and time.monotonic() < deadline:
                        time.sleep(.001)
                    self.assertIsNotNone(bridge.pending)
                    bridge.publish(obs, bridge.pending - 1)
                    self.assertFalse(future.done())
                    bridge.publish(obs, time.time_ns() / 1e6)
                    raw[:] = 0
                    meta, png = future.result(timeout=2)
                image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
                self.assertTrue(np.all(image == [10, 90, 200]))
                self.assertEqual(meta['collection_attempt_id'], attempt)
                self.assertEqual(meta['camera_id'], 'side_right')
                self.assertTrue(meta['raw_unmirrored'])
                self.assertGreater(meta['frame_timestamp_ms'], meta['requested_ms'])
                bridge.clear()
                with self.assertRaisesRegex(RuntimeError, 'after reset'):
                    request_snapshot(bridge.path)
                self.assertNotEqual(bridge.begin(), attempt)
            finally:
                bridge.close()
            self.assertFalse(bridge.path.exists())

    def test_reset_cancels_request_instead_of_using_next_attempt(self):
        bridge = CollectionSnapshotBridge('/unused', 's_left')
        bridge.begin()
        with ThreadPoolExecutor(1) as worker:
            future = worker.submit(bridge.capture)
            deadline = time.monotonic() + 2
            while bridge.pending is None and time.monotonic() < deadline:
                time.sleep(.001)
            self.assertIsNotNone(bridge.pending)
            bridge.clear()
            bridge.begin()
            with self.assertRaisesRegex(RuntimeError, 'during capture'):
                future.result(timeout=2)

    def test_collector_stops_capture_on_movement_and_saves_matching_id(self):
        env, controller, recorder = Mock(), Mock(), Mock()
        env.control_hz = 1000
        env.get_raw_observation.side_effect = lambda: {'timestamp': {}, 'image': {}}
        env.get_info_for_step.side_effect = [(False, False, 0, 1), (False, False, 0, 1), (True, True, 1, 0)]
        env.step.return_value = {}
        controller.get_info.side_effect = [{'movement_enabled': False}, {'movement_enabled': True}, {'movement_enabled': False}]
        controller.forward.return_value = (np.zeros(7), {})
        bridge = CollectionSnapshotBridge('/unused', 'side_right')
        states = []
        env.step.side_effect = lambda action: states.append(bridge.attempt) or {}
        flags = SimpleNamespace(save_right_images=True, video_save_width=8,
                                video_save_height=5, video_encoder_threads=1)
        with patch.object(collect, 'FLAGS', flags), \
             patch.object(collect, 'CollectionRecorder', return_value=recorder), \
             redirect_stdout(io.StringIO()):
            result = collect.collect_trajectory(env, controller, 'unused.hdf5',
                                               'unused', cube_capture=bridge)
        self.assertTrue(result['success'])
        self.assertIsNotNone(states[0])
        self.assertIsNone(states[1])
        self.assertIsNone(bridge.attempt)
        metadata = recorder.close.call_args.args[0]
        self.assertEqual(metadata['cube_collection_attempt_id'], states[0])
        self.assertEqual(metadata['recorded_steps'], 1)


if __name__ == '__main__':
    unittest.main()
