"""Capture from the collector's existing reads; never opens or reads a device."""

import threading
import time
import uuid

from .bridge import SnapshotBridge, encode_snapshot


class CollectionSnapshotBridge(SnapshotBridge):
    def __init__(self, path, camera_id):
        super().__init__(path)
        self.camera_id = camera_id
        self.condition = threading.Condition()
        self.attempt = None
        self.pending = None
        self.frame = None

    def begin(self):
        with self.condition:
            self.attempt = uuid.uuid4().hex
            self.pending = self.frame = None
            self.condition.notify_all()
            return self.attempt

    def clear(self):
        with self.condition:
            self.attempt = self.pending = self.frame = None
            self.condition.notify_all()

    def publish(self, observation, read_started_ms):
        with self.condition:
            # Do no frame copying unless a Capture is waiting. Require a read
            # started after the request, rather than relabeling an old image.
            if self.pending is None or read_started_ms <= self.pending:
                return
            image = observation['image'][self.camera_id].copy()
            self.frame = (image, time.time_ns() / 1e6)
            self.pending = None
            self.condition.notify_all()

    def capture(self):
        requested_ms = time.time_ns() / 1e6
        with self.condition:
            attempt = self.attempt
            if attempt is None:
                raise RuntimeError('Capture after reset and before moving the SpaceMouse')
            self.frame = None
            self.pending = requested_ms
            try:
                if not self.condition.wait_for(
                    lambda: self.frame is not None or self.attempt != attempt, timeout=3
                ):
                    raise TimeoutError('No fresh collection frame; retry after reset')
                if self.attempt != attempt:
                    raise RuntimeError('Collection started or reset during capture; retry before movement')
                frame, received_ms = self.frame
            finally:
                self.pending = self.frame = None
        return encode_snapshot(frame, dict(
            camera_id=self.camera_id,
            requested_ms=requested_ms,
            frame_timestamp_ms=received_ms,
            timestamp_basis='WS collection read completed',
            collection_attempt_id=attempt,
        ))
