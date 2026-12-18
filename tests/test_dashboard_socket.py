"""Real local dashboard connections with in-memory control state."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import socket
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from expo_ft.dashboard import control_request, serve


def request(path, action, **kwargs):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(2)
        client.connect(str(path))
        client.sendall(json.dumps(dict(action=action, **kwargs)).encode() + b"\n")
        with client.makefile("rb") as stream:
            return json.loads(stream.readline())


class SocketTests(unittest.TestCase):
    def setUp(self):
        from expo_ft.eval.server import EvalControls, Session
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "eval.sock"
        self.controls = EvalControls(Session(None, folder.name), dict(robots=[0, 1], episodes=30))
        self.addCleanup(self.controls.close)

    def server(self):
        return serve(self.path, partial(control_request, self.controls), lock=self.controls.session.lock)

    def test_eval_commands_and_status(self):
        c = self.controls
        with self.server():
            self.assertTrue(request(self.path, "arm")["accepted"])
            self.assertTrue(request(self.path, "status")["state"]["receive_armed"])
            c.handle_key(b"r")
            self.assertFalse(request(self.path, "status")["state"]["receive_armed"])
            self.assertFalse(request(self.path, "begin", episodes=10)["accepted"])
            c.worker = Mock(status={"robots": {1: {"status": "ready"}}})
            c.worker.command.return_value = True
            for action, kwargs in [("invalid", {}), ("start", {"robot": True}),
                                   ("stop", {"robot": 0}), ("status", {"episodes": 1})]:
                self.assertFalse(request(self.path, action, **kwargs)["ok"])
            self.assertFalse(request(self.path, "quit")["accepted"])
            c.worker.command.assert_not_called()
            self.assertTrue(request(self.path, "start", robot=1)["accepted"])
            c.worker.command.assert_called_once_with("start", robots=[1])
            c.worker.command.return_value = False
            self.assertFalse(request(self.path, "stop")["accepted"])
            self.assertEqual(request(self.path, "status")["state"]["worker"]["robots"]["1"]["status"], "ready")
        self.assertFalse(self.path.exists())

    def test_socket_is_private_and_never_replaces_another_server(self):
        self.path.parent.chmod(0o755)
        with self.assertRaises(ValueError), self.server():
            pass
        self.path.parent.chmod(0o700)
        with self.server():
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(OSError), self.server():
                pass
            self.assertTrue(request(self.path, "status")["ok"])

    def test_slow_and_disconnected_viewers_do_not_hold_controls(self):
        with self.server(), socket.socket(socket.AF_UNIX) as viewer:
            viewer.connect(str(self.path))
            viewer.sendall(b'{"action":"st')
            self.assertTrue(request(self.path, "arm")["accepted"])
            viewer.close()
            self.assertTrue(request(self.path, "status")["state"]["receive_armed"])

    def test_partial_request_does_not_delay_shutdown(self):
        with socket.socket(socket.AF_UNIX) as viewer:
            with self.server():
                viewer.connect(str(self.path))
                viewer.sendall(b'{"action":"st')
                self.assertTrue(request(self.path, "status")["ok"])
                before = time.monotonic()
            self.assertLess(time.monotonic() - before, 1)

    @patch("expo_ft.eval.server.sys.stdin.isatty", return_value=False)
    def test_headless_receiver_polls_and_handles_commands(self, _):
        from expo_ft.eval.server import run_controls
        c = self.controls
        c.worker = Mock(status={"phase": "Eval"})
        c.worker.command.return_value = True
        worker = c.worker
        worker.poll.side_effect = lambda: bool(worker.command.call_count)
        with self.server(), ThreadPoolExecutor(1) as pool:
            future = pool.submit(run_controls, c)
            try:
                self.assertTrue(request(self.path, "stop")["accepted"])
                deadline = time.monotonic() + 2
                while request(self.path, "status")["state"]["worker"] is not None:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
                self.assertTrue(request(self.path, "quit")["accepted"])
                future.result(timeout=2)
            finally:
                c.quit_requested = True
        self.assertFalse(self.path.exists())
