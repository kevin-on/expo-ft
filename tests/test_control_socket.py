"""Exercise the standalone client against the training socket without a TTY or robots."""
from pathlib import Path
import socket
import tempfile

import pytest

from expo_ft.env.control_socket import serve_control
from expo_ft.env.training_control import TrainingControl
from scripts.terminal_dashboard import Keys, request, shortcut


def test_attach_during_blocked_reset_and_stop_without_terminal():
    control = TrainingControl([1, 0], 10, "auto", "test")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        path = Path(folder) / "train.sock"
        with serve_control(path, control.command):
            control.ready(1, [{"state": "blocked", "message": "reset failed"}, {"state": "ready"}])
            assert not request(path, "start", 1)["accepted"]
            assert request(path, "manual")["accepted"]
            assert request(path, "reset", 1)["accepted"]
            assert not request(path, "start", 1)["accepted"]
            control.home_checked(0, {"state": "ready"})
            state = request(path, "status")["state"]
            assert [(r["robot_id"], r["status"]) for r in state["robots"]] == [(1, "READY"), (0, "STARTING")]
            assert request(path, "start_all")["accepted"]
            assert request(path, "discard", 0)["accepted"]
            assert not request(path, "undo", 0)["accepted"]
            assert request(path, "stop")["accepted"]
            assert control.stop() == {1}
        assert not path.exists()


def test_partial_or_malformed_client_cannot_block_other_connections_or_take_over_socket():
    control = TrainingControl([0], 10, "manual", "test")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        path = Path(folder) / "train.sock"
        with serve_control(path, control.command), socket.socket(socket.AF_UNIX) as slow:
            slow.connect(str(path))
            slow.sendall(b'{"action":')
            with pytest.raises(OSError), serve_control(path, control.command):
                pytest.fail("Replaced active socket")
            with pytest.raises(RuntimeError, match="robot ID"):
                request(path, "start", False)
            assert request(path, "status")["state"]["mode"] == "manual"
        assert not control.stopped.is_set()


def test_terminal_ignores_escape_sequences_and_bracketed_paste_across_reads():
    keys = Keys()
    assert not list(keys.read(b"\x1b0\x1bf\x1bq"))
    for chunk in (b"\x1b[1~\x1b[1;9D\x1b[", b"1;5A\x1bO", b"1P\x1b[20", b"0~01 m rt q\x1b[201~"):
        assert not list(keys.read(chunk))
    key, = [key for byte in "ㄹ".encode() for key in keys.read(bytes([byte]))]
    robot = {"robot_id": 1, "status": "RUNNING"}
    state = {"kind": "eval", "robots": [robot]}
    assert shortcut(key, state) == ("discard", 1)
    robot["status"] = "DONE"
    assert shortcut(key, state) == ("undo", 1)


def test_start_targets_only_robots_shown_ready():
    control = TrainingControl([1, 0], 10, "manual", "test")
    control.ready(1, [{"state": "ready"}] * 2)
    control.command("reset", 0)
    shown = control.snapshot()
    control.home_checked(1, {"state": "ready"})
    assert shortcut("0", shown) is None
    assert control.command(*shortcut(" ", shown))
    assert [r.status for r in control.robots] == ["STARTING", "READY"]
