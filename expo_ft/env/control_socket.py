"""One JSON request and reply per local rollout control connection."""
from concurrent.futures import Future
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socketserver
import threading


@contextmanager
def serve_control(path, dispatch):
    """Dispatch immediately (training) or await the eval loop's reply outside the lock."""
    path = Path(path).expanduser().absolute()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    closing = False
    lock = threading.Lock()

    class Handler(socketserver.StreamRequestHandler):
        timeout = 3

        def handle(self):
            try:
                line = self.rfile.readline(4097)
                if len(line) > 4096 or not line.endswith(b"\n"):
                    raise ValueError("Expected one JSON line up to 4096 bytes")
                request = json.loads(line)
                if not isinstance(request, dict) or set(request) - {"action", "robot"}:
                    raise ValueError("Expected action and optional robot")
                action, robot = request.get("action"), request.get("robot")
                if not isinstance(action, str) or (robot is not None and type(robot) is not int):
                    raise ValueError("Expected a string action and integer robot ID")
                if (action in ("start", "reset", "discard", "undo")) != (robot is not None):
                    raise ValueError("Only start, reset, discard and undo require a robot ID")
                with lock:
                    if closing:
                        return
                    reply = dispatch(action, robot)
                if isinstance(reply, Future):
                    reply = reply.result()
                key = "state" if action == "status" else "accepted"
                message = json.dumps({"ok": True, key: reply}, allow_nan=False)
            except (ValueError, RuntimeError) as exc:
                message = json.dumps({"ok": False, "error": str(exc)})
            except OSError:
                return
            try:
                self.wfile.write(message.encode() + b"\n")
            except OSError:
                pass  # A client may detach without stopping the experiment.

    # Never unlink a path that another process already owns.
    with socketserver.ThreadingUnixStreamServer(str(path), Handler) as server:
        server.daemon_threads = True
        bound = path.stat()
        try:
            path.chmod(0o600)
            thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:
                yield
            finally:
                with lock:
                    closing = True
                server.shutdown()
                thread.join()
        finally:
            if path.exists() and os.path.samestat(path.stat(), bound):
                path.unlink()
