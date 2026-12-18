"""Private, opt-in dashboard sockets. Each connection carries one JSON line."""
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import socketserver
import threading


def control_request(target, action, **kwargs):
    if action == "status":
        if kwargs:
            raise ValueError("status takes no arguments")
        return {"state": target.snapshot()}, b""
    return {"accepted": target.command(action, **kwargs)}, b""


@contextmanager
def serve(path, handler, *, lock=None):
    if not path:
        yield
        return
    path = Path(path).expanduser().absolute()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("Dashboard socket directory must be owned by you and mode 0700")

    # Serialize commands with their owner's shutdown, never with viewer I/O.
    # WS reads have no control lock. Each camera can wait independently.
    dispatch = lock if lock is not None else nullcontext()
    closing = False

    class Handler(socketserver.StreamRequestHandler):
        timeout = 3

        def handle(self):
            try:
                line = self.rfile.readline(4097)
                if len(line) > 4096 or not line.endswith(b"\n"):
                    raise ValueError("Expected one JSON line up to 4096 bytes")
                request = json.loads(line)
                with dispatch:
                    if closing:
                        return
                    data, image = handler(**request)
                header = json.dumps(dict(ok=True, image_bytes=len(image), **data), allow_nan=False)
            except Exception as error:
                header, image = json.dumps(dict(ok=False, error=str(error))), b""
            try:
                self.wfile.write(header.encode() + b"\n")
                if image:
                    self.wfile.write(image)
            except OSError:
                pass  # Closing a viewer has no effect on the rollout.

    # Binding must fail if another process already owns this path.
    with socketserver.ThreadingUnixStreamServer(str(path), Handler) as server:
        # A partial request or slow reader must never delay worker shutdown.
        server.daemon_threads = True
        bound = path.stat()
        try:
            path.chmod(0o600)
            thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
            thread.start()
            try:
                yield
            finally:
                with dispatch:
                    closing = True
                server.shutdown()
                thread.join()
        finally:
            if path.exists() and os.path.samestat(path.stat(), bound):
                path.unlink()
