"""Ordered, session-scoped messages over a duplex send_bytes/recv_bytes connection."""
from concurrent.futures import Future
from contextlib import contextmanager, suppress
import json
import struct
import threading

_HEADER = struct.Struct("!I")


class PeerStopped(RuntimeError):
    pass


def receive_async(peer, kind, round_id):
    """One outstanding read. A link can block until its owner closes it or its timeout expires."""
    pending = Future()

    def read():
        try:
            pending.set_result(peer.receive(kind, round_id))
        except Exception as error:
            pending.set_exception(error)

    threading.Thread(target=read, name="learner-reply", daemon=True).start()
    return pending


class Session:
    def __init__(self, connection, session_id):
        if not session_id:
            raise ValueError("Use a fresh, shared session ID for each launch")
        self.connection = connection
        self.session_id = session_id

    def send(self, kind, round_id, *buffers, **fields):
        header = json.dumps(dict(session=self.session_id, kind=kind, round=round_id, **fields)).encode()
        message = _HEADER.pack(len(header)) + header
        self.connection.send_bytes(b"".join((message, *buffers)))

    def receive(self, kind, round_id):
        message = memoryview(self.connection.recv_bytes())
        end = _HEADER.size + _HEADER.unpack_from(message)[0]
        header = json.loads(bytes(message[_HEADER.size:end]))
        if header["session"] != self.session_id:
            raise ValueError("Unexpected split session")
        if header["kind"] == "abort":
            raise PeerStopped(header["reason"])
        expected = (kind,) if isinstance(kind, str) else kind
        if header["kind"] not in expected or header["round"] != round_id:
            raise ValueError(f"Expected {kind} for round {round_id}, got {header['kind']} for round {header['round']}")
        return header, message[end:]


@contextmanager
def session(connection, session_id):
    """Own a dedicated link for one run. Discard both endpoints on failure."""
    peer = Session(connection, session_id)
    try:
        yield peer
    except PeerStopped:
        raise
    except BaseException as exc:
        with suppress(Exception):
            peer.send("abort", None, reason=f"{type(exc).__name__}: {exc}")
        raise
