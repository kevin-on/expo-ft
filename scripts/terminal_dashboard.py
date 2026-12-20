"""Standalone terminal for synchronous EXPO-FT training and evaluation."""
import argparse
import codecs
import curses
import json
import os
from pathlib import Path
import select
import socket
import sys


def request(path, action, robot=None):
    command = {"action": action}
    if robot is not None:
        command["robot"] = robot
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(3)
        connection.connect(str(path))
        connection.sendall(json.dumps(command).encode() + b"\n")
        with connection.makefile("rb") as response:
            line = response.readline()
    if not line:
        raise ConnectionError("Control socket closed")
    result = json.loads(line)
    if not result["ok"]:
        raise RuntimeError(result["error"])
    return result


_KOREAN_KEYS = str.maketrans("ㅇㄹㄱㅅㅡㅂㄲㅆㅃ", "dfrtmqrtq")


class Keys:
    """Ignore escape sequences and bracketed paste, even across reads."""
    def __init__(self):
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.escape = ""
        self.pasting = False

    def read(self, data):
        for char in self.decoder.decode(data):
            if char == "\x1b":
                self.escape = char
            elif self.escape:
                self.escape += char
                if self.escape in ("\x1b[", "\x1bO"):
                    continue
                if len(self.escape) > 2 and not "@" <= char <= "~":
                    continue
                if self.escape == "\x1b[200~":
                    self.pasting = True
                elif self.escape == "\x1b[201~":
                    self.pasting = False
                self.escape = ""
            elif not self.pasting:
                yield char.lower().translate(_KOREAN_KEYS)


def shortcut(key, state):
    if key == "q" or (key == "\x1b" and state["kind"] == "eval"):
        return ("stop",)
    if key == " ":
        ready = [r["robot_id"] for r in state["robots"] if r["status"] == "READY"]
        if not ready:
            return None
        if len(ready) == len(state["robots"]):
            return ("start_all",)
        # With two robots only one is READY. Don't start its resetting peer.
        return "start", ready[0]
    if key == "m" and state["kind"] == "training":
        return ({"manual": "auto", "auto": "manual"}[state["mode"]],)
    for robot in state["robots"]:
        i = robot["robot_id"]
        if key == str(i) and robot["status"] == "READY":
            return "start", i
        if key == "rt"[i] and robot["status"] in ("READY", "BLOCKED"):
            return "reset", i
        if key == "df"[i]:
            if state["kind"] == "eval" and robot["status"] in ("READY", "DONE"):
                return "undo", i
            if robot["status"] in ("STARTING", "RUNNING", "HUMAN"):
                return "discard", i


def lines(state):
    name = state["run_name"]
    if state["kind"] == "training":
        title = (f"Training {name}   {state['mode'].upper()}   Round {state['round']}   "
                 f"Policy {state['policy_step']}   {state['phase']}")
        controls = "d/f discard + manual   m auto/manual   q stop"
    elif state["kind"] == "eval":
        title = f"Evaluation {name}"
        controls = "d/f discard current or undo last   q/Esc stop"
    else:
        raise ValueError(f"Unknown session: {state['kind']}")
    yield title
    yield "0/1 start   Space start READY   r/t reset READY or BLOCKED"
    yield controls + "   x detach"
    for row in state["robots"]:
        n, successes = row["episodes"], row["successes"]
        status = f"robot{row['robot_id']}  {row['status']:<10}"
        hz = "-" if row["hz"] is None else f"{row['hz']:.1f}"
        progress = f"        step {row['steps']}/{state['max_steps']}  {hz} Hz"
        if state["kind"] == "training":
            progress += f"  human {row['human']}  {row['seconds']:.1f}s  transitions {row['transitions']:,}"
        elif state["kind"] == "eval":
            status += f"  episodes {n}/{state['num_episodes']}"
        yield ""
        yield f"{status}  success {successes}/{n} ({successes / n if n else 0:.0%})  last {row['last']}"
        yield progress
        if row["notice"]:
            yield "        " + row["notice"]
    if state["kind"] == "training":
        yield ""
        yield f"Total transitions: {sum(r['transitions'] for r in state['robots']):,}"


def display(screen, path):
    # Ask supporting terminals to mark pasted text, so it cannot trigger shortcuts.
    sys.stdout.write("\x1b[?2004h")
    sys.stdout.flush()
    try:
        run(screen, path)
    finally:
        sys.stdout.write("\x1b[?2004l")
        sys.stdout.flush()


def run(screen, path):
    fd = sys.stdin.fileno()
    keys = Keys()
    rejected = ""
    while True:
        state = request(path, "status")["state"]
        screen.erase()
        height, width = screen.getmaxyx()
        for y, line in enumerate(lines(state)):
            if y >= height:
                break
            screen.addnstr(y, 0, line, width - 1)
        if rejected:
            screen.addnstr(height - 1, 0, rejected, width - 1)
        screen.refresh()
        if not select.select([fd], [], [], 0.1)[0]:
            continue
        data = os.read(fd, 4096)
        if not data:
            return
        batch = list(keys.read(data))
        if keys.escape == "\x1b" and not keys.pasting and not select.select([fd], [], [], 0.025)[0]:
            keys.escape = ""
            batch.append("\x1b")
        # Keep the displayed targets for the whole read. An accepted start
        # makes d/f cancel that attempt, never undo a completed episode.
        for key in batch:
            if key == "x":
                return
            command = shortcut(key, state)
            if not command:
                continue
            action = command[0]
            if not request(path, *command)["accepted"]:
                rejected = f"Rejected: {action}"
                continue
            rejected = ""
            if action == "stop":
                return
            if action in ("manual", "auto"):
                state["mode"] = action
            if action == "discard" and state["kind"] == "training":
                state["mode"] = "manual"
            for row in state["robots"]:
                if action in ("auto", "start_all") and row["status"] == "READY":
                    row["status"] = "STARTING"
                elif len(command) == 2 and row["robot_id"] == command[1]:
                    row["status"] = {"start": "STARTING", "discard": "DISCARDING",
                                     "reset": "RESETTING", "undo": "DELETING LAST"}[action]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, type=Path)
    args = parser.parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("Run this client in an interactive terminal")
    try:
        curses.wrapper(display, args.socket.expanduser())
    except KeyboardInterrupt:
        pass  # Detach only.
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f"{args.socket}: {exc}") from exc


if __name__ == "__main__":
    main()
