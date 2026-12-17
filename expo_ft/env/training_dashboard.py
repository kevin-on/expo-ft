"""Interactive controls for round-based online training."""
import codecs
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import curses
import logging
import os
import select
import sys
import threading
import time

from expo_ft.env.dashboard import draw, home_status, live_hz, shortcut


class TrainingStopped(Exception):
    """The dashboard stopped training without requesting a checkpoint."""


class RobotProgress:
    def __init__(self, lock):
        self.lock = lock
        self.episodes = self.successes = self.transitions = 0
        self.last = "-"
        self.status = "RESETTING"
        self.notice = ""
        self.stopped = threading.Event()
        self.step_times = deque(maxlen=11)
        self.clear_attempt()

    def clear_attempt(self):
        self.step_times.clear()
        self.steps = self.human = self.handoffs = 0
        self.started = None
        self.seconds = 0.0

    def record_step(self, now, is_hil, *, handoff):
        with self.lock:
            if self.stopped.is_set():
                return
            self.step_times.append(now)
            self.steps += 1
            self.human += int(is_hil)
            self.handoffs += int(handoff)
            self.status = "HUMAN" if is_hil else "RUNNING"

    def record_episode(self, episode):
        self.episodes += 1
        self.successes += int(episode["success"])
        self.last = "SUCCESS" if episode["success"] else "FAIL"
        self.transitions += len(episode["transitions"])


class TrainingDashboard:
    def __init__(self, robot_ids, max_steps, mode):
        if mode == "auto":
            self.auto = True
        elif mode == "manual":
            self.auto = False
        else:
            raise ValueError(f"Unsupported rollout mode: {mode}")
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.robot_ids = list(robot_ids)
        self.robots = [RobotProgress(self.condition) for _ in self.robot_ids]
        self.max_steps = max_steps
        self.round = self.policy_step = 0
        self.phase = "Initial reset"
        self._fd = None
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._escape = ""
        self._pasting = False

    def stop(self):
        with self.condition:
            self.stopped.set()
            for robot in self.robots:
                robot.stopped.set()
            self.condition.notify_all()
            return {i for i, robot in enumerate(self.robots) if robot.status == "DISCARDING"}

    def check(self):
        if self.stopped.is_set():
            raise TrainingStopped

    def reset_for_round(self, slot, reset):
        robot = self.robots[slot]
        with self.condition:
            self.check()
            robot.status = "RESETTING"
            robot.notice = ""
        result = reset()
        with self.condition:
            robot.status = "WAITING"
        return result

    def ready(self, round_id, reset_results):
        with self.condition:
            self._read_pending()
            self.check()
            self.round = round_id
            self.phase = "Rollout"
            for robot, result in zip(self.robots, reset_results, strict=True):
                self._apply_home_result(robot, result)

    def handle_key(self, key):
        key = shortcut(key)
        if key == "q":
            self.stop()
            return
        with self.condition:
            if key == "m":
                self.auto = not self.auto
            for robot_id, robot in zip(self.robot_ids, self.robots, strict=True):
                if robot.status in ("STARTING", "RUNNING", "HUMAN") and key == "df"[robot_id]:
                    self.auto = False
                    robot.status = "DISCARDING"
                    robot.stopped.set()
                    robot.clear_attempt()
                elif robot.status in ("READY", "BLOCKED") and key == "rt"[robot_id]:
                    robot.status = "RESETTING"
                    robot.notice = ""
                elif robot.status == "READY" and (self.auto or key in (" ", str(robot_id))):
                    robot.status = "STARTING"
            self.condition.notify_all()

    def _apply_home_result(self, robot, result):
        robot.clear_attempt()
        robot.stopped.clear()
        robot.status, robot.notice = home_status(result)
        if self.auto and robot.status == "READY":
            robot.status = "STARTING"

    def home_checked(self, slot, result):
        with self.condition:
            self._read_pending()
            self.check()
            self._apply_home_result(self.robots[slot], result)

    def wait_for_start(self, slot, reset):
        """Called by the robot's worker, which owns its socket until episode end."""
        robot = self.robots[slot]
        while True:
            with self.condition:
                self.condition.wait_for(lambda: robot.status not in ("READY", "BLOCKED") or self.stopped.is_set())
                self.check()
                if robot.status == "DISCARDING":
                    return robot  # Cancelled before the worker sent start_episode.
                if robot.status == "STARTING":
                    robot.started = time.monotonic()
                    robot.notice = ""
                    robot.status = "RUNNING"
                    return robot
                if robot.status != "RESETTING":
                    raise RuntimeError(f"Unexpected status before rollout: {robot.status}")
            self.home_checked(slot, reset())  # Reset outside the UI lock.

    def finish(self, slot, episode):
        """Serialize acceptance with a discard arriving during the last RPC."""
        with self.condition:
            robot = self.robots[slot]
            if robot.status == "DISCARDING":
                return False
            self.check()
            robot.record_episode(episode)
            robot.seconds = time.monotonic() - robot.started
            robot.started = None
            robot.status = "DONE"
            return True

    def lines(self):
        mode = "AUTO" if self.auto else "MANUAL"
        lines = [f"Online FT   {mode}   Round {self.round}   Policy {self.policy_step}   {self.phase}",
                 f"{'/'.join(map(str, self.robot_ids))} start   Space start READY   "
                 f"{'/'.join('rt'[i] for i in self.robot_ids)} reset READY or BLOCKED",
                 f"{'/'.join('df'[i] for i in self.robot_ids)} discard current + manual   m auto/manual   q quit"]
        total = 0
        for robot_id, robot in zip(self.robot_ids, self.robots, strict=True):
            running = robot.started is not None
            seconds = time.monotonic() - robot.started if running else robot.seconds
            transitions = robot.transitions + (robot.steps - robot.handoffs if running else 0)
            total += transitions
            rate = robot.successes / robot.episodes if robot.episodes else 0
            hz = live_hz(robot.step_times) if running else None
            hz_text = f"{hz:.1f}" if hz is not None else "-"
            lines.extend(["", f"robot{robot_id}  {robot.status:<10}  success {robot.successes}/{robot.episodes} "
                          f"({rate:.0%})  last {robot.last}  transitions {transitions:,}",
                          f"        step {robot.steps}/{self.max_steps}  {hz_text} Hz  "
                          f"human {robot.human}  {seconds:.1f}s"])
            if robot.notice:
                lines.append(f"        {robot.notice}")
        lines.extend(["", f"Total transitions: {total:,}"])
        return lines

    def _keys(self, data):
        # CSI, SS3 and bracketed paste can span reads. Their digits aren't commands.
        for char in self._decoder.decode(data):
            if char == "\x1b":
                self._escape = "\x1b"
            elif self._escape:
                self._escape += char
                if self._escape in ("\x1b[", "\x1bO"):
                    continue
                if len(self._escape) > 2 and not "@" <= char <= "~":
                    continue
                if self._escape == "\x1b[200~":
                    self._pasting = True
                elif self._escape == "\x1b[201~":
                    self._pasting = False
                self._escape = ""
            elif not self._pasting:
                yield char

    def _read_pending(self):
        # Hold the condition through both the read and the READY transition.
        # A peer that was already READY can still receive its own commands.
        if self._fd is None:
            return
        while not self.stopped.is_set() and select.select([self._fd], [], [], 0)[0]:
            try:
                data = os.read(self._fd, 4096)
            except OSError:
                logging.exception("Training terminal read failed")
                self.stop()
                return
            if not data:
                logging.warning("Training terminal disconnected")
                self.stop()
                return
            for key in self._keys(data):
                self.handle_key(key)
                if self.stopped.is_set():
                    return

    def _terminal(self, screen, started):
        self._fd = sys.stdin.fileno()
        started.set()
        while not self.stopped.is_set():
            with self.condition:
                self._read_pending()
                if self.stopped.is_set():
                    return
                lines = self.lines()
            draw(screen, lines)
            select.select([self._fd], [], [], 0.05)

    @contextmanager
    def run(self, log_path):
        started = threading.Event()

        def display():
            try:
                curses.wrapper(self._terminal, started)
            finally:
                self.stop()
                started.set()

        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger()
        with closing(logging.FileHandler(log_path)) as handler, ThreadPoolExecutor(max_workers=1) as ui:
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            previous, logger.handlers = logger.handlers, [handler]
            try:
                terminal = ui.submit(display)
                try:
                    started.wait()
                    yield
                except TrainingStopped:
                    logging.info("Training stopped by dashboard")
                finally:
                    self.stop()
                    terminal.result()
            finally:
                logger.handlers = previous
