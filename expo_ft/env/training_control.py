"""Rollout state and operator commands for synchronous training."""
from collections import deque
import threading
import time

from expo_ft.env.rollout import home_status, live_hz


class TrainingStopped(Exception):
    """Training stopped without requesting a checkpoint."""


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


class TrainingControl:
    def __init__(self, robot_ids, max_steps, mode, run_name):
        self.run_name = run_name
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
            self.check()
            self.round = round_id
            self.phase = "Rollout"
            for robot, result in zip(self.robots, reset_results, strict=True):
                self._apply_home_result(robot, result)

    def command(self, action, robot=None):
        with self.condition:
            if action == "status":
                return self.snapshot()
            if self.stopped.is_set():
                return False
            if action == "stop":
                self.stop()
                return True
            if action in ("auto", "manual", "start_all"):
                if action == "auto":
                    self.auto = True
                elif action == "manual":
                    self.auto = False
                    return True
                ready = [r for r in self.robots if r.status == "READY"]
                if action == "start_all" and not ready:
                    return False
                for r in ready:
                    r.status = "STARTING"
            elif robot in self.robot_ids:
                target = self.robots[self.robot_ids.index(robot)]
                if action == "start" and target.status == "READY":
                    target.status = "STARTING"
                elif action == "reset" and target.status in ("READY", "BLOCKED"):
                    target.status = "RESETTING"
                    target.notice = ""
                elif action == "discard" and target.status in ("STARTING", "RUNNING", "HUMAN"):
                    self.auto = False
                    target.status = "DISCARDING"
                    target.stopped.set()
                    target.clear_attempt()
                else:
                    return False
            else:
                return False
            self.condition.notify_all()
            return True

    def _apply_home_result(self, robot, result):
        robot.clear_attempt()
        robot.stopped.clear()
        robot.status, robot.notice = home_status(result)
        if self.auto and robot.status == "READY":
            robot.status = "STARTING"

    def home_checked(self, slot, result):
        with self.condition:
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
            self.home_checked(slot, reset())  # Reset outside the control lock.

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

    def snapshot(self):
        with self.condition:
            robots = []
            for robot_id, r in zip(self.robot_ids, self.robots, strict=True):
                running = r.started is not None
                robots.append(dict(
                    robot_id=robot_id, status=r.status, notice=r.notice, steps=r.steps, human=r.human,
                    episodes=r.episodes, successes=r.successes, last=r.last,
                    transitions=r.transitions + (r.steps - r.handoffs if running else 0),
                    seconds=time.monotonic() - r.started if running else r.seconds,
                    hz=live_hz(r.step_times) if running else None,
                ))
            return dict(kind="training", run_name=self.run_name, mode="auto" if self.auto else "manual",
                        round=self.round, policy_step=self.policy_step, phase=self.phase,
                        max_steps=self.max_steps, robots=robots)
