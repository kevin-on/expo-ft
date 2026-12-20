"""Independent evaluation. Only the eval loop commits or removes results."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
import json
from queue import Empty, Queue
import threading

from expo_ft.env.contract import EpisodeStartCancelled
from expo_ft.env.control_socket import serve_control
from expo_ft.env.rollout import collect_episode, home_status, live_hz


class Robot:
    def __init__(self, robot_id, env):
        self.id = robot_id
        self.env = env
        self.episodes = []
        self.stopped = threading.Event()
        self.steps = 0
        self.step_times = deque(maxlen=11)  # Ten intervals between completed steps.
        self.status = "RESETTING"
        self.notice = ""
        self.future = None

    @property
    def live_hz(self):
        if self.status == "RUNNING":
            return live_hz(self.step_times)

    def record_step(self, now, is_hil, *, handoff):
        self.step_times.append(now)
        self.steps += 1

    def finish(self, num_episodes):
        """Apply one completed operation and report whether the results changed."""
        future, self.future = self.future, None
        try:
            result = future.result()
        except EpisodeStartCancelled as exc:
            self.status, self.notice = home_status(exc.result)
            return False
        if self.status == "RUNNING":
            episode = result
            if episode is None:  # Stopped on exit.
                return False
            rows = episode["transitions"]
            self.episodes.append({
                "robot_id": self.id, "episode": len(self.episodes) + 1,
                "success": episode["success"], "steps": len(rows),
                "return": float(sum(t["rewards"] for t in rows)), "rollout_hz": episode["rollout_hz"],
            })
            self.status = "RESETTING"
            return True
        if self.status == "DISCARDING":
            # The terminal observation can finish even after stop was requested.
            self.status = "DELETING CURRENT"
            return False
        if self.status == "DELETING CURRENT":
            self.status = "RESETTING"
            return False
        deleted = self.status == "DELETING LAST"
        if deleted:
            self.episodes.pop()
            self.status = "READY"
        elif self.status == "RESETTING":
            self.status, self.notice = home_status(result)
            if self.status == "READY" and len(self.episodes) == num_episodes:
                self.status = "DONE"
        else:
            raise RuntimeError(f"Unexpected robot status: {self.status}")
        self.steps = 0
        return deleted


def summarize(episodes):
    n = len(episodes)
    return dict(episodes=n,
                success_rate=sum(ep["success"] for ep in episodes) / n if n else None,
                mean_return=sum(ep["return"] for ep in episodes) / n if n else None,
                mean_steps=sum(ep["steps"] for ep in episodes) / n if n else None)


def save_results(robots, output_dir):
    episodes = [ep for robot in robots.values() for ep in robot.episodes]
    result = dict(episodes=episodes, overall=summarize(episodes), robots={
        f"robot{i}": summarize(robot.episodes) for i, robot in robots.items()})
    temporary = output_dir / "results.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output_dir / "results.json")


class EvalControl:
    def __init__(self, envs, pool, sample, num_episodes, replan_steps, control_hz, max_steps, output_dir):
        self.robots = {i: Robot(i, env) for i, env in envs.items()}
        self.pool = pool
        self.sample = sample
        self.num_episodes = num_episodes
        self.replan_steps = replan_steps
        self.control_hz = control_hz
        self.max_steps = max_steps
        self.output_dir = output_dir

    def snapshot(self):
        robots = []
        for r in self.robots.values():
            last = "-"
            if r.episodes:
                last = "SUCCESS" if r.episodes[-1]["success"] else "FAIL"
            robots.append(dict(robot_id=r.id, status=r.status, notice=r.notice, steps=r.steps, hz=r.live_hz,
                               episodes=len(r.episodes), successes=sum(ep["success"] for ep in r.episodes), last=last))
        return dict(kind="eval", run_name=self.output_dir.name, max_steps=self.max_steps,
                    num_episodes=self.num_episodes, robots=robots)

    def command(self, action, robot_id):
        if action == "status":
            return self.snapshot()
        if action == "start_all":
            started = [self.command("start", i) for i in self.robots]
            return any(started)
        robot = self.robots.get(robot_id)
        if robot is None:
            return False
        if action == "start" and robot.status == "READY":
            robot.stopped.clear()
            robot.step_times.clear()
            robot.notice = ""
            robot.status = "RUNNING"
            robot.future = self.pool.submit(collect_episode, robot.env, partial(self.sample, robot_id),
                self.replan_steps, self.control_hz, robot_id=robot_id, stopped=robot.stopped,
                progress=robot, max_steps=self.max_steps)
        elif action == "reset" and robot.status in ("READY", "BLOCKED"):
            robot.notice = ""
            robot.status = "RESETTING"
            robot.future = self.pool.submit(robot.env.reset_only)
        elif action == "discard" and robot.status == "RUNNING":
            robot.status = "DISCARDING"
            robot.stopped.set()
        elif action == "undo" and robot.status in ("READY", "DONE") and robot.episodes:
            robot.status = "DELETING LAST"
            robot.future = self.pool.submit(robot.env.discard_episode, len(robot.episodes))
        else:
            return False
        return True

    def process_completed_workers(self):
        for robot in self.robots.values():
            if robot.future is None or not robot.future.done():
                continue
            if robot.finish(self.num_episodes):
                save_results(self.robots, self.output_dir)
            if robot.status == "RESETTING":
                robot.future = self.pool.submit(robot.env.reset_only)
            elif robot.status == "DELETING CURRENT":
                robot.future = self.pool.submit(robot.env.discard_episode, len(robot.episodes) + 1)

    def run(self, requests):
        try:
            for robot in self.robots.values():
                robot.future = self.pool.submit(robot.env.reset_only)
            while True:
                self.process_completed_workers()
                try:
                    action, robot_id, reply = requests.get(timeout=0.05)
                except Empty:
                    continue
                if action == "stop":
                    break
                try:
                    reply.set_result(self.command(action, robot_id))
                except BaseException:
                    reply.set_exception(RuntimeError("Evaluation failed"))
                    raise
        finally:
            # Cancel before acknowledging stop or waiting for the socket server to exit.
            for robot in self.robots.values():
                robot.stopped.set()
        reply.set_result(True)

    def close(self):
        # Unblock accept/recv before joining. Keep sockets needed for accepted deletes.
        for robot in self.robots.values():
            if robot.status in ("RESETTING", "RUNNING", "READY", "DONE") or robot.future is None:
                robot.env.close()
        for robot in self.robots.values():
            future = robot.future
            if future is None or robot.status == "RESETTING":
                continue
            if robot.status == "RUNNING":
                if future.done() and not future.exception() and robot.finish(self.num_episodes):
                    save_results(self.robots, self.output_dir)
                continue
            try:
                if robot.finish(self.num_episodes):
                    save_results(self.robots, self.output_dir)
                if robot.status == "DELETING CURRENT":
                    robot.env.discard_episode(len(robot.episodes) + 1)
            finally:
                robot.env.close()


def evaluate(control_socket, envs, sample, num_episodes, replan_steps, control_hz, max_steps, output_dir):
    requests = Queue()

    def submit(action, robot):
        reply = Future()
        requests.put((action, robot, reply))
        return reply

    # One outstanding operation per robot. Only this thread applies requests.
    with ThreadPoolExecutor(max_workers=len(envs)) as pool:
        control = EvalControl(envs, pool, sample, num_episodes, replan_steps, control_hz, max_steps, output_dir)
        try:
            with serve_control(control_socket, submit):
                control.run(requests)
        finally:
            # The server no longer accepts requests, including on worker failure.
            while not requests.empty():
                requests.get_nowait()[2].set_exception(RuntimeError("Evaluation stopped"))
            control.close()
