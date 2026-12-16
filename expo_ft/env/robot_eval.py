"""Independent evaluation. Only the dashboard thread commits or removes results."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import curses
from functools import partial
import json
import threading

from expo_ft.env.contract import EpisodeStartCancelled
from expo_ft.env.dashboard import draw, home_status, live_hz, shortcut
from expo_ft.env.rollout import collect_episode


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


def evaluate(screen, envs, sample, num_episodes, replan_steps, control_hz, max_steps, output_dir):
    robots = {i: Robot(i, env) for i, env in envs.items()}
    # One outstanding operation per socket. No worker waits for a peer or reads keys.
    with ThreadPoolExecutor(max_workers=len(robots)) as pool:
        try:
            for robot in robots.values():
                robot.future = pool.submit(robot.env.reset_only)
            while True:
                for robot in robots.values():
                    if robot.future is None or not robot.future.done():
                        continue
                    if robot.finish(num_episodes):
                        save_results(robots, output_dir)
                    if robot.status == "RESETTING":
                        robot.future = pool.submit(robot.env.reset_only)
                    elif robot.status == "DELETING CURRENT":
                        robot.future = pool.submit(robot.env.discard_episode, len(robot.episodes) + 1)

                key = read_command(screen, robots, num_episodes, max_steps)
                if key in ("\x1b", "q"):
                    break
                for i, robot in robots.items():
                    if key in (" ", str(i)) and robot.status == "READY":
                        robot.stopped.clear()
                        robot.step_times.clear()
                        robot.notice = ""
                        robot.status = "RUNNING"
                        robot.future = pool.submit(collect_episode, robot.env, partial(sample, i),
                            replan_steps, control_hz, robot_id=i, stopped=robot.stopped,
                            progress=robot, max_steps=max_steps)
                    elif key == "rt"[i] and robot.status in ("READY", "BLOCKED"):
                        robot.notice = ""
                        robot.status = "RESETTING"
                        robot.future = pool.submit(robot.env.reset_only)
                    elif key == "df"[i]:
                        if robot.status == "RUNNING":
                            robot.status = "DISCARDING"
                            robot.stopped.set()
                        elif robot.status in ("READY", "DONE") and robot.episodes:
                            robot.status = "DELETING LAST"
                            robot.future = pool.submit(robot.env.discard_episode, len(robot.episodes))
        finally:
            # Unblock accept/recv before joining. Keep sockets needed for accepted deletes.
            for robot in robots.values():
                robot.stopped.set()
                if robot.status in ("RESETTING", "RUNNING", "READY", "DONE") or robot.future is None:
                    robot.env.close()
            for robot in robots.values():
                future = robot.future
                if future is None or robot.status == "RESETTING":
                    continue
                if robot.status == "RUNNING":
                    if future.done() and not future.exception() and robot.finish(num_episodes):
                        save_results(robots, output_dir)
                    continue
                try:
                    if robot.finish(num_episodes):
                        save_results(robots, output_dir)
                    if robot.status == "DELETING CURRENT":
                        robot.env.discard_episode(len(robot.episodes) + 1)
                finally:
                    robot.env.close()


def read_command(screen, robots, num_episodes, max_steps):
    lines = ["Policy evaluation    0/1 start    Space start all READY    Esc quit",
             "r/t reset READY or BLOCKED    d/f discard current or last episode (robot0/robot1)"]
    for i, robot in robots.items():
        n = len(robot.episodes)
        successes = sum(ep["success"] for ep in robot.episodes)
        last = "-"
        if n:
            last = "SUCCESS" if robot.episodes[-1]["success"] else "FAIL"
        hz = robot.live_hz
        hz_text = f"{hz:.1f}" if hz is not None else "-"
        lines.extend(["", f"robot{i}  {robot.status:<10}  episodes {n}/{num_episodes}  success {successes}/{n}  last {last}",
                      f"        step {robot.steps}/{max_steps}  {hz_text} Hz"])
        if robot.notice:
            lines.append(f"        {robot.notice}")
    draw(screen, lines)
    screen.timeout(50)
    try:
        key = screen.get_wch()
    except curses.error:  # 50 ms refresh timeout
        return None
    return shortcut(key) if isinstance(key, str) else None
