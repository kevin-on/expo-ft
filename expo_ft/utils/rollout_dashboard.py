"""Shared rollout controls for the terminal and optional local socket."""
from contextlib import ExitStack
import logging
import os
from pathlib import Path
import select
import sys
import termios
import threading
import time
import tty

from expo_ft.dashboard import control_request, serve
from expo_ft.env.rollout_timing import RolloutMetrics, format_rollout_metrics
from expo_ft.env.reset_guard import guard_notice
from expo_ft.env.terminal_keys import TerminalKeys


class RolloutProgress:
    """Checkpointed episode totals, independent of whether a TUI is running."""

    def __init__(self, num_robot, state=None):
        self.robots = ([dict(completed=0, successes=0, last='-', transitions=0)
                        for _ in range(num_robot)] if state is None
                       else [dict(row) for row in state])
        if len(self.robots) != num_robot:
            raise ValueError('Rollout progress robot count changed')

    def record(self, robot, transition):
        row = self.robots[robot]
        row['transitions'] += 1
        if transition['dones']:
            success = bool(transition.get('is_success', False))
            row['completed'] += 1
            row['successes'] += int(success)
            row['last'] = 'success' if success else 'failure'

    def snapshot(self):
        return [dict(row) for row in self.robots]


class RolloutDashboard:
    def __init__(self, num_robot, max_steps, mode="manual", socket_path=None, run_id=None):
        self.run_id = run_id
        self.mode, self.max_steps = mode, max_steps
        self.socket_path = socket_path
        self.server = ExitStack()
        self.condition = threading.Condition()
        self.closed = threading.Event()
        self.quit_requested = False
        self.round = 0
        self.policy = "-"
        self.phase = "Waiting for learner policy"
        self.message = ""
        self.total_transitions = 0
        self.states = [dict(status="connecting", steps=0, completed=0, successes=0,
                            last="-", transitions=0, seconds=0., started=None, human=0,
                            attempt_transitions=0) for _ in range(num_robot)]
        self.recent = [[] for _ in range(num_robot)]
        self.metrics = [RolloutMetrics() for _ in range(num_robot)]
        self.fd = None
        self.thread = None
        self.lines = 0
        self.log_handler = None
        self.old_handlers = None
        self.keys = TerminalKeys()

    def check(self):
        if self.quit_requested:
            raise RuntimeError("Rollout stopped from inference dashboard")

    def set_phase(self, phase):
        with self.condition:
            self.phase = phase

    def restore_progress(self, progress, total_transitions):
        with self.condition:
            if len(progress) != len(self.states):
                raise ValueError('Rollout progress robot count changed')
            for state, row in zip(self.states, progress):
                for name in ('completed', 'successes', 'last', 'transitions'):
                    state[name] = row[name]
            self.total_transitions = total_transitions

    def resetting(self, robot):
        with self.condition:
            self.states[robot].update(status="resetting", started=None)

    def reset_done(self, robot, result=None):
        with self.condition:
            result = result or {'state': 'ready'}
            self.states[robot].update(status='blocked' if result['state'] == 'blocked' else 'waiting policy',
                                      notice=guard_notice(result))

    def start_cancelled(self, robot, result):
        with self.condition:
            self.states[robot].update(status='blocked' if result['state'] == 'blocked' else 'ready',
                                      steps=0, started=None, notice=guard_notice(result))
            self.condition.notify_all()

    def ready(self, round_id, policy):
        with self.condition:
            # Never carry start keys typed during reset/update into a new round.
            if self.fd is not None:
                termios.tcflush(self.fd, termios.TCIFLUSH)
            self.keys.reset()
            self.round, self.policy = round_id + 1, policy
            self.phase = "Rollout"
            for state in self.states:
                state.update(status='blocked' if state['status'] == 'blocked' else 'ready',
                             steps=0, seconds=0., started=None, human=0, attempt_transitions=0)
            for rate in self.metrics:
                rate.reset()
            self.condition.notify_all()

    def command(self, action, robot=None):
        """Apply a single command under the same lock as the rollout start gates."""
        with self.condition:
            if action in ('start', 'discard', 'reset'):
                if type(robot) is not int or not 0 <= robot < len(self.states):
                    raise ValueError('Expected a configured robot index')
                state = self.states[robot]
                status = state['status']
            elif robot is not None:
                raise ValueError(f'{action} takes no robot index')

            if self.quit_requested and action in ('manual', 'auto', 'start', 'start_all', 'discard', 'reset'):
                return False
            accepted = True
            if action in ('manual', 'auto'):
                self.mode = action
                self.message = f"Mode: {self.mode}; running episodes continue"
            elif action == 'stop':
                self.quit_requested = True
            elif action == 'start':
                accepted = status == 'ready'
                if accepted:
                    state['status'] = 'starting'
                    self.message = f'Start: {robot}'
                else:
                    self.message = f'Robot {robot}: {status}; start/stop ignored'
            elif action == 'discard':
                accepted = status in ('starting', 'running', 'human')
                if accepted:
                    self.mode = 'manual'
                    state['status'] = 'discarding'
                    self.message = f'MANUAL; discard robot {robot}: stop actions, release stream, then reset'
                else:
                    self.message = f'Robot {robot}: {status}; discard ignored'
            elif action == 'reset':
                accepted = status == 'blocked' or (self.mode == 'manual' and status == 'ready')
                if accepted:
                    state['status'] = 'resetting'
                    self.message = f"Reset robot {robot}; press start after READY"
                else:
                    self.message = "Reset ignored: requires a BLOCKED robot or manual READY robot"
            elif action == 'start_all':
                started = []
                for index, state in enumerate(self.states):
                    if state["status"] == "ready":
                        state["status"] = "starting"
                        started.append(str(index))
                accepted = bool(started)
                self.message = "Start: " + ", ".join(started) if started else "No READY robot; start ignored"
            else:
                raise ValueError(f'Unknown rollout command: {action}')
            self.condition.notify_all()
            return accepted

    def handle_key(self, key):
        with self.condition:
            if key == b'm':
                if self.mode == 'auto':
                    self.command('manual')
                elif self.mode == 'manual':
                    self.command('auto')
                else:
                    raise ValueError(f'Unknown rollout mode: {self.mode}')
            elif key == b'q':
                self.command('stop')
            elif key == b' ':
                self.command('start_all')
            elif key in (b'0', b'1', b'r', b't'):
                robot = int(key in (b'1', b't'))
                reset = key in (b'r', b't')
                if robot >= len(self.states):
                    self.message = ('Reset ignored: requires a BLOCKED robot or manual READY robot'
                                    if reset else f'Robot {robot}: unavailable; start/stop ignored')
                elif reset:
                    self.command('reset', robot)
                elif self.states[robot]['status'] in ('starting', 'running', 'human'):
                    self.command('discard', robot)
                else:
                    self.command('start', robot)
            else:
                self.message = f'Unrecognized key {key.decode("utf-8", "replace")!r}; use 0/1 to start/stop'
            logging.info('TUI key=%r mode=%s robots=%s message=%s', key, self.mode,
                         [s['status'] for s in self.states], self.message)

    def wait_for_start(self, robot, stopped, reset=None):
        while not stopped.is_set() and not self.quit_requested:
            with self.condition:
                state = self.states[robot]
                if state['status'] == 'discarding':
                    return True  # Let the collector discard even before its first observation.
                if state["status"] == "starting" or (state["status"] == "ready" and self.mode == "auto"):
                    state.update(status="starting", started=time.monotonic(), notice='')
                    return True
                if state["status"] != "resetting":
                    self.condition.wait(.1)
                    continue
            # This robot's collector owns its RPCs; never hold the UI lock during
            # motion or allow a start request to race the reset.
            try:
                if reset is None:
                    raise RuntimeError("Manual reset callback is unavailable")
                result = reset() or {'state': 'ready'}
            except BaseException:
                with self.condition:
                    self.states[robot]["status"] = "error"
                raise
            with self.condition:
                if stopped.is_set() or self.quit_requested:
                    return False
                self.states[robot].update(status='blocked' if result['state'] == 'blocked' else 'ready',
                                          notice=guard_notice(result))
                self.condition.notify_all()
        return False

    def step(self, robot, steps, is_hil, *, trainable=True, timing=None):
        with self.condition:
            state = self.states[robot]
            self.metrics[robot].step(timing=timing)
            state.update(status='discarding' if state['status'] == 'discarding'
                         else ('human' if is_hil else 'running'), steps=steps)
            state["human"] += int(bool(is_hil))
            state['transitions'] += int(trainable)
            state['attempt_transitions'] += int(trainable)
            self.total_transitions += int(trainable)

    def episode_done(self, robot, success, initial_id=None):
        with self.condition:
            state = self.states[robot]
            if state['status'] == 'discarding':
                return False
            state["seconds"] = time.monotonic() - state["started"]
            state.update(status="done", last="success" if success else "failure", started=None)
            state["completed"] += 1
            state["successes"] += int(bool(success))
            self.recent[robot].append(dict(episode=state["completed"], success=bool(success),
                steps=state["steps"], human=state["human"], initial_id=initial_id,
                policy=self.policy, round=self.round))
            self.recent[robot] = self.recent[robot][-4:]
            return True

    def discard_requested(self, robot):
        with self.condition:
            return self.states[robot]['status'] == 'discarding'

    def discard_started(self, robot):
        with self.condition:
            self.states[robot].update(status='discarding', notice='Waiting for discarded stream cleanup')

    def discard_reset_done(self, robot, result=None):
        with self.condition:
            state = self.states[robot]
            removed = state['attempt_transitions']
            state['transitions'] -= removed
            self.total_transitions -= removed
            result = result or {'state': 'ready'}
            state.update(status='blocked' if result['state'] == 'blocked' else 'ready',
                         steps=0, human=0, seconds=0., started=None, attempt_transitions=0,
                         notice=guard_notice(result) or 'Attempt discarded; ready for a new rollout')
            self.message = f'Robot {robot} attempt discarded; {state["status"].upper()}'
            self.metrics[robot].reset()
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            robots = {}
            for index, state in enumerate(self.states):
                row = dict(state, recent=list(self.recent[index]))
                started = row.pop('started')
                if started is not None:
                    row['seconds'] = time.monotonic() - started
                row.update(self.metrics[index].snapshot(active=state['status'] in ('running', 'human')))
                robots[index] = row
            return dict(run_id=self.run_id, mode=self.mode, round=self.round, policy=self.policy, phase=self.phase,
                        max_steps=self.max_steps, total_transitions=self.total_transitions,
                        robots=robots, message=self.message, quit_requested=self.quit_requested)

    def draw(self):
        view = self.snapshot()
        rows = [f"Online FT | {view['mode'].upper()} | Round {view['round']} | Policy {view['policy']} | {view['phase']}",
                f"Total transitions: {view['total_transitions']:,} (online replay; excludes demos and handoff polls)",
                "0/1: start READY robot / stop active robot  Space: start READY robots",
                "Stop: discard attempt + MANUAL + reset. r/t: reset READY/BLOCKED  m: auto/manual  q: quit (Korean keys accepted)",
                "Robot  Status          Step     Episodes   Success       Last       Seconds  Human  Transitions"]
        for robot, state in view['robots'].items():
            count = state["completed"]
            rate = state["successes"] / count if count else 0.
            rows.append(f"  {robot}    {state['status']:<14} {state['steps']:>3}/{view['max_steps']:<3}"
                        f"  {count:>4}     {state['successes']:>3} ({rate:>4.0%})"
                        f"  {state['last']:<9} {state['seconds']:>6.1f}s  {state['human']:>4}  {state['transitions']:>8,}")
            rows.append('       ' + format_rollout_metrics(state))
            if state.get('notice'):
                rows.append('       ' + state['notice'])
        rows.append(view['message'])
        if self.lines:
            print(f"\033[{self.lines}F", end="")
        print("\033[?25l" + "\n".join("\033[2K" + row for row in rows), flush=True)
        self.lines = len(rows)

    def _terminal_loop(self):
        try:
            while not self.closed.is_set():
                # Serialize reads with ready() so pre-ready input is never queued.
                with self.condition:
                    if select.select([self.fd], [], [], 0)[0]:
                        keys = os.read(self.fd, 64)
                        if not keys:
                            self.quit_requested = True
                        else:
                            for key in self.keys.feed(keys):
                                self.handle_key(key)
                self.draw()
                self.closed.wait(.1)
        except BaseException:
            logging.exception("Inference dashboard failed")
            self.quit_requested = True

    def _socket_request(self, action, **kwargs):
        reply, image = control_request(self, action, **kwargs)
        if action != 'status':
            logging.info('Dashboard action=%s robot=%s accepted=%s mode=%s robots=%s', action,
                         kwargs.get('robot'), reply['accepted'], self.mode, [s['status'] for s in self.states])
        return reply, image

    def start(self, log_path):
        terminal = sys.stdin.isatty() and sys.stdout.isatty()
        if not terminal and not self.socket_path:
            raise ValueError("Rollout dashboard requires a terminal or --dashboard_socket")
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self.log_handler = logging.FileHandler(log_path)
        self.log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.old_handlers = logging.getLogger().handlers[:]
        logging.getLogger().handlers = [self.log_handler]
        self.message = f"Log: {log_path} | Totals continue from the learner checkpoint on resume"
        self.server.enter_context(serve(self.socket_path, self._socket_request, lock=self.condition))
        if not terminal:
            return
        self.fd = sys.stdin.fileno()
        self.old_termios = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.thread = threading.Thread(target=self._terminal_loop, name="rollout-dashboard", daemon=True)
        self.thread.start()

    def close(self):
        self.closed.set()
        self.server.close()
        if self.thread is not None:
            self.thread.join()
            self.draw()
        if self.fd is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_termios)
            print("\033[?25h", end="", flush=True)
        if self.old_handlers is not None:
            logging.getLogger().handlers = self.old_handlers
        if self.log_handler is not None:
            self.log_handler.close()
