"""Online discard/drain integration with in-memory robots, no SDK or JAX."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import runpy
import threading
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
collect_round = runpy.run_path(str(ROOT/'expo_ft/utils/robot_round.py'))['collect_round']
Dashboard = runpy.run_path(str(ROOT/'expo_ft/utils/rollout_dashboard.py'))['RolloutDashboard']


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError('online drain test did not reach its next state')
        time.sleep(.002)


class Env:
    def __init__(self, robot, timeline):
        self.robot, self.timeline = robot, timeline
        self.starts = self.resets = self.discards = self.n = 0
        self.actions = []
        self.closed = False
        self.source = lambda attempt, step: 'policy'
        self.length = lambda attempt: 1
        self.step_hook = None
        self.reset_result = {'state': 'ready'}

    def start_episode(self):
        self.starts += 1
        self.n = 0
        self.timeline.append(('start', self.robot, self.starts))
        return self.get_observation()

    def step(self, action):
        self.n += 1
        self.actions.append((self.starts, np.asarray(action).copy()))
        self.timeline.append(('action', self.robot, self.starts))
        if self.step_hook is not None:
            self.step_hook(self)
        return np.asarray(action), self.source(self.starts, self.n)

    def get_observation(self):
        return dict(robot=self.robot, attempt=self.starts, step=self.n)

    def get_info_for_step(self):
        done = self.n >= self.length(self.starts)
        return done, done, float(done), float(not done)

    def discard_episode(self):
        self.discards += 1
        self.timeline.append(('clear_video', self.robot, self.starts))

    def reset_only(self):
        self.resets += 1
        self.timeline.append(('reset', self.robot, self.starts))
        return self.reset_result

    def close(self):
        self.closed = True


class Run:
    def __init__(self, robots=2, mode='manual'):
        self.ui = Dashboard(robots, 100, mode=mode)
        self.ui.ready(0, 0)
        self.timeline, self.stream, self.ends, self.discards, self.plans = [], [], [], [], []
        self.envs = [Env(r, self.timeline) for r in range(robots)]
        self.transition_hook = self.end_hook = self.sample_hook = None
        self.discard_seen = threading.Event()
        self.ack_release = threading.Event()
        self.ack_release.set()

    def sample(self, observation):
        self.plans.append((observation['robot'], observation['attempt']))
        if self.sample_hook is not None:
            self.sample_hook(observation)
        return np.full((4, 7), observation['attempt'] * 10 + observation['robot'])

    def transition(self, robot, step, record, timing):
        self.stream.append((robot, self.envs[robot].starts, step, dict(record)))
        self.ui.step(robot, step + 1, record['is_hil'],
                     trainable=not record.get('is_handoff', False), timing=timing)
        if self.transition_hook is not None:
            self.transition_hook(robot, step, record)

    def end(self, robot, length, success):
        if self.end_hook is not None:
            self.end_hook(robot)
        accepted = self.ui.episode_done(robot, success)
        if accepted:
            self.ends.append((robot, self.envs[robot].starts, length))
        return accepted

    def discard(self, robot, length):
        self.ui.discard_started(robot)
        self.discards.append((robot, self.envs[robot].starts, length))
        self.timeline.append(('discard_send', robot, self.envs[robot].starts))
        self.discard_seen.set()
        if not self.ack_release.wait(3):
            raise TimeoutError('test discard ACK was not released')
        self.timeline.append(('discard_ack', robot, self.envs[robot].starts))

    @contextmanager
    def running(self):
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(collect_round, self.envs, self.sample, 4, 1000,
                reset_done=True, mark_handoff=True, check_session=self.ui.check,
                wait_for_start=lambda r, stop: self.ui.wait_for_start(r, stop, self.envs[r].reset_only),
                on_start_cancel=self.ui.start_cancelled,
                on_transition=self.transition, on_episode_end=self.end,
                discard_requested=self.ui.discard_requested, on_discard=self.discard,
                on_attempt_reset=self.ui.discard_reset_done)
            try:
                yield future
            finally:
                self.ack_release.set()
                self.ui.handle_key(b'q')


class OnlineDrainTests(unittest.TestCase):
    def test_robot1_drain_ack_and_reset_leave_robot0_ready_and_require_new_manual_start(self):
        run = Run()
        run.envs[1].length = lambda attempt: 10 if attempt == 1 else 1
        run.ack_release.clear()
        run.transition_hook = lambda r, s, row: run.ui.handle_key(b'1') if r == 1 and run.envs[r].starts == 1 else None
        with run.running() as future:
            run.ui.handle_key(b'1')
            self.assertTrue(run.discard_seen.wait(2))
            self.assertEqual(run.ui.states[0]['status'], 'ready')
            self.assertEqual(run.envs[0].starts, 0)
            self.assertEqual(run.envs[1].discards, 0)
            self.assertEqual(run.envs[1].resets, 0)
            self.assertEqual(len(run.envs[1].actions), 1)
            run.ui.handle_key(b'1')  # No queued start while awaiting discard ACK.
            run.ack_release.set()
            wait_for(lambda: run.ui.states[1]['status'] == 'ready')
            self.assertEqual(run.envs[1].starts, 1)
            self.assertEqual(run.discards, [(1, 1, 1)])
            self.assertEqual(run.ends, [])
            self.assertEqual(run.ui.total_transitions, 0)
            events = [event[0] for event in run.timeline if event[1] == 1]
            self.assertLess(events.index('discard_ack'), events.index('clear_video'))
            self.assertLess(events.index('clear_video'), events.index('reset'))
            run.ui.handle_key(b'0')
            wait_for(lambda: run.ui.states[0]['status'] == 'done')
            self.assertEqual(run.envs[1].starts, 1)
            self.assertFalse(future.done())
            run.ui.handle_key(b'1')
            episodes = future.result(timeout=2)
            self.assertEqual([len(rows) for rows, _ in episodes], [1, 1])
            self.assertEqual(sorted(run.ends), [(0, 1, 1), (1, 2, 1)])
            self.assertEqual(run.ui.total_transitions, 2)
            np.testing.assert_array_equal(run.envs[1].actions[-1][1], np.full(7, 21))

    def test_terminal_callback_discard_wins_without_accepted_episode(self):
        run = Run(robots=1)
        run.end_hook = lambda r: run.ui.handle_key(b'0') if run.envs[r].starts == 1 else None
        with run.running() as future:
            run.ui.handle_key(b'0')
            wait_for(lambda: run.envs[0].resets == 1 and run.ui.states[0]['status'] == 'ready')
            self.assertEqual(run.ends, [])
            self.assertEqual(run.discards, [(0, 1, 1)])
            self.assertEqual(run.ui.states[0]['completed'], 0)
            self.assertEqual(run.ui.states[0]['successes'], 0)
            self.assertEqual(run.ui.total_transitions, 0)
            run.ui.handle_key(b'0')
            episodes = future.result(timeout=2)
            self.assertEqual(len(episodes[0][0]), 1)
            self.assertEqual(run.ends, [(0, 2, 1)])
            self.assertEqual(run.ui.states[0]['completed'], 1)

    def test_discard_during_first_plan_stops_auto_until_manual_start(self):
        run = Run(robots=1, mode='auto')
        def planning(observation):
            if observation['attempt'] == 1:
                run.ui.handle_key(b'0')
        run.sample_hook = planning
        with run.running() as future:
            wait_for(lambda: run.envs[0].resets == 1 and run.ui.states[0]['status'] == 'ready')
            self.assertEqual(run.ui.mode, 'manual')
            self.assertFalse(future.done())
            self.assertEqual(run.envs[0].starts, 1)
            self.assertEqual(run.envs[0].actions, [])
            self.assertEqual(run.plans, [(0, 1)])
            self.assertIn('discarded', run.ui.message)
            run.ui.handle_key(b'0')
            episodes = future.result(timeout=2)
            self.assertEqual(run.discards, [(0, 1, 0)])
            self.assertEqual(run.plans, [(0, 1), (0, 2)])
            self.assertEqual([attempt for attempt, _ in run.envs[0].actions], [2])
            np.testing.assert_array_equal(run.envs[0].actions[0][1], np.full(7, 20))
            self.assertEqual(len(episodes[0][0]), 1)
            self.assertEqual(run.envs[0].resets, 1)

    def test_human_attempt_and_handoff_count_are_cleared_before_manual_retry(self):
        for discard_step in (0, 1):
            with self.subTest(discard_after_handoff=bool(discard_step)):
                run = Run(robots=1, mode='auto')
                run.envs[0].length = lambda attempt: 10 if attempt == 1 else 1
                run.envs[0].source = lambda attempt, step: 'human' if attempt == 1 and step == 1 else 'policy'
                def transition(robot, step, record):
                    if run.envs[robot].starts == 1 and step == discard_step:
                        if discard_step: self.assertTrue(record['is_handoff'])
                        self.assertEqual(run.ui.total_transitions, 1)
                        run.ui.handle_key(b'0')
                run.transition_hook = transition
                with run.running() as future:
                    wait_for(lambda: run.envs[0].resets == 1 and run.ui.states[0]['status'] == 'ready')
                    self.assertEqual(run.ui.mode, 'manual')
                    self.assertFalse(future.done())
                    self.assertEqual(run.ui.total_transitions, 0)
                    self.assertEqual(run.envs[0].starts, 1)
                    run.ui.handle_key(b'0')
                    episodes = future.result(timeout=2)
                    self.assertEqual(run.discards, [(0, 1, discard_step + 1)])
                    self.assertEqual([attempt for attempt, _ in run.envs[0].actions],
                                     [1] * (discard_step + 1) + [2])
                    if discard_step:
                        np.testing.assert_array_equal(run.envs[0].actions[1][1], np.zeros(7))
                    np.testing.assert_array_equal(run.envs[0].actions[-1][1], np.full(7, 20))
                    self.assertEqual(run.plans, [(0, 1), (0, 2)])
                    self.assertEqual(run.ui.total_transitions, 1)
                    self.assertEqual(run.ui.states[0]['human'], 0)
                    self.assertEqual(run.ui.states[0]['completed'], 1)
                    self.assertEqual(len(episodes[0][0]), 1)
                    self.assertNotIn('is_handoff', episodes[0][0][0])

    def test_inflight_action_is_drained_without_dispatching_another_action(self):
        run = Run(robots=1)
        entered, release = threading.Event(), threading.Event()
        run.envs[0].length = lambda attempt: 10 if attempt == 1 else 1
        def step(env):
            if env.starts == 1:
                entered.set()
                if not release.wait(3): raise TimeoutError('test step was not released')
        run.envs[0].step_hook = step
        try:
            with run.running() as future:
                run.ui.handle_key(b'0')
                self.assertTrue(entered.wait(2))
                run.ui.handle_key(b'0')
                self.assertTrue(run.ui.discard_requested(0))
                release.set()
                wait_for(lambda: run.envs[0].resets == 1 and run.ui.states[0]['status'] == 'ready')
                self.assertEqual(len(run.envs[0].actions), 1)
                sent = [row for row in run.stream if row[:2] == (0, 1)]
                self.assertEqual(run.discards[0][2], len(sent))
                run.ui.handle_key(b'0')
                future.result(timeout=2)
                self.assertEqual(len(run.envs[0].actions), 2)
        finally:
            release.set()

    def test_late_discard_after_accepted_completion_is_ignored(self):
        run = Run(robots=1)
        with run.running() as future:
            run.ui.handle_key(b'0')
            future.result(timeout=2)
            for key in (b'0', b'0'):
                run.ui.handle_key(key)
                self.assertFalse(run.ui.discard_requested(0))
            self.assertEqual(run.ends, [(0, 1, 1)])
            self.assertEqual(run.discards, [])
            self.assertEqual(run.envs[0].discards, 0)
            self.assertEqual(run.envs[0].resets, 0)

    def test_discard_queued_with_start_never_reads_the_first_observation(self):
        run = Run(robots=1)
        run.ui.handle_key(b'0')
        run.ui.handle_key(b'0')
        with run.running() as future:
            wait_for(lambda: run.envs[0].resets == 1 and run.ui.states[0]['status'] == 'ready')
            self.assertEqual(run.envs[0].starts, 0)
            self.assertEqual(run.envs[0].actions, [])
            self.assertEqual(run.plans, [])
            self.assertEqual(run.discards, [(0, 0, 0)])
            run.ui.handle_key(b'0')
            future.result(timeout=2)
            self.assertEqual(run.ends, [(0, 1, 1)])

    def test_failed_reset_after_drain_blocks_only_that_robot_until_explicit_reset(self):
        run = Run()
        run.envs[1].length = lambda attempt: 10 if attempt == 1 else 1
        run.envs[1].reset_result = {'state': 'blocked', 'message': 'joint check failed'}
        run.transition_hook = lambda r, s, row: run.ui.handle_key(b'1') if r == 1 and run.envs[r].starts == 1 else None
        with run.running() as future:
            run.ui.handle_key(b'1')
            wait_for(lambda: run.ui.states[1]['status'] == 'blocked')
            run.ui.handle_key(b'1'); run.ui.handle_key(b'1')
            self.assertEqual(run.envs[1].starts, 1)
            self.assertEqual(run.envs[1].resets, 1)
            self.assertEqual(run.ui.states[1]['status'], 'blocked')
            self.assertEqual(run.ui.total_transitions, 0)
            run.ui.handle_key(b'0')
            wait_for(lambda: run.ui.states[0]['status'] == 'done')
            self.assertFalse(future.done())
            run.envs[1].reset_result = {'state': 'ready'}
            run.ui.handle_key(b't')
            wait_for(lambda: run.ui.states[1]['status'] == 'ready')
            run.ui.handle_key(b'1')
            future.result(timeout=2)
            self.assertEqual(run.envs[1].discards, 1)
            self.assertEqual(run.envs[1].resets, 2)
            self.assertEqual(run.ui.total_transitions, 2)

    def test_legacy_keys_ignore_ready_and_number_discard_survives_late_step(self):
        ui = Dashboard(2, 10)
        ui.ready(0, 0)
        for key in (b'd', b'D', b'f', b'F'):
            ui.handle_key(key)
        self.assertFalse(ui.discard_requested(0))
        self.assertFalse(ui.discard_requested(1))
        ui.handle_key(b'1')
        self.assertTrue(ui.wait_for_start(1, threading.Event()))
        ui.handle_key(b'1')
        ui.step(1, 1, True)
        self.assertEqual(ui.states[1]['status'], 'discarding')
        self.assertFalse(ui.episode_done(1, True))
        self.assertEqual(ui.states[1]['completed'], 0)
        self.assertEqual(ui.states[0]['status'], 'ready')

    def test_auto_discard_switches_to_manual_without_stopping_running_peer(self):
        for robot, key in ((0, b'0'), (1, b'1')):
            with self.subTest(robot=robot):
                ui = Dashboard(2, 10, mode='auto')
                ui.ready(0, 0)
                for r in (0, 1):
                    self.assertTrue(ui.wait_for_start(r, threading.Event()))
                    ui.step(r, 1, False)
                ui.handle_key(key)
                self.assertEqual(ui.mode, 'manual')
                self.assertTrue(ui.discard_requested(robot))
                peer = 1 - robot
                self.assertEqual(ui.states[peer]['status'], 'running')
                ui.step(peer, 2, False)
                self.assertTrue(ui.episode_done(peer, True))
                self.assertEqual(ui.states[peer]['completed'], 1)

    def test_rollback_preserves_prior_progress_and_other_robot_excluding_handoff(self):
        ui = Dashboard(2, 10)
        progress = [dict(completed=5, successes=3, last='success', transitions=20),
                    dict(completed=8, successes=4, last='failure', transitions=50)]
        ui.restore_progress(progress, 70)
        ui.ready(5, 7)
        ui.handle_key(b'0')
        self.assertTrue(ui.wait_for_start(0, threading.Event()))
        ui.step(0, 1, True)
        ui.step(0, 2, False, trainable=False)
        ui.step(0, 3, False)
        self.assertEqual(ui.total_transitions, 72)
        ui.handle_key(b'0')
        ui.discard_started(0)
        ui.discard_reset_done(0, {'state': 'ready'})
        self.assertEqual(ui.total_transitions, 70)
        for robot in (0, 1):
            for name, value in progress[robot].items():
                self.assertEqual(ui.states[robot][name], value)
        self.assertEqual(ui.states[0]['steps'], 0)
        self.assertEqual(ui.states[0]['human'], 0)
        self.assertFalse(ui.discard_requested(0))


if __name__ == '__main__':
    unittest.main()
