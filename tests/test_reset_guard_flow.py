"""Online start gates around fake robots; no JAX, cameras, or robot services."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
import threading
import unittest

import numpy as np

from expo_ft.env.reset_guard import EpisodeStartCancelled
from tests.test_robot_eval import Env, wait_for

ROOT = Path(__file__).resolve().parents[1]
collect_round = runpy.run_path(str(ROOT/'expo_ft/utils/robot_round.py'))['collect_round']
RolloutDashboard = runpy.run_path(str(ROOT/'expo_ft/utils/rollout_dashboard.py'))['RolloutDashboard']


class OnlineGuardTests(unittest.TestCase):
    def run_gate(self, mode, outcome):
        cancelled, peer_done = threading.Event(), threading.Event()
        ui = RolloutDashboard(2, 1, mode=mode)
        ui.ready(0, 0)
        class GuardedEnv(Env):
            checks = 0
            def start_episode(self):
                self.checks += 1
                if self.checks == 1:
                    raise EpisodeStartCancelled(dict(state=outcome))
                return super().start_episode()
        envs = [GuardedEnv(1), Env(1)]
        def reject(robot, result):
            ui.start_cancelled(robot, result)
            cancelled.set()
        def end(robot, steps, success):
            ui.episode_done(robot, success)
            if robot == 1: peer_done.set()
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(collect_round, envs, lambda _:np.zeros((1,7)), 1, 1000,
                reset_done=True, check_session=ui.check, on_start_cancel=reject,
                wait_for_start=lambda r, stopped: ui.wait_for_start(r, stopped, envs[r].reset_only),
                on_episode_end=end)
            try:
                if mode == 'manual': ui.handle_key(b' ')
                self.assertTrue(cancelled.wait(2))
                self.assertTrue(peer_done.wait(2))
                if mode == 'manual' or outcome == 'blocked':
                    self.assertFalse(envs[0].steps)
                    self.assertEqual(envs[0].checks, 1)
                    self.assertFalse(future.done())
                    self.assertEqual(ui.states[0]['completed'], 0)
                if outcome == 'blocked':
                    ui.handle_key(b'0'); self.assertEqual(ui.states[0]['status'], 'blocked')
                    ui.handle_key(b'r')
                    if mode == 'manual': wait_for(lambda: ui.states[0]['status']=='ready')
                if mode == 'manual': ui.handle_key(b'0')
                result = future.result(timeout=2)
                self.assertEqual([len(rows) for rows, _ in result], [1, 1])
                self.assertEqual(envs[0].checks, 2)
                self.assertEqual(envs[0].resets, int(outcome == 'blocked'))
                self.assertFalse(any(env.closed for env in envs))
            finally:
                ui.handle_key(b'q')

    def test_manual_recovery_requires_new_start_while_peer_finishes(self):
        self.run_gate('manual', 'recovered')

    def test_auto_recovery_rechecks_without_another_reset(self):
        self.run_gate('auto', 'recovered')

    def test_blocked_manual_requires_explicit_reset_and_new_start(self):
        self.run_gate('manual', 'blocked')

    def test_blocked_auto_allows_explicit_reset_without_retry_loop(self):
        self.run_gate('auto', 'blocked')

    def test_round_ready_does_not_erase_a_failed_reset(self):
        ui = RolloutDashboard(2, 1, mode='auto')
        ui.reset_done(0, dict(state='blocked'))
        ui.reset_done(1, dict(state='ready'))
        ui.ready(0, 0)
        self.assertEqual([s['status'] for s in ui.states], ['blocked', 'ready'])
        ui.handle_key(b' ')
        self.assertEqual([s['status'] for s in ui.states], ['blocked', 'starting'])

    def test_headless_blocked_robot_allows_peer_to_finish_before_round_error(self):
        class Blocked(Env):
            def start_episode(self): raise EpisodeStartCancelled(dict(state='blocked'))
        envs = [Blocked(1), Env(1)]
        with self.assertRaises(EpisodeStartCancelled):
            collect_round(envs, lambda _:np.zeros((1,7)), 1, 1000, reset_done=True)
        self.assertFalse(envs[0].steps)
        self.assertEqual(len(envs[1].steps), 1)


if __name__ == '__main__':
    unittest.main()
