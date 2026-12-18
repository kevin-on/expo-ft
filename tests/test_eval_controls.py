"""Receiver controls without a terminal, checkpoint files, GPU or robots."""
import json
import unittest
from unittest.mock import Mock, call, patch

from expo_ft.eval.server import EvalControls, EvalProcess, Session


class EvalControlsTest(unittest.TestCase):
    def setUp(self):
        self.session = Session(None, '.')
        self.controls = EvalControls(self.session, dict(robots=[0, 1], episodes=30))
        self.addCleanup(self.controls.close)

    def test_arm_disarm_and_save(self):
        c, s = self.controls, self.session
        self.assertFalse(c.command('save'))
        for action in ('arm', 'arm', 'disarm', 'disarm'):
            self.assertTrue(c.command(action))
            self.assertEqual(c.snapshot()['receive_armed'], action == 'arm')
        c.handle_key(b'R')
        self.assertTrue(s.offer('one', 5))
        self.assertFalse(c.command('arm'))
        self.assertFalse(c.command('begin', episodes=2))
        s.cancel('one', 'Cancelled')
        s.payload = object()
        c.handle_key(b'r')
        self.assertFalse(c.command('begin', episodes=2))
        self.assertTrue(s.receive_armed)
        with patch('expo_ft.eval.server.save', return_value='saved.bin') as save:
            c.handle_key(b'S')
            c.writer.join()
            save.assert_called_once_with(s.payload, s.root)
        self.assertFalse(s.receive_armed)
        self.assertEqual(c.snapshot()['saved_path'], 'saved.bin')
        writer = c.writer
        c.handle_key(b'S')
        c.handle_key(b'E')
        self.assertIs(c.writer, writer)
        self.assertTrue(c.snapshot()['prompting'])

    def test_saved_is_available_before_writer_thread_exits(self):
        c, s = self.controls, self.session
        s.payload, s.saved = object(), 'Saved'
        c.writer = Mock()
        c.writer.is_alive.return_value = True
        c.handle_key(b'E')
        self.assertTrue(c.snapshot()['prompting'])

    @patch('expo_ft.eval.server.EvalProcess')
    def test_prompt_and_launch(self, launch):
        c, s = self.controls, self.session
        s.payload, s.saved = object(), 'Saved'
        s.meta = dict(training_run_id='run', checkpoint_path='step', kind='sft', files={'config': 'data'})
        launch.return_value.poll.side_effect = [False, True]
        launch.return_value.status = dict(phase='Loading model')
        c.handle_key(b'e')
        self.assertTrue(c.snapshot()['prompting'])
        self.assertFalse(c.command('begin', episodes=3))
        self.assertFalse(c.command('arm'))
        c.handle_key(b'\x1b')
        self.assertFalse(c.snapshot()['prompting'])
        for key in b'E0\r':
            c.handle_key(bytes([key]))
        launch.assert_not_called()
        self.assertEqual(s.notice, 'Enter a positive episode count')
        for key in b'\x7f12\r':
            c.handle_key(bytes([key]))
        self.assertTrue(c.snapshot()['launching'])
        self.assertFalse(c.command('begin', episodes=3))
        c.launch.result(timeout=2)
        c.poll()
        launch.assert_called_once_with(s, dict(robots=[0, 1], episodes=12))
        state = json.loads(json.dumps(c.snapshot()))
        self.assertNotIn('files', state['meta'])
        self.assertEqual(state['episodes'], 12)
        self.assertEqual(state['worker']['phase'], 'Loading model')
        self.assertTrue(c.handle_key(b'q'))
        launch.return_value.command.assert_called_once_with('stop')
        c.poll()
        self.assertIsNone(c.snapshot()['worker'])
        self.assertFalse(c.handle_key(b'q'))

    @patch('expo_ft.eval.server.EvalProcess', side_effect=RuntimeError('launch failed'))
    def test_failed_begin_allows_retry_with_previous_target(self, launch):
        c, s = self.controls, self.session
        s.payload, s.saved = object(), 'Saved'
        self.assertTrue(c.command('begin', episodes=7))
        c.launch.exception(timeout=2)
        c.poll()
        self.assertEqual(c.snapshot()['notice'], 'launch failed')
        self.assertFalse(c.snapshot()['launching'])
        c.handle_key(b'E')
        c.handle_key(b'\r')
        c.launch.exception(timeout=2)
        c.poll()
        self.assertEqual(launch.call_args_list, [call(s, dict(robots=[0, 1], episodes=7))] * 2)

    def test_robot_keys_and_semantic_commands(self):
        c = self.controls
        c.worker = Mock(status=dict(robots={'0': dict(status='ready', episodes=1),
                                            '1': dict(status='blocked', episodes=0)}))
        for key in (b' ', b'0', b'1', b't', b'D', b'f'):
            c.handle_key(key)
        self.assertEqual(c.worker.command.call_args_list, [
            call('start', robots=[0, 1]), call('start', robots=[0]), call('start', robots=[1]),
            call('reset', robot=1), call('discard', robot=0), call('discard', robot=1)])
        self.assertTrue(c.command('discard', robot=1))
        c.worker.command.assert_called_with('discard', robot=1)
        self.assertFalse(c.command('arm'))
        self.assertTrue(c.command('stop'))
        c.worker.command.assert_called_with('stop')

    def test_invalid_command_never_defaults_to_another_robot(self):
        c = self.controls
        c.options['robots'] = [1]
        c.worker = Mock(status=dict(robots={'1': dict(status='ready', episodes=0)}))
        for action, args in [('start', {}), ('start_all', dict(robot=1)), ('reset', dict(robot=2)),
                             ('discard', dict(robot=True)), ('stop', dict(episodes=2)), ('unknown', {})]:
            with self.subTest(action=action), self.assertRaises(ValueError):
                c.command(action, **args)
        for episodes in (None, True, 0, -1, 1.5, '3'):
            with self.assertRaises(ValueError):
                c.command('begin', episodes=episodes)
        self.assertFalse(c.command('start', robot=0))
        c.worker.command.assert_not_called()

    def test_snapshot_is_independent(self):
        c = self.controls
        c.worker = Mock(status={'robots': {'0': {'status': 'ready'}}})
        state = c.snapshot()
        state['selected_robots'].clear()
        state['worker']['robots']['0']['status'] = 'blocked'
        self.assertEqual(c.options['robots'], [0, 1])
        self.assertEqual(c.worker.status['robots']['0']['status'], 'ready')

    @patch('expo_ft.eval.server.send_packet')
    def test_submission_reports_worker_exit_or_broken_pipe(self, send):
        c = self.controls
        worker = object.__new__(EvalProcess)
        worker.process, worker.sock = Mock(), Mock()
        c.worker = worker
        try:
            worker.process.poll.return_value = 1
            self.assertFalse(c.command('start', 0))
            send.assert_not_called()
            worker.process.poll.return_value = None
            send.side_effect = BrokenPipeError
            self.assertFalse(c.command('start', 0))
            send.side_effect = None
            self.assertTrue(c.command('start', 0))
        finally:
            c.worker = None

    def test_cli_stop_retries_after_worker_queue_drains(self):
        c = self.controls
        c.worker = Mock()
        c.worker.poll.side_effect = [False, False, True]
        c.worker.command.side_effect = [False, True]
        c.handle_key(b'q')
        self.assertFalse(c.command('start', robot=0))
        c.poll()
        c.poll()
        self.assertEqual(c.worker.command.call_args_list, [call('stop'), call('stop')])
        c.poll()
