"""Discard/retry wire lifecycle with the real in-process mailbox; no GPU or devices."""
from concurrent.futures import ThreadPoolExecutor
import runpy
from types import SimpleNamespace as NS
import unittest

from test_split_reset_overlap_isolated import ROOT, load_definitions


namespace = dict(np=NS(asarray=lambda value: value, isfinite=lambda value: NS(all=lambda: True)))
load_definitions('expo_ft/distributed/protocol.py', ['key', 'receive_round'], namespace)
key, receive_round = namespace['key'], namespace['receive_round']
LocalSession = runpy.run_path(str(ROOT / 'expo_ft/distributed/local.py'))['LocalSession']


class AttemptProtocolTests(unittest.TestCase):
    def test_peer_can_discard_twice_and_finish_before_first_robot_starts(self):
        session = LocalSession(2)
        inference, learner = session.endpoint(0), session.endpoint(1)
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(receive_round, learner, 's', 0, 7, 2)
            try:
                for attempt, length in ((0, 2), (1, 0)):
                    boundary_key = key('s', 0, 1, attempt)
                    boundary = dict(version=7, robot=1, attempt=attempt, length=length)
                    inference.send('episode_discard', boundary_key, boundary)
                    if length:
                        with self.assertRaises(TimeoutError):
                            inference.receive('discard_ack', boundary_key, timeout=.03)
                    for step in reversed(range(length)):
                        inference.send('transition', key('s', 0, 1, attempt, step),
                                       dict(version=7, transition={'discarded': True}))
                    self.assertEqual(inference.receive('discard_ack', boundary_key), boundary)
                    inference.release('discard_ack', boundary_key)
                    self.assertFalse(pending.done())
                    self.assertEqual(session.messages, [{}, {}])
                for robot, attempt in ((1, 2), (0, 0)):
                    inference.send('episode_end', key('s', 0, robot),
                                   dict(version=7, attempt=attempt, length=1, success=True))
                    inference.send('transition', key('s', 0, robot, attempt, 0),
                                   dict(version=7, transition=dict(actions=[robot], dones=True)))
                episodes, attempts = pending.result(timeout=1)
            finally:
                session.abort(None)
        self.assertEqual(attempts, [0, 2])
        self.assertEqual([rows[0]['actions'] for rows, _ in episodes], [[0], [1]])
        # Accepted data remains owned until the learner persists both episodes.
        self.assertEqual(len(session.messages[1]), 4)
        self.assertTrue(all(topic in ('transition', 'episode_end') for topic, _ in session.messages[1]))

    def test_bad_discard_identity_or_sequence_is_rejected(self):
        good = dict(version=7, robot=0, attempt=0, length=0)
        for changes in ({'version': 8}, {'robot': 2}, {'robot': True}, {'attempt': 1},
                        {'attempt': False}, {'length': -1}, {'length': True}, {'length': 100001}):
            with self.subTest(changes=changes):
                session = LocalSession(.1)
                inference, learner = session.endpoint(0), session.endpoint(1)
                inference.send('episode_discard', key('s', 0, 0, 0), dict(good, **changes))
                with self.assertRaisesRegex(ValueError, 'discarded attempt'):
                    receive_round(learner, 's', 0, 7, 1)
                self.assertFalse(session.messages[0])
        session = LocalSession(.1)
        session.endpoint(0).send('episode_discard', key('other-session', 0, 0, 0), good)
        with self.assertRaisesRegex(ValueError, 'discarded attempt'):
            receive_round(session.endpoint(1), 's', 0, 7, 1)

    def test_missing_discard_payload_never_acknowledges_or_completes_round(self):
        session = LocalSession(.03)
        inference, learner = session.endpoint(0), session.endpoint(1)
        inference.send('episode_discard', key('s', 0, 0, 0),
                       dict(version=7, robot=0, attempt=0, length=1))
        with self.assertRaises(TimeoutError):
            receive_round(learner, 's', 0, 7, 1)
        self.assertFalse(session.messages[0])

    def test_retry_must_follow_discard_ack_sequence(self):
        session = LocalSession(.1)
        inference, learner = session.endpoint(0), session.endpoint(1)
        inference.send('episode_end', key('s', 0, 0),
                       dict(version=7, attempt=1, length=1, success=True))
        with self.assertRaisesRegex(ValueError, 'boundary/version'):
            receive_round(learner, 's', 0, 7, 1)


if __name__ == '__main__':
    unittest.main()
