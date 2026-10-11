"""Learning-level message identities and episode validation, without networking."""
import json
from pathlib import Path

import numpy as np


def key(session, round_id, *parts):
    return '/'.join(map(str, (session, round_id) + parts))


def task_contract(flags, mirror_robot):
    views = []
    for robot in range(flags.num_robot):
        path = Path(__file__).resolve().parents[2] / f'configs/robots/robot-{robot}.json'
        config = json.loads(path.read_text())
        views.append({k: config[k] for k in ('side_camera_id', 'wrist_camera_id')})
    return {'num_robot': flags.num_robot, 'mirror_robot': mirror_robot,
            'replan_steps': flags.replan_steps, 'control_hz': flags.config_task.control_hz,
            'language_instruction': flags.config_task.language_instruction,
            'action_space': flags.config_task.action_space,
            'gripper_action_space': flags.config_task.gripper_action_space,
            'camera_views': views,
            'camera_convention': 'robot0-side-right-wrist-left_robot1-side-left-wrist-right' if mirror_robot == 1 else 'task-default'}


def receive_round(channel, session, round_id, version, num_robot):
    """Receive accepted episodes while draining discarded attempts in RAM.

    Accepted payloads stay owned until round persistence. Waiting for one robot
    also services discard boundaries from its peer, without a receiver thread.
    """
    result, attempts = [], [0] * num_robot
    accepted = set()

    def drain_discards():
        while True:
            message = channel.poll('episode_discard')
            if message is None:
                return
            boundary_key, boundary = message
            robot, attempt, length = (boundary.get(name) for name in ('robot', 'attempt', 'length'))
            if (boundary.get('version') != version
                    or type(robot) is not int or not 0 <= robot < num_robot
                    or type(attempt) is not int or attempt != attempts[robot]
                    or robot in accepted
                    or type(length) is not int or not 0 <= length <= 100000
                    or boundary_key != key(session, round_id, robot, attempt)):
                raise ValueError('invalid discarded attempt boundary/version')
            for step in range(length):
                transition_key = key(session, round_id, robot, attempt, step)
                # A small boundary may overtake image payloads. Complete receipt
                # precedes release; shared transport and the peer keep running.
                record = channel.receive('transition', transition_key)
                if record['version'] != version:
                    raise ValueError('mixed policy versions within a discarded attempt')
                channel.release('transition', transition_key)
            channel.send('discard_ack', boundary_key, boundary)
            attempts[robot] += 1

    for robot in range(num_robot):
        end = channel.receive('episode_end', key(session, round_id, robot), check=drain_discards)
        if (end['version'] != version or type(end['length']) is not int or not 0 < end['length'] <= 100000
                or type(end.get('attempt')) is not int or end['attempt'] != attempts[robot]):
            raise ValueError('invalid episode boundary/version')
        accepted.add(robot)
        records = []
        for step in range(end['length']):
            message = channel.receive('transition', key(session, round_id, robot, attempts[robot], step),
                                      check=drain_discards)
            if message['version'] != version:
                raise ValueError('mixed policy versions within a round')
            record = message['transition']
            if bool(record['dones']) != (step == end['length'] - 1):
                raise ValueError('missing or early terminal transition')
            if not np.isfinite(np.asarray(record['actions'])).all():
                raise ValueError('nonfinite executed action')
            records.append(record)
        result.append((records, bool(end['success'])))
    return result, attempts


def training_round(episodes):
    """Remove control-only handoff polls after validating the complete stream.

    Ordinary zero actions remain. If termination/reward arrived on the poll,
    attach it to the preceding retained action so replay still ends the episode.
    The original stream is untouched for transport receipt/release accounting.
    """
    result = []
    for records, success in episodes:
        kept = []
        for record in records:
            if record.get('is_handoff', False):
                if not kept:
                    raise ValueError('Handoff requires a preceding executed action')
                kept[-1]['rewards'] = kept[-1]['rewards'] + record['rewards']
                if record['dones']:
                    kept[-1].update(dones=True, masks=record['masks'])
            else:
                kept.append({k: v for k, v in record.items() if k != 'is_handoff'})
        result.append((kept, success))
    return result
