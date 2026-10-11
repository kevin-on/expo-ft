"""Fresh joint-home verification. Call only from authorized deferred RPCs."""
import logging

import numpy as np

from expo_ft.env.reset_guard import EpisodeStartCancelled


def verify_joint_home(env, *, retry=True):
    """Check live joints; one joint-only retry on a measured pose mismatch.

    Invalid/missing telemetry never authorizes motion. This deliberately does
    not call env.reset(), its task hook, a gripper command, or a camera reader.
    """
    result = dict(state='blocked', tolerance_rad=env.reset_joint_tolerance_rad,
                  max_error_rad=None, target_rad=None, actual_rad=None, retried=False)
    try:
        if env.reset_random:
            raise ValueError('Deferred joint-home guard requires reset_random=False')
        target = np.asarray(env.reset_joints, dtype=np.float64)
        if target.shape != (7,) or not np.isfinite(target).all():
            raise ValueError('Reset target must contain seven finite joints')
        result['target_rad'] = target.tolist()
        for attempt in range(2 if retry else 1):
            actual = np.asarray(env._robot.get_joint_positions(), dtype=np.float64)
            if actual.shape != (7,) or not np.isfinite(actual).all():
                raise ValueError('Fresh telemetry must contain seven finite joints')
            error = float(np.max(np.abs(actual - target)))
            result.update(actual_rad=actual.tolist(), max_error_rad=error)
            if error <= env.reset_joint_tolerance_rad:
                result['state'] = 'recovered' if attempt else 'ready'
                break
            if attempt == 0 and retry:
                result['retried'] = True
                env._robot.update_joints(target, velocity=False, blocking=True)
                if env.camera_buffer.get('enabled', False):
                    # The existing producer must publish a frame after homing.
                    import time
                    env.camera_reader.require_fresh(time.time_ns() / 1e6)
        else:
            result['message'] = f'joint error {error:.4f} rad exceeds {env.reset_joint_tolerance_rad:.4f} rad; explicit reset required'
    except Exception as exc:
        result['message'] = str(exc)
    logging.getLogger(__name__).log(
        logging.INFO if result['state'] == 'ready' else logging.WARNING,
        'RESET_GUARD %s', result)
    return result


def reset_for_episode(env):
    if not hasattr(env, 'reset_joint_tolerance_rad'):
        env.reset(return_observation=False)
        return dict(state='ready')
    env._deferred_reset_guard = True
    env._reset_guard_result = None  # An explicit reset is the only unblock path.
    try:
        env.reset(return_observation=False)
    except EpisodeStartCancelled as exc:
        result = exc.result  # Bounds-drop home failed before pose/gripper motion.
    else:
        result = verify_joint_home(env)
    env._reset_guard_result = result
    return result


def check_episode_start(env):
    if not hasattr(env, 'reset_joint_tolerance_rad'):
        return dict(state='ready')
    previous = getattr(env, '_reset_guard_result', None)
    if previous is not None and previous['state'] == 'blocked':
        return previous
    # A just-recovered start gets one verification, not another automatic home.
    # Otherwise auto/headless mode could repeat recovered -> drift indefinitely.
    result = verify_joint_home(env, retry=previous is None or previous['state'] != 'recovered')
    env._reset_guard_result = result
    return result
