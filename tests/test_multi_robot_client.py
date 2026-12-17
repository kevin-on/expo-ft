"""Model/physical frame and RPC behavior, using fake hardware and real sockets."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from websockets.sync.client import connect
from openpi_client import msgpack_numpy

from client import run_client
from client.real_utils.model_frame import ModelFrame
from expo_ft.env.contract import EpisodeStartCancelled, IMAGE_KEYS, MODEL_KEYS, TASK_KEYS, environment_request, expected_camera_views
from expo_ft.env.env_client import EnvClient, EnvClientWrapper


MIRRORED = {'mirror_images': {'side': True, 'wrist': True}, 'mirror_robot_coordinates': True}


def observation():
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    return dict.fromkeys(IMAGE_KEYS, image) | {
        'cartesian_position': np.arange(6, dtype=float), 'gripper_position': np.array([0.4]),
        'camera_intrinsics': {'physical': 'calibration'}, 'prompt': 'pick',
    }


class FakeEnv:
    instances = []

    def __init__(self, **kwargs):
        self.actions = []
        self.close_calls = 0
        self.resets = 0
        self.observations = 0
        self.info_calls = 0
        self.kwargs = kwargs
        self.instances.append(self)

    def reset(self, *, return_observation=True):
        self.resets += 1
        return self.get_observation() if return_observation else None

    def reset_for_episode(self):
        self.reset(return_observation=False)
        return {"state": "ready"}

    def start_episode(self):
        return {"state": "ready"}, self.get_observation()

    def get_observation(self):
        self.observations += 1
        return observation()

    def get_info_for_step(self):
        self.info_calls += 1
        return False, False, 0.0, 1.0

    def close(self):
        self.close_calls += 1

    def step(self, action):
        self.actions.append(action.copy())
        clipped = action.copy()
        clipped[1] = 0.0
        return {'executed_action': clipped}


@pytest.fixture
def workstation(monkeypatch):
    from configs.task import pick
    from client.real_utils.config import apply_robot_config

    gpu_task = pick.get_config()
    gpu_task.env = FakeEnv
    task = apply_robot_config(gpu_task, Path(__file__).parents[1] / 'configs/robots/robot-1.json')
    FakeEnv.instances = []
    monkeypatch.setattr(run_client, '_task_config', task)
    monkeypatch.setattr(run_client, 'load_task_config', lambda *args: task)
    monkeypatch.setattr(run_client, 'check_cameras', lambda kwargs: None)
    monkeypatch.setattr(run_client, '_env_storage', {})
    monkeypatch.setattr(run_client, '_spacemouse_policy', SimpleNamespace(
        forward=lambda *args, **kwargs: (np.zeros(7), {})))
    return environment_request(gpu_task, 1, expected_camera_views([0, 1]), env_usage='train', video_dir='')


@contextmanager
def serve_workstation(request, *, timeout=2):
    wrapper = EnvClientWrapper(request, host='127.0.0.1', port=0,
                               lazy=True, timeout=timeout)
    port = wrapper.client._server.socket.getsockname()[1]

    async def run():
        await run_client._run_client('127.0.0.1', port, 'task.py', 30, 'robot.json')

    thread = threading.Thread(target=lambda: asyncio.run(run()), daemon=True)
    thread.start()
    try:
        yield wrapper
    finally:
        wrapper.close()
        thread.join(2)
        assert not thread.is_alive()


def test_policy_observation_and_clipped_action_in_model_frame(workstation):
    with serve_workstation(workstation) as env:
        obs = env.reset()
        assert set(obs) == set(MODEL_KEYS) | {'prompt'}
        np.testing.assert_array_equal(obs[IMAGE_KEYS[0]], observation()[IMAGE_KEYS[0]][:, ::-1])
        np.testing.assert_array_equal(obs['cartesian_position'], [0, -1, 2, -3, 4, -5])
        np.testing.assert_array_equal(env.get_observation()['cartesian_position'], obs['cartesian_position'])
        assert env.get_info_for_step() == (False, False, 0.0, 1.0)
        action = np.arange(7, dtype=float) / 10
        executed, kind = env.step(action)
        physical = action * [1, -1, 1, -1, 1, -1, 1]
        np.testing.assert_allclose(FakeEnv.instances[0].actions[0], physical)
        expected = action.copy()
        expected[1] = 0
        np.testing.assert_allclose(executed, expected)
        assert kind == 'policy'


def test_human_action_stays_physical_and_replay_returns_model_frame(workstation, monkeypatch):
    physical = np.arange(7, dtype=float) / 10
    monkeypatch.setattr(run_client, '_get_human_override_action', lambda _, **kwargs: (physical, True))
    with serve_workstation(workstation) as env:
        env.reset()
        executed, kind = env.step(np.zeros(7))
        np.testing.assert_array_equal(FakeEnv.instances[0].actions[0], physical)
        expected = physical * [1, -1, 1, -1, 1, -1, 1]
        expected[1] = 0
        np.testing.assert_allclose(executed, expected)
        assert kind == 'human'


def test_invalid_action_is_not_executed_or_double_transformed(workstation):
    with serve_workstation(workstation) as env:
        env.reset()
        executed, _ = env.step(-np.ones(7))
        np.testing.assert_array_equal(executed, -np.ones(7))
        assert not FakeEnv.instances[0].actions


@pytest.mark.parametrize('bad_request', ['control_hz', 'bounds', 'reset_joints', 'camera_kwargs', 'record_fps', 'missing_task'])
def test_task_mismatch_rejects_before_hardware(workstation, bad_request):
    if bad_request == 'missing_task':
        del workstation['expected_task_settings']
    else:
        workstation['expected_task_settings'][bad_request] = 'mismatched'
    with serve_workstation(workstation) as env:
        with pytest.raises(RuntimeError):
            env.reset()
        assert not FakeEnv.instances


@pytest.mark.parametrize('actual_id, expected_id', [(1, 0), (0, 1)])
def test_swapped_robot_profiles_rejected_before_hardware(workstation, actual_id, expected_id):
    run_client._task_config.robot_id = actual_id
    workstation['expected_robot_id'] = expected_id
    with serve_workstation(workstation) as env:
        with pytest.raises(RuntimeError, match=f'Robot ID mismatch: expected {expected_id}, got {actual_id}'):
            env.reset()
        assert not FakeEnv.instances


def test_single_robot_training_accepts_robot1(workstation):
    with serve_workstation(workstation) as env:
        env.reset()
        assert FakeEnv.instances[0].kwargs["robot_id"] == 1
        assert len(FakeEnv.instances) == 1


@pytest.mark.parametrize("expected_id", [None, "missing"])
def test_missing_robot_identity_rejected_before_hardware(workstation, monkeypatch, expected_id):
    if expected_id == "missing":
        del workstation["expected_robot_id"]
    else:
        workstation["expected_robot_id"] = expected_id
    monkeypatch.setattr(run_client, "check_cameras", lambda _: pytest.fail("device probe before identity"))
    with serve_workstation(workstation) as env, pytest.raises(RuntimeError):
        env.reset()
    assert not FakeEnv.instances


@pytest.mark.parametrize("change", [{"side_camera_id": "29838012_right"}, {"wrist_camera_id": "123_right"}, None])
def test_wrong_or_missing_camera_contract_precedes_devices(workstation, monkeypatch, change):
    if change:
        workstation["expected_camera_views"]["1"].update(change)
    else:
        del workstation["expected_camera_views"]
    monkeypatch.setattr(run_client, "check_cameras", lambda _: pytest.fail("device probe before contract"))
    with serve_workstation(workstation) as env, pytest.raises(RuntimeError, match="camera mismatch"):
        env.reset()
    assert not FakeEnv.instances


@pytest.mark.parametrize("usage,enabled", [("eval", True), ("train", False)])
def test_no_intervention_needs_no_mouse(workstation, monkeypatch, usage, enabled):
    run_client._task_config.enable_spacemouse = enabled
    monkeypatch.setattr(run_client, "_spacemouse", lambda _: pytest.fail("unexpected mouse access"))
    with serve_workstation(dict(workstation, env_usage=usage)) as env:
        env.reset()
        assert env.step(np.zeros(7))[1] == "policy"


def test_required_mouse_failure_precedes_robot_setup(workstation, monkeypatch):
    def missing(task):
        raise ValueError("SpaceMouse HID path not found")
    monkeypatch.setattr(run_client, "_spacemouse", missing)
    with serve_workstation(workstation) as env, pytest.raises(RuntimeError, match="HID path"):
        env.reset()
    assert not FakeEnv.instances


@pytest.mark.parametrize("first_read", [True, False])
def test_mouse_read_error_aborts_without_sending_an_action(workstation, monkeypatch, first_read):
    from client.real_utils import spacemouse

    state = SimpleNamespace(t=1, x=.25, y=0, z=0, roll=0, pitch=0, yaw=0, buttons=[0, 0])
    device = Mock()
    device.read.side_effect = ([] if first_read else [state]) + [OSError("HID read failed")]
    run_client._task_config.spacemouse_device_path = "/dev/hidraw4"
    monkeypatch.setattr(run_client, "_spacemouse_policy", None)
    monkeypatch.setattr(spacemouse, "open_spacemouse", lambda *args: device)
    with serve_workstation(workstation) as env:
        if first_read:
            with pytest.raises(RuntimeError, match="HID read failed"):
                env.reset()
            assert not FakeEnv.instances
        else:
            env.reset()
            run_client._spacemouse_policy.spacemouse.thread.join(1)
            with pytest.raises(RuntimeError, match="HID read failed"):
                env.step(np.ones(7))
            assert not FakeEnv.instances[0].actions


@pytest.mark.parametrize("reply_id", [0, None])
def test_unconfirmed_robot_id_stops_before_reset(workstation, reply_id):
    env = EnvClientWrapper(workstation, host="127.0.0.1", port=0, lazy=True, timeout=2)
    port = env.client._server.socket.getsockname()[1]
    with connect(f"ws://127.0.0.1:{port}", close_timeout=0.1) as ws, ThreadPoolExecutor(1) as pool:
        pending = pool.submit(env.reset)
        assert msgpack_numpy.unpackb(ws.recv(timeout=2))["expected_robot_id"] == 1
        ws.send(msgpack_numpy.Packer().pack(dict(status="success", robot_id=reply_id,
                                               env_id="wrong", task_description="pick")))
        with pytest.raises(ValueError, match="Unexpected robot ID"):
            pending.result(timeout=2)
        assert env.client._server is None


def test_legacy_request_rejected_before_hardware(workstation):
    with serve_workstation({'env_usage': 'train'}) as env:
        with pytest.raises(RuntimeError, match="expected_task_settings"):
            env.reset()
    assert not FakeEnv.instances


def test_model_frame_requires_explicit_booleans():
    with pytest.raises(ValueError, match='explicitly'):
        ModelFrame({})
    with pytest.raises(ValueError, match='booleans'):
        ModelFrame(dict(MIRRORED, mirror_robot_coordinates=1))
    frame = ModelFrame(MIRRORED)
    action = np.arange(7, dtype=float)
    np.testing.assert_array_equal(frame.action(frame.action(action)), action)


def test_robot_profiles_only_override_hardware(tmp_path):
    config = Path(__file__).parents[1] / 'configs/task/pick.py'
    profile = Path(__file__).parents[1] / 'configs/robots/robot-1.json'
    task = run_client.load_task_config(str(config), str(profile))
    assert task.robot_id == 1
    assert task.robot_server_port == 4243
    assert isinstance(task.bounds, np.ndarray)
    assert task.model_frame.mirror_robot_coordinates is True
    bad = tmp_path / 'robot.json'
    for key in (*TASK_KEYS, 'bounds', 'reset_joints', 'robot_workspaces', 'camera_kwargs', 'record_fps', 'record_resolution'):
        bad.write_text(json.dumps({key: 'override'}))
        with pytest.raises(ValueError, match='hardware'):
            run_client.load_task_config(str(config), str(bad))


@pytest.mark.parametrize('motion', [False, True])
def test_human_takeover_includes_gripper_events(monkeypatch, motion):
    action = np.array([0.1 if motion else 0, 0, 0, 0, 0, 0, 1.0])
    for info in ({'button_pressed': True}, {'gripper_changed': True}):
        policy = SimpleNamespace(forward=lambda *args, **kwargs: (action, info))
        monkeypatch.setattr(run_client, '_spacemouse_policy', policy)
        returned, human = run_client._get_human_override_action()
        assert human
        np.testing.assert_array_equal(returned, action)


def test_close_unblocks_accept_without_reopening():
    env = EnvClientWrapper({}, host='127.0.0.1', port=0, lazy=True, timeout=60)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(env.reset)
        env.close()
        with pytest.raises(RuntimeError, match='closed'):
            pending.result(timeout=2)
    assert env.client._server is None
    with pytest.raises(RuntimeError, match='closed'):
        env.reset()


def test_close_unblocks_receive():
    env = EnvClientWrapper({}, host='127.0.0.1', port=0, lazy=True, timeout=60)
    port = env.client._server.socket.getsockname()[1]
    with connect(f'ws://127.0.0.1:{port}', close_timeout=0.1) as ws, ThreadPoolExecutor(1) as pool:
        pending = pool.submit(env.reset)
        assert msgpack_numpy.unpackb(ws.recv(timeout=2))['operation'] == 'create_env'
        env.close()
        with pytest.raises(RuntimeError):
            pending.result(timeout=2)
    assert env.client._server is None


def test_close_unadopted_connection():
    env = EnvClientWrapper({}, host='127.0.0.1', port=0, lazy=True)
    port = env.client._server.socket.getsockname()[1]
    with connect(f'ws://127.0.0.1:{port}', close_timeout=0.1) as ws:
        with env.client._cond:
            assert env.client._cond.wait_for(lambda: env.client._pending is not None, timeout=2)
        env.close()
        with pytest.raises(Exception):
            ws.recv(timeout=2)
    assert env.client._pending is None


def test_constructor_timeout_releases_listener():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    with pytest.raises(RuntimeError, match='Timed out'):
        EnvClientWrapper({}, host='127.0.0.1', port=port, timeout=0.05)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))


def test_failed_action_does_not_reconnect_or_recreate(workstation, monkeypatch):
    def fail(self, action):
        self.actions.append(action.copy())
        raise RuntimeError('robot failed after accepting action')
    monkeypatch.setattr(FakeEnv, 'step', fail)
    with serve_workstation(workstation) as env:
        env.reset()
        with pytest.raises(RuntimeError, match='robot failed'):
            env.step(np.zeros(7))
        assert len(FakeEnv.instances) == 1
        assert len(FakeEnv.instances[0].actions) == 1
        assert env.client._server is None


def test_droid_forwards_supported_hardware_kwargs_without_loading_sdk():
    import ast
    path = Path(__file__).parents[1] / 'client/envs/droid_env.py'
    definition = next(node for node in ast.parse(path.read_text()).body
                      if isinstance(node, ast.ClassDef) and node.name == 'DroidEnv')

    class RobotEnv:
        def __init__(self, **kwargs):
            self.received = kwargs
            self.camera_close_calls = 0
            self.camera_reader = SimpleNamespace(set_trajectory_mode=lambda: None,
                                                 disable_cameras=self.close_cameras)

        def close_cameras(self):
            self.camera_close_calls += 1

    namespace = {'RobotEnv': RobotEnv, 'np': np}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), 'exec'), namespace)
    hardware = dict(robot_server_ip='172.16.0.1', robot_server_port=4243,
                    camera_serials=['a', 'b'], wrist_camera_serial='b',
                    camera_kwargs={'hand_camera': {'left_only': False}})
    env = namespace['DroidEnv'](**hardware, side_camera_id='a_right', wrist_camera_id='b_left',
                                  model_frame=MIRRORED)
    for key, value in hardware.items():
        assert env.received[key] == value
    assert 'model_frame' not in env.received
    assert env.received['camera_views'] == {'a': ['right'], 'b': ['left']}
    assert callable(env.received['image_processor'])
    env.close()
    env.close()
    assert env.camera_close_calls == 1


def test_spacemouse_gripper_release(monkeypatch):
    from client.real_utils import spacemouse
    state = SimpleNamespace(t=1, x=0, y=0, z=0, roll=0, pitch=0, yaw=0, buttons=[1, 0])
    monkeypatch.setattr(spacemouse, "open_spacemouse", lambda *args: SimpleNamespace(read=lambda: state))
    monkeypatch.setattr(spacemouse.SpaceMouseExpert, '_read_spacemouse', lambda _: None)
    policy = spacemouse.SpaceMousePolicy()
    pressed, info = policy.forward(None, include_info=True)
    assert info['button_pressed'] and pressed[6] == 1
    state.t, state.buttons = 2, [0, 0]
    policy.spacemouse._read_once()
    released, info = policy.forward(None, include_info=True)
    assert info['gripper_changed'] and released[6] == -1
    assert not policy.forward(None, include_info=True)[1]['gripper_changed']


def test_profile_loaded_once_and_workstation_does_not_redial(workstation, monkeypatch, caplog):
    caplog.set_level('INFO', logger='client.run_client')
    task = run_client._task_config
    task.model_frame = MIRRORED
    loads = []

    def load(task_path, robot_path):
        loads.append((task_path, robot_path))
        return task

    monkeypatch.setattr(run_client, 'load_task_config', load)
    env = EnvClientWrapper(workstation, host='127.0.0.1', port=0,
                           lazy=True, timeout=2)
    port = env.client._server.socket.getsockname()[1]
    thread = threading.Thread(target=lambda: asyncio.run(run_client._run_client(
        '127.0.0.1', port, 'task.py', 30, 'robot.json')), daemon=True)
    thread.start()
    try:
        env.reset()
        env.reset()
        assert loads == [('task.py', 'robot.json')]
        assert 'launch_controller' not in FakeEnv.instances[0].kwargs
        assert 'robot_profile=robot.json task=task.py' in caplog.text
        assert 'mirror_robot_coordinates' in caplog.text
        assert 'control_hz' in caplog.text
    finally:
        env.close()
        thread.join(2)
    assert not thread.is_alive()


def test_close_timeout_is_short(monkeypatch):
    from expo_ft.env import env_client
    serve = env_client.websockets.sync.server.serve
    timeouts = []

    def checked_serve(*args, **kwargs):
        timeouts.append(kwargs['close_timeout'])
        return serve(*args, **kwargs)

    monkeypatch.setattr(env_client.websockets.sync.server, 'serve', checked_serve)
    client = EnvClient('127.0.0.1', 0)
    client._ensure_server()
    client.close()
    assert timeouts == [1]


def test_close_releases_all_resources_when_connection_close_fails():
    client = EnvClient()
    closed = []
    stopped = []

    def connection(name):
        def close():
            closed.append(name)
            raise RuntimeError('close failed')
        return SimpleNamespace(socket=SimpleNamespace(shutdown=lambda _: None), close=close)

    active_done, pending_done = threading.Event(), threading.Event()
    client._conn, client._active_done = connection('active'), active_done
    client._pending = connection('pending'), pending_done
    client._server = SimpleNamespace(shutdown=lambda: stopped.append(True))
    client.close()
    assert closed == ['active', 'pending']
    assert active_done.is_set() and pending_done.is_set()
    assert stopped == [True]
    assert client._conn is client._pending is client._server is None


@pytest.mark.parametrize('close_fails', [False, True])
def test_disconnect_closes_every_profile_environment(workstation, monkeypatch, close_fails):
    if close_fails:
        def close(self):
            self.close_calls += 1
            raise RuntimeError('hardware close failed')
        monkeypatch.setattr(FakeEnv, 'close', close)
    with serve_workstation(workstation) as env:
        env.reset()
        env.client.create_env(workstation)
        assert len(FakeEnv.instances) == 2
    assert not run_client._env_storage
    assert all(instance.close_calls == 1 for instance in FakeEnv.instances)


@pytest.mark.parametrize('mirrored', [False, True])
def test_profile_gripper_takeover_is_independent_of_mirroring(workstation, monkeypatch, mirrored):
    run_client._task_config.model_frame = {
        'mirror_images': {'side': mirrored, 'wrist': mirrored},
        'mirror_robot_coordinates': mirrored,
    }
    physical = np.array([0, 0, 0, 0, 0, 0, 1.0])
    monkeypatch.setattr(run_client, '_spacemouse_policy', SimpleNamespace(
        forward=lambda *args, **kwargs: (physical, {'button_pressed': True})))
    with serve_workstation(workstation) as env:
        env.reset()
        executed, kind = env.step(np.zeros(7))
        assert kind == 'human'
        np.testing.assert_array_equal(FakeEnv.instances[0].actions[0], physical)
        np.testing.assert_array_equal(executed, physical)


@pytest.mark.parametrize('idle_gripper', [-1.0, 1.0])
def test_idle_gripper_value_does_not_trigger_takeover(monkeypatch, idle_gripper):
    action = np.array([0, 0, 0, 0, 0, 0, idle_gripper])
    monkeypatch.setattr(run_client, '_spacemouse_policy', SimpleNamespace(
        forward=lambda *args, **kwargs: (action, {'button_pressed': False, 'gripper_changed': False})))
    assert run_client._get_human_override_action() == (None, False)


def test_cancelling_profile_session_closes_environment(workstation):
    env = EnvClientWrapper(workstation, host='127.0.0.1', port=0,
                           lazy=True, timeout=2)
    port = env.client._server.socket.getsockname()[1]

    async def run():
        session = asyncio.create_task(run_client._run_client(
            '127.0.0.1', port, 'task.py', 30, 'robot.json'))
        try:
            await asyncio.to_thread(env.reset)
            session.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(session, 2)
        finally:
            env.close()

    asyncio.run(run())
    assert not run_client._env_storage
    assert FakeEnv.instances[0].close_calls == 1


def test_deferred_reset_reads_fresh_initial_frame_without_termination(workstation, monkeypatch):
    latest = observation()
    with serve_workstation(workstation) as env:
        env.reset_only()
        robot = FakeEnv.instances[0]
        assert (robot.resets, robot.observations, robot.info_calls) == (1, 0, 0)
        latest['cartesian_position'] = np.arange(6, dtype=float) + 10
        monkeypatch.setattr(robot, 'get_observation', lambda: latest)
        env.client._last_info = (True, True, 1.0, 0.0)
        initial = env.start_episode()
        np.testing.assert_array_equal(initial['cartesian_position'], [10, -11, 12, -13, 14, -15])
        assert 'camera_intrinsics' not in initial
        assert robot.info_calls == 0
        assert env.client._last_info is None
        assert env.get_info_for_step() == (False, False, 0.0, 1.0)
        assert robot.info_calls == 1


def test_reset_rpc_keeps_returning_initial_observation(workstation):
    with serve_workstation(workstation) as env:
        initial = env.reset()
        assert (FakeEnv.instances[0].resets, FakeEnv.instances[0].observations) == (1, 1)
        np.testing.assert_array_equal(initial['cartesian_position'], [0, -1, 2, -3, 4, -5])


def test_deferred_reset_failure_is_not_retried(workstation, monkeypatch):
    def fail(self, **kwargs):
        self.resets += 1
        raise RuntimeError('reset failed')
    monkeypatch.setattr(FakeEnv, 'reset', fail)
    with serve_workstation(workstation) as env:
        with pytest.raises(RuntimeError, match='reset failed'):
            env.reset_only()
        assert len(FakeEnv.instances) == 1
        assert FakeEnv.instances[0].resets == 1
        assert env.client._server is None


def test_cancelled_starts_keep_the_same_connection(workstation, monkeypatch):
    with serve_workstation(workstation) as env:
        assert env.reset_only()["state"] == "ready"
        robot = FakeEnv.instances[0]
        connection = env.client._conn
        for state in ("recovered", "blocked"):
            result = {"state": state, "message": "joint check"}
            with monkeypatch.context() as patch:
                patch.setattr(robot, "start_episode", lambda **kwargs: (result, None))
                with pytest.raises(EpisodeStartCancelled) as cancelled:
                    env.start_episode()
                assert cancelled.value.result == result
        assert robot.observations == 0
        env.reset_only()
        env.start_episode()
        assert env.client._conn is connection
        assert (robot.resets, robot.observations) == (2, 1)


@pytest.mark.parametrize("usage, offset, source", [("eval", 0, "policy"), ("train", 7, "human")])
def test_profile_discard_and_spacemouse(workstation, monkeypatch, usage, offset, source):
    discarded = []
    monkeypatch.setattr(FakeEnv, "discard_episode", lambda self, n: discarded.append(n), raising=False)
    monkeypatch.setattr(run_client, "_get_human_override_action",
                        lambda *a, **kw: (np.ones(7), True))
    with serve_workstation(dict(workstation, env_usage=usage, episode_offset=offset)) as env:
        env.reset_only()
        assert FakeEnv.instances[0].kwargs.get("episode_offset", 0) == offset
        env.start_episode()
        executed, kind = env.step(np.zeros(7))
        assert kind == source
        if usage == "eval":
            np.testing.assert_array_equal(executed, np.zeros(7))
        env.get_observation()
        assert env.get_info_for_step() == (False, False, 0, 1)
        env.discard_episode(offset + 1)
        assert discarded == [offset + 1]


def test_workstation_requires_robot_config_argument():
    with pytest.raises(SystemExit):
        run_client.tyro.cli(run_client.Args, args=[])
    assert run_client.tyro.cli(run_client.Args, args=["--robot-config", "robot.json"]).robot_config == "robot.json"


def test_initial_connection_failure_retries_only_until_connected(workstation, monkeypatch):
    original_connect = run_client._client.connect
    attempts = []
    waits = []

    def delayed_connect(*args, **kwargs):
        attempts.append(args[0])
        if len(attempts) == 1:
            raise OSError("learner is starting")
        return original_connect(*args, **kwargs)

    async def skip_sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(run_client._client, "connect", delayed_connect)
    monkeypatch.setattr(run_client.asyncio, "sleep", skip_sleep)
    with serve_workstation(workstation) as env:
        env.reset()
    assert len(attempts) == 2
    assert waits == [5]
    assert FakeEnv.instances[0].close_calls == 1


@pytest.mark.parametrize("disconnect", [True, False])
def test_rpc_disconnect_or_timeout_closes_session_without_retry(disconnect):
    client = EnvClient('127.0.0.1', 0, timeout=0.05)
    client._ensure_server()
    port = client._server.socket.getsockname()[1]
    try:
        with connect(f'ws://127.0.0.1:{port}', close_timeout=0.1) as ws, ThreadPoolExecutor(1) as pool:
            pending = pool.submit(client.step, "fake", np.zeros(7))
            assert msgpack_numpy.unpackb(ws.recv(timeout=2))["operation"] == "step"
            if disconnect:
                ws.close()
            with pytest.raises(RuntimeError, match="EnvClient step failed"):
                pending.result(timeout=2)
        assert client._server is client._conn is None
        with pytest.raises(RuntimeError, match="closed"):
            client.step("fake", np.zeros(7))
    finally:
        client.close()
