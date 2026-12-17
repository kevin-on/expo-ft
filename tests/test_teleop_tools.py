"""Offline control and routing contracts; no robot, HID, or terminal access."""
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def teleop(monkeypatch):
    import client.real_utils
    for name, values in (
        ('droid', {'__path__': []}), ('droid.misc', {'__path__': []}),
        ('droid.misc.parameters', {'nuc_ip': 'test-nuc'}),
        ('droid.misc.server_interface', {'ServerInterface': Mock()}),
    ):
        module = ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
    modules = []
    for name in ('client.real_utils.spacemouse_device', 'client.real_utils.spacemouse',
                 'client.teleop_spacemouse', 'client.teleop_two_robots'):
        spec = importlib.util.spec_from_file_location(name, ROOT / (name.replace('.', '/') + '.py'))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        parent, attr = name.rsplit('.', 1)
        monkeypatch.setattr(sys.modules[parent], attr, module, raising=False)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules[-2:]


def mouse(**values):
    return SimpleNamespace(**(dict(t=1., x=0., y=0., z=0., roll=0., pitch=0., yaw=0., buttons=[0, 0]) | values))


def robot(dual, index=0, **settings):
    config = dual.single.resolve_config(ROOT / f"configs/robots/robot-{index}.json", **settings)
    config.reset_joints = np.arange(7) / 10
    raw = dict(cartesian_position=[.4, .2, .3, 2.8, -.3, .7],
               joint_positions=[.1] * 7, gripper_position=.3)
    command, reader = Mock(), Mock()
    command.get_robot_state.return_value = reader.get_robot_state.return_value = (raw, {})
    result = dual.Robot(index, config, Mock(), command, reader)
    result.read_state()
    result.tick(mouse(), time.monotonic())
    return result


def test_profiles_read_once_and_cli_overrides(teleop):
    single, dual = teleop
    paths = [ROOT / f'configs/robots/robot-{i}.json' for i in (0, 1)]
    task = single.load_task_config('configs/task/pick.py')
    with patch('builtins.open', wraps=open) as reads, patch.object(single, 'parse_args', side_effect=AssertionError):
        configs = dual.parse_args(['--robot0-config', str(paths[0]), '--robot1-config', str(paths[1]), '--use-bounds'])
    assert [call.args[0] for call in reads.call_args_list] == [str(path) for path in paths]
    for path, config in zip(paths, configs):
        profile = json.loads(path.read_text())
        assert config.server_port == profile['robot_server_port']
        assert config.device_path == profile['spacemouse_device_path']
        workspace = task.robot_workspaces[str(profile['robot_id'])]
        np.testing.assert_array_equal(config.bounds, workspace.bounds)
        np.testing.assert_array_equal(config.reset_joints, workspace.reset_joints)
    overridden = single.parse_args(['--robot-config', str(paths[1]), '--device-number', '1', '--server-port', '4249'])
    assert overridden.device_path is None and overridden.device_model is None
    assert overridden.device_number == 1 and overridden.server_port == 4249
    assert overridden.bounds is None


def test_task_workspace_uses_profile_id_without_camera_fields(teleop, tmp_path):
    single, dual = teleop
    workspaces = {
        '0': dict(bounds=[[0, 1], [0, 2], [0, 3]], reset_joints=[.1] * 7),
        '1': dict(bounds=[[2, 3], [3, 4], [4, 5]], reset_joints=[.2] * 7),
    }
    task = tmp_path / 'task.py'
    task.write_text(f'def get_config():\n    return {dict(robot_workspaces=workspaces)!r}\n')
    paths = []
    for robot_id in (0, 1):
        path = tmp_path / f'robot-{robot_id}.json'
        path.write_text(json.dumps(dict(robot_id=robot_id, robot_server_ip='nuc',
                                       robot_server_port=4242 + robot_id, spacemouse_device_number=robot_id)))
        paths.append(str(path))
    cli = ['--robot0-config', paths[0], '--robot1-config', paths[1], '--task-config', str(task)]
    configs = dual.parse_args([*cli, '--use-bounds'])
    for config, robot_id in zip(configs, (0, 1)):
        np.testing.assert_array_equal(config.bounds, workspaces[str(robot_id)]['bounds'])
        np.testing.assert_array_equal(config.reset_joints, workspaces[str(robot_id)]['reset_joints'])
    assert all(config.bounds is None for config in dual.parse_args(cli))
    with pytest.raises(SystemExit):
        dual.parse_args(['--robot0-config', paths[1], '--robot1-config', paths[0], '--task-config', str(task)])
    config = single.parse_args(['--robot-config', paths[1], '--task-config', str(task), '--nuc-ip', 'override'])
    assert config.nuc_ip == 'override' and config.bounds is None
    np.testing.assert_array_equal(config.reset_joints, workspaces['1']['reset_joints'])


def test_teleop_requires_a_robot_profile(teleop):
    with pytest.raises(SystemExit):
        teleop[0].parse_args([])


@pytest.mark.parametrize('values', [{}, {'robot_server_ip': 'nuc'},
    {'robot_server_ip': 'nuc', 'robot_server_port': '4242', 'spacemouse_device_number': 0}])
def test_partial_profiles_fail_before_hardware(teleop, tmp_path, values):
    path = tmp_path / 'robot.json'
    path.write_text(json.dumps(values))
    with pytest.raises(SystemExit):
        teleop[0].parse_args(['--robot-config', str(path)])


def test_axis_mapping_and_gripper_hold_semantics(teleop):
    single, _ = teleop
    config = single.resolve_config(ROOT / "configs/robots/robot-0.json")
    np.testing.assert_allclose(single.action_from_state(mouse(x=1, y=.4, z=-1, roll=.5, pitch=-.5, yaw=1, buttons=[1, 0]), config),
                               [-.2, .5, -.5, -.05, .05, -.1, 1])
    for buttons, expected in [([0, 0], 0), ([1, 1], 0), ([0, 1], -1)]:
        assert single.action_from_state(mouse(buttons=buttons), config)[-1] == expected
    np.testing.assert_array_equal(single.action_from_state(mouse(x=.01), config), 0)


@pytest.mark.parametrize("robot_id,product,override", [(0, 0xc62e, None), (1, 0xc652, None), (1, 0xc652, "/dev/hidraw8")])
def test_wireless_buttons_for_direct_hid_and_receiver(teleop, robot_id, product, override):
    from client.real_utils import spacemouse, spacemouse_device
    single, _ = teleop
    path = ROOT / f"configs/robots/robot-{robot_id}.json"
    cli = ["--device-path", override] if override else []
    args = single.parse_args(["--robot-config", str(path), *cli])
    hid = Mock(path=override or ("/dev/hidraw0", "/dev/hidraw4")[robot_id], vendor_id=0x256f,
               product_id=product, serial_number="")
    hid.read.return_value = bytearray()
    with patch.object(spacemouse_device.pyspacemouse, "Enumeration") as enum, \
         patch.object(spacemouse.threading.Thread, "start"):
        enum.return_value.find.return_value = [hid]
        device = single.open_spacemouse(args.device_number, args.device_path, args.device_model)
        policy = spacemouse.SpaceMouseExpert(args.device_number, args.device_path, args.device_model)
        for mouse in (device, policy.device):
            assert mouse.device is hid
            for bits, buttons, gripper in [(0, [0, 0], 0), (1, [1, 0], 1), (2, [0, 1], -1), (3, [1, 1], 0)]:
                mouse.process([3, bits] + [0] * 11)
                assert list(mouse.tuple_state.buttons) == buttons
                assert single.action_from_state(mouse.tuple_state, args)[-1] == gripper
        hid.set_nonblocking.assert_called_with(True)
        assert hid.open.call_count == 2
        assert device is not policy.device


def test_spacemouse_never_falls_back_to_other_device(teleop):
    from client.real_utils.spacemouse_device import pyspacemouse
    single, _ = teleop
    with patch.object(pyspacemouse, "list_devices", return_value=["SpaceMouse Wireless"]), \
         patch.object(pyspacemouse, "open") as opened, pytest.raises(ValueError, match="unavailable"):
        single.open_spacemouse(99)
    opened.assert_not_called()
    with patch.object(pyspacemouse, "Enumeration") as enum:
        enum.return_value.find.return_value = []
        with pytest.raises(ValueError, match="not found"):
            single.open_spacemouse(0, "/dev/missing", "SpaceMouse Wireless")
        hid = Mock(path="/dev/test", vendor_id=0x256f, product_id=0xc652)
        enum.return_value.find.return_value = [hid]
        with pytest.raises(ValueError, match="Unsupported SpaceMouse model"):
            single.open_spacemouse(0, hid.path, "unknown")
        hid.open.assert_not_called()


def test_only_axis_reports_refresh_motion_timeout(teleop):
    from client.real_utils import spacemouse
    from client.real_utils.spacemouse_device import pyspacemouse
    hid = Mock(path="/dev/hidraw4", vendor_id=0x256f, product_id=0xc652, serial_number="")
    motion = [1, 175] + [0] * 11
    hid.read.side_effect = [motion, [], [3, 1], motion, [1] + [0] * 12, [3, 0]]
    with patch.object(pyspacemouse, "Enumeration") as enum, \
         patch.object(spacemouse.threading.Thread, "start"), patch.object(spacemouse, "time") as clock:
        enum.return_value.find.return_value = [hid]
        clock.monotonic.return_value = 0
        policy = spacemouse.SpaceMousePolicy(device_path=hid.path, device_model="SpaceMouse Wireless")
        assert policy.forward(None)[1] == .5
        clock.monotonic.return_value = .8
        policy.spacemouse._read_once()  # Empty nonblocking read.
        clock.monotonic.return_value = 1.1
        policy.spacemouse._read_once()  # Button only, axes still cached.
        with pytest.raises(RuntimeError, match="axis reports stopped"):
            policy.forward(None)
        policy.spacemouse._read_once()  # Identical motion, fresh report.
        assert policy.forward(None)[1] == .5
        for gripper in (1, -1):
            policy.spacemouse._read_once()
            clock.monotonic.return_value += 2
            np.testing.assert_array_equal(policy.forward(None), [0] * 6 + [gripper])


def test_collection_gripper_changed_and_release_behavior(teleop):
    from client.real_utils.spacemouse import SpaceMousePolicy, SpaceMouseExpert
    with patch.object(SpaceMouseExpert, '__init__', return_value=None), \
         patch.object(SpaceMouseExpert, 'get_action') as read:
        policy = SpaceMousePolicy()
        for pressed, expected, changed in [(0, -1, False), (1, 1, True), (1, 1, False), (0, -1, True)]:
            read.return_value = (np.zeros(6), [pressed, 0])
            action, info = policy.forward(None, include_info=True)
            assert action[-1] == expected and info['gripper_changed'] == changed


def test_single_release_and_disconnect_hold_current_gripper(teleop):
    single, _ = teleop
    device, command = Mock(), Mock()
    command.get_robot_state.return_value = ({'joint_positions': [.1] * 7, 'gripper_position': .3}, {})
    device.read.side_effect = [mouse(x=1), mouse(t=2), mouse(t=3), KeyboardInterrupt()]
    with patch.object(single.time, 'monotonic', side_effect=itertools.count(0, .2)), \
         patch.object(single.time, 'sleep'), patch.object(single, 'read_reset_request', return_value=False), \
         pytest.raises(KeyboardInterrupt):
        single.teleoperate(command, device, single.resolve_config(ROOT / "configs/robots/robot-0.json"))
    assert command.update_command.call_count == 2
    hold = command.update_command.call_args
    np.testing.assert_allclose(hold.args[0], [.1] * 7 + [.7])
    assert hold.kwargs == dict(action_space='joint_position', gripper_action_space='position', blocking=False)


def test_single_joint_reset_and_physical_bounds_display(teleop, capsys):
    single, _ = teleop
    args = single.resolve_config(ROOT / "configs/robots/robot-0.json")
    args.reset_joints = np.arange(7) / 10
    command, device = Mock(), Mock()
    command.get_robot_state.return_value = ({'cartesian_position': [.28, -.193, .1, 2, 3, 4]}, {})
    single.print_position(command)
    assert 'X= 0.280000  Y=-0.193000  Z= 0.100000' in capsys.readouterr().out
    device.read.side_effect = [mouse(), mouse(x=1, t=2), mouse(t=3), KeyboardInterrupt()]
    with patch.object(single.time, 'monotonic', side_effect=itertools.count(0, .2)), \
         patch.object(single.time, 'sleep'), patch.object(single, 'read_reset_request', side_effect=[True, False, False]), \
         pytest.raises(KeyboardInterrupt):
        single.teleoperate(command, device, args)
    np.testing.assert_array_equal(command.update_joints.call_args.args[0], args.reset_joints)
    assert command.update_joints.call_args.kwargs == dict(velocity=False, blocking=True)
    command.update_command.assert_not_called()


def test_mirror_is_fixed_pose_and_matches_spatial_reflection(teleop):
    _, dual = teleop
    robots = [robot(dual, i) for i in (0, 1)]
    original = robots[0].state['pose'].copy()
    expected = dual.mirror_pose(original)
    reflection = np.diag([1, -1, 1])
    np.testing.assert_allclose(Rotation.from_euler('xyz', expected[3:]).as_matrix(),
                              reflection @ Rotation.from_euler('xyz', original[3:]).as_matrix() @ reflection)
    dual.request_move(robots, '0', time.monotonic())
    robots[0].state['pose'][:] = 0
    robots[1].tick(mouse(), time.monotonic())
    np.testing.assert_array_equal(robots[1].command.update_pose.call_args.args[0], expected)
    assert robots[1].command.update_pose.call_args.kwargs == dict(velocity=False, blocking=True)
    robots[0].command.update_pose.assert_not_called()
    robots[1].command.update_gripper.assert_not_called()


def test_mirror_rejects_stale_state_and_reset_requires_release(teleop):
    _, dual = teleop
    robots = [robot(dual, i) for i in (0, 1)]
    robots[0].received_at = 0
    dual.request_move(robots, '0', time.monotonic())
    assert robots[1].pending is None
    target = robots[1]
    dual.request_move(robots, 't', time.monotonic())
    target.tick(mouse(), time.monotonic())
    np.testing.assert_array_equal(target.command.update_joints.call_args.args[0], target.config.reset_joints)
    target.tick(mouse(x=1, t=2), time.monotonic())
    target.command.update_command.assert_not_called()
    target.tick(mouse(t=3), time.monotonic())
    target.tick(mouse(x=1, t=4), time.monotonic())
    assert target.command.update_command.call_args.kwargs['action_space'] == 'cartesian_velocity'


def test_vertical_feedback_bounded_steps_and_measured_release(teleop):
    _, dual = teleop
    target = robot(dual, keep_vertical=True)
    pose = target.state['pose']
    call = target.command.update_command.call_args
    np.testing.assert_allclose(call.args[0][:3], pose[:3])
    assert call.kwargs['action_space'] == 'cartesian_position'
    step = Rotation.from_euler('xyz', call.args[0][3:6]) * Rotation.from_euler('xyz', pose[3:]).inv()
    assert step.magnitude() <= dual.VERTICAL_ROT_STEP + 1e-10
    goal = Rotation.from_euler('xyz', target.vertical_rpy).as_matrix()
    np.testing.assert_allclose(goal[:, 2], [0, 0, -1], atol=1e-12)
    target.tick(mouse(x=1, roll=1, t=2), time.monotonic())
    np.testing.assert_allclose(target.command.update_command.call_args.args[0][:3], pose[:3] + [0, .5 * .075, 0])
    target.tick(mouse(t=3), time.monotonic())
    np.testing.assert_allclose(target.command.update_command.call_args.args[0][:3], pose[:3])


def test_bounds_clip_target_without_snapping_outside_and_exempt_reset(teleop):
    _, dual = teleop
    bounds = np.array([[.3, .5], [-.1, .1], [.2, .4]])
    np.testing.assert_allclose(dual.bounded_xyz([.4, .2, .3], [.6, .2, .1], bounds), [.5, .2, .2])
    robots = [robot(dual, i) for i in (0, 1)]
    robots[1].bounds = bounds
    assert 'rejected' in dual.request_move(robots, '0', time.monotonic())
    dual.request_move(robots, 't', time.monotonic())
    robots[1].tick(mouse(), time.monotonic())
    robots[1].command.update_joints.assert_called_once()
    target = robot(dual)
    target.bounds = bounds
    target.tick(mouse(x=1, yaw=1, buttons=[1, 0]), time.monotonic())
    action = target.command.update_command.call_args.args[0]
    assert action[1] == 0 and action[5] == -.1 and action[6] == 1
