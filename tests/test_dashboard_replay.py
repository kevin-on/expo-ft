"""CPU-only CLI vs Unix socket replay through the eval worker and online collector."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
import json
import logging
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from expo_ft.dashboard import control_request, serve
from expo_ft.distributed.local import LocalSession
from expo_ft.distributed.protocol import key, receive_round
from expo_ft.env.model_frame import IMAGE_KEYS, model_inputs
from expo_ft.eval import worker
from expo_ft.eval.server import EvalControls, EvalProcess, Session
from test_dashboard_socket import request
from test_online_drain import Dashboard, ROOT, collect_round
from test_split_reset_overlap_isolated import load_definitions


def episodes():
    folder = os.getenv("EXPO_DASHBOARD_REPLAY")
    if not folder:
        for robot in (0, 1):
            n = 4 + robot
            pose = np.arange(n * 6, dtype=np.float32).reshape(n, 6) + robot * 100
            obs = dict(cartesian_position=pose, gripper_position=np.ones(n))
            for key in IMAGE_KEYS:
                obs[key] = np.full((n, 2, 3, 3), robot, np.uint8)
            yield robot, obs, np.column_stack((pose, np.ones(n))) / 1000, robot == 0
        return

    import h5py
    root = Path(folder)
    manifest = json.loads((root / "source_episodes.json").read_text())
    for item in manifest["episodes"]:
        path = root / str(item["episode_index"]) / "traj.hdf5"
        if path.exists():
            with h5py.File(path, "r") as f:
                obs = {k: v[:] for k, v in f["saved_observation"].items()}
                actions = np.column_stack((f["action/cartesian_velocity"][:], f["action/gripper_velocity"][:]))
            yield item["robot_id"], obs, actions, True


class Replay:
    """The same canonical WS observation/action stream for both entry points."""
    def __init__(self, episode):
        self.obs, self.actions, self.success = episode
        self.commands = []
        self.resets = 0
        self.progress = threading.Event()
        self.resume = threading.Event()

    def reset_only(self):
        self.resets += 1
        return {"state": "ready"}

    def get_observation(self):
        index = min(len(self.commands), len(self.actions) - 1)
        return {k: v[index].copy() for k, v in self.obs.items()}

    start_episode = get_observation

    def step(self, command):
        if len(self.commands) == 1:
            self.progress.set()
            if not self.resume.wait(3):
                raise TimeoutError("Viewer did not reconnect")
        self.commands.append(command.copy())
        return command, "policy"

    def get_info_for_step(self):
        done = len(self.commands) == len(self.actions)
        success = done and self.success
        return done, success, float(success), float(not done)

    def close(self):
        self.resume.set()


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hz = 10 if os.getenv("EXPO_DASHBOARD_REPLAY") else 1000
        cls.data = [[], []]
        for robot, obs, actions, success in episodes():
            if len(actions) < 2:
                raise ValueError("Reconnect check needs at least two steps per robot")
            cls.data[robot].append((obs, actions, success))
        if not cls.data[0] or len(cls.data[0]) != len(cls.data[1]):
            raise ValueError("Expected matched R0 and R1 episodes")

    def compare(self, run):
        for index, pair in enumerate(zip(*self.data)):
            with self.subTest(pair=index):
                self.max_steps = max(len(data[1]) for data in pair)
                self.timeout = self.max_steps / self.hz + 5
                results = []
                for use_socket in (False, True):
                    envs = [Replay(data) for data in pair]
                    # Look up the next chunk from the observed pose, independent of robot scheduling.
                    chunks = {}
                    for env in envs:
                        for i in range(0, len(env.actions), 8):
                            key = tuple(env.obs["cartesian_position"][i])
                            self.assertNotIn(key, chunks)
                            chunks[key] = np.resize(env.actions[i:i+8], (8, 7))

                    def sample(obs):
                        return chunks[tuple(obs["cartesian_position"])]

                    with tempfile.TemporaryDirectory() as folder:
                        results.append(run(envs, sample, Path(folder), use_socket))
                    for env in envs:
                        np.testing.assert_array_equal(env.commands, env.actions, strict=True)
                self.assertEqual(*results)

    def start(self, ui, path, envs):
        if not path:
            for env in envs:
                env.resume.set()
            ui.handle_key(b" ")
            return
        try:
            self.assertTrue(request(path, "start_all")["accepted"])
            # Drop the viewer without reading its response. Both robots must
            # progress without a viewer before we reconnect at the second step.
            with socket.socket(socket.AF_UNIX) as viewer:
                viewer.connect(str(path))
                viewer.sendall(b'{"action":"status"}\n')
            for env in envs:
                self.assertTrue(env.progress.wait(3))
            if isinstance(ui, EvalControls):
                deadline = time.monotonic() + 2
                while True:
                    with ui.session.lock:
                        ui.poll()
                        robots = ui.worker.status["robots"]
                        if all(r["steps"] == 1 for r in robots.values()):
                            break
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
            state = request(path, "status")["state"]
            if isinstance(ui, EvalControls):
                self.assertEqual(state["mode"], "eval")
                state = state["worker"]
            self.assertEqual(state["run_id"], path.parent.name if isinstance(ui, EvalControls) else "mock")
            self.assertEqual(set(state["robots"]), {"0", "1"})
            for robot in state["robots"].values():
                self.assertEqual((robot["status"], robot["steps"]), ("running", 1))
        finally:
            for env in envs:
                env.resume.set()

    def test_online(self):
        self.compare(self.online_round)

    def online_round(self, envs, sample, folder, use_socket):
        path = folder / "online.sock" if use_socket else None
        created = threading.Event()
        ui = None

        def dashboard(*args, **kwargs):
            nonlocal ui
            ui = Dashboard(*args, **kwargs)
            if not use_socket:
                ui.start = lambda _: None  # Feed the same handle_key without a terminal.
            created.set()
            return ui

        flags = SimpleNamespace(resume=False, num_robot=2, split_session="test", replan_steps=8,
                                output_dir=folder, run_name="mock", client_host="mock", client_port=8102,
                                rollout_dashboard=True, rollout_mode="manual", dashboard_socket=path,
                                rollout_log=folder / "online.log",
                                config_task=SimpleNamespace(control_hz=self.hz, auto_reset_steps=self.max_steps, example_action=[]))
        # Load the real runner with CPU dependencies, as in the split orchestration tests.
        runner = dict(globals(), __file__=str(ROOT / "expo_ft/distributed/runner.py"),
                      RolloutDashboard=dashboard, jax=SimpleNamespace(device_get=lambda x: x))
        load_definitions("expo_ft/distributed/runner.py", ["_abort", "run_inference"], runner)
        agent = SimpleNamespace(rng=[0], sample_actions=lambda obs: (sample(obs), agent, {}))
        exchange = SimpleNamespace(install=lambda *args, **kwargs: (agent, {}))
        session = LocalSession(timeout=self.timeout)
        learner = session.endpoint(0)
        learner.send("admit", "test/0", dict(version=42, identity={}))
        with (patch("sys.stdin.isatty", return_value=not use_socket),
              patch("sys.stdout.isatty", return_value=not use_socket),
              ThreadPoolExecutor(1) as pool):
            future = pool.submit(runner["run_inference"], flags, env_factory=lambda port, **kw: envs[port-8102],
                                 channel=session.endpoint(1), policy_exchange=exchange, contract={})
            try:
                self.assertTrue(created.wait(3))
                with ui.condition:
                    self.assertTrue(ui.condition.wait_for(lambda: ui.phase == "Rollout", timeout=3))
                self.start(ui, path, envs)
                results, attempts = receive_round(learner, "test", 0, 42, 2)
                self.assertEqual(attempts, [0, 0])
                learner.receive("round_finished", "test/0")
                learner.send("prepare_reset", "test/1", {"stop": True})
                future.result(timeout=3)
            finally:
                if not future.done():
                    session.abort(None)
                    if ui is not None:
                        ui.handle_key(b"q")
        self.assertEqual(ui.snapshot()["total_transitions"], sum(len(env.actions) for env in envs))
        output = []
        for env, (transitions, success) in zip(envs, results, strict=True):
            self.assertEqual(env.resets, 1)
            self.assertEqual(success, env.success)
            self.assertEqual(len(transitions), len(env.actions))
            for i, transition in enumerate(transitions):
                np.testing.assert_array_equal(transition["actions"], env.actions[i], strict=True)
                expected = model_inputs({k: v[i] for k, v in env.obs.items()})
                self.assertEqual(transition["observations"].keys(), expected.keys())
                for k, value in expected.items():
                    np.testing.assert_array_equal(transition["observations"][k], value, strict=True)
                output.append({k: v for k, v in transition.items() if k not in ("actions", "observations")})
        return output

    def test_eval(self):
        self.compare(self.eval_round)

    def eval_round(self, envs, sample, folder, use_socket):
        path = folder / "eval.sock" if use_socket else None
        opts = dict(robots=[0, 1], episodes=1, task="mock", seed=42, output=str(folder),
                    robot_config_dir=str(ROOT / "configs/robots"), client_video_dir=str(folder),
                    host="mock", base_port=8202)
        task = SimpleNamespace(control_hz=self.hz, auto_reset_steps=self.max_steps, action_space="cartesian_velocity",
                               gripper_action_space="velocity", language_instruction="pick up the cube")
        meta = dict(training_run_id="mock", checkpoint_path="mock", kind="sft", base_hash="", replan_steps=8)
        policy = Mock()
        policy.sample_actions.side_effect = [None]  # Model warmup precedes the first policy call.

        def predict(obs, **kwargs):
            return (sample(obs),)

        # The production worker uses Linux SOCK_SEQPACKET. No descriptors are passed in this test.
        packet_type = socket.SOCK_SEQPACKET if sys.platform == "linux" else socket.SOCK_DGRAM
        parent, child = socket.socketpair(type=packet_type)
        controls = EvalControls(Session(None, folder), opts)
        controls.session.mode = "eval"
        process = object.__new__(EvalProcess)
        process.sock, process.process, process.status = parent, Mock(), {}
        process.process.poll.return_value = None
        controls.worker = process
        with (parent, child, patch.object(socket, "MSG_CMSG_CLOEXEC", getattr(socket, "MSG_CMSG_CLOEXEC", 0), create=True),
              patch.object(worker, "task_config", return_value=task),
              patch("expo_ft.eval.checkpoint.manifest", return_value={"metadata": meta}),
              patch("expo_ft.eval.model.build", return_value=policy),
              patch("expo_ft.env.env_client.EnvClientWrapper", side_effect=envs),
              patch.dict(sys.modules, jax=Mock()), patch("logging.basicConfig"),
              serve(path, partial(control_request, controls), lock=controls.session.lock),
              ThreadPoolExecutor(1) as pool):
            future = pool.submit(worker.run, child, None, None, opts)

            def wait_ready(completed):
                deadline = time.monotonic() + self.timeout
                while time.monotonic() < deadline:
                    if future.done():
                        future.result()
                        self.fail("Eval ended before stop")
                    with controls.session.lock:
                        controls.poll()
                        robots = process.status.get("robots", {})
                    if len(robots) == 2 and all(s["status"] == "ready" and s["episodes"] == completed
                                                for s in robots.values()):
                        return
                    time.sleep(.01)
                self.fail(f"Eval did not reach READY: {process.status}")

            try:
                wait_ready(0)
                policy.sample_actions.side_effect = predict
                self.start(controls, path, envs)
                wait_ready(1)
            finally:
                try:
                    if path:
                        self.assertTrue(request(path, "stop")["accepted"])
                    else:
                        controls.handle_key(b"q")
                    future.result(timeout=3)
                finally:
                    child.shutdown(socket.SHUT_RDWR)
                    controls.worker = None
                    controls.close()
        rows = [json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(row["robot"] for row in rows), [0, 1])
        for row in rows:
            env = envs[row["robot"]]
            self.assertEqual(env.resets, 2)
            self.assertEqual((row["steps"], row["success"]), (len(env.actions), env.success))
            del row["seconds"]
            row["timings"] = [(t["step"], t["action_source"]) for t in row["timings"]]
        return sorted(rows, key=lambda row: row["robot"])
