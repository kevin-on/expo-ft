"""Stdlib-only tests: no cameras, robot imports, actual encoding or GPU work."""

import ast
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import threading
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("async_video", ROOT / "client/real_utils/async_video.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
EpisodeVideoWriter = module.EpisodeVideoWriter


def terminal_env(writer):
    """Run the real terminal handler without importing DroidEnv/hardware."""
    tree = ast.parse((ROOT / "client/envs/droid_env.py").read_text())
    klass = next(n for n in tree.body if getattr(n, "name", None) == "DroidEnv")
    klass.bases = []
    klass.body = [n for n in klass.body if getattr(n, "name", None) in (
        "get_info_for_step", "begin_episode", "discard_episode", "discard_last_episode")]
    saves = []
    ns = {"Path": Path, "success_detector_manual": lambda: None,
          "save_episode_video_to_disk": lambda *a, **kw: saves.append((a, kw))}
    exec(compile(ast.Module(body=[klass], type_ignores=[]), "<terminal-handler>", "exec"), ns)
    env = ns["DroidEnv"]()
    env.prev_obs = {}
    env.auto_reset_due = lambda: True
    env.reached_boundary = lambda obs: False
    env.detect = lambda obs: (False, False)
    env.video_dir = "unused"
    env.video_encoder_threads = 2
    env.control_hz = 12.5
    env._video_frames = {view: [object()] for view in ("side", "wrist", "record")}
    env._ep_count = 3
    env._video_writer = writer
    env._active_episode = False
    env._active_episode_video = None
    env._last_episode_video = None
    return env, saves


class AsyncVideoTests(unittest.TestCase):
    def test_partial_attempt_discard_preserves_previous_completed_video(self):
        with tempfile.TemporaryDirectory() as directory:
            keep = Path(directory) / 'previous.mp4'; keep.write_bytes(b'previous')
            env, saves = terminal_env(None)
            completed = (None, [keep])
            env._last_episode_video = completed
            self.assertFalse(env.discard_episode())
            env.begin_episode()
            env.done, env.success = True, True
            self.assertTrue(env.discard_episode())
            self.assertFalse(env.discard_episode())
            self.assertFalse(env.done or env.success)
            self.assertEqual(env._video_frames, dict(side=[], wrist=[], record=[]))
            self.assertIs(env._last_episode_video, completed)
            self.assertEqual(env._ep_count, 3)
            self.assertEqual(keep.read_bytes(), b'previous')
            self.assertFalse(saves)

    def test_terminal_race_discard_waits_for_encoder_then_removes_only_owned_files(self):
        entered, release, discarded = (threading.Event() for _ in range(3))
        failures = []
        with tempfile.TemporaryDirectory() as directory:
            keep = Path(directory) / 'previous.mp4'; keep.write_bytes(b'previous')
            def save(frames, video_dir, episode, prefix):
                path = Path(directory) / (prefix + '.mp4')
                path.write_bytes(b'partial')
                entered.set()
                if not release.wait(3): raise TimeoutError('test encoder not released')
                path.write_bytes(b'complete')
                return path
            writer = EpisodeVideoWriter(save)
            env, _ = terminal_env(writer)
            env.begin_episode()
            def discard():
                try:
                    self.assertTrue(env.discard_episode())
                    discarded.set()
                except BaseException as exc:
                    failures.append(exc)
            thread = threading.Thread(target=discard)
            try:
                with redirect_stdout(io.StringIO()):
                    env.get_info_for_step(manual_override='success')
                    env.get_info_for_step(manual_override='success')
                self.assertTrue(entered.wait(1))
                self.assertEqual(env._ep_count, 4)
                thread.start()
                self.assertFalse(discarded.wait(.05))
                self.assertFalse(env.done or env.success)
                release.set(); thread.join(2)
                self.assertTrue(discarded.is_set())
                self.assertEqual(failures, [])
                self.assertEqual(env._ep_count, 3)
                self.assertIsNone(env._last_episode_video)
                self.assertEqual(list(Path(directory).iterdir()), [keep])
                self.assertFalse(env.discard_episode())
            finally:
                release.set()
                if thread.ident is not None: thread.join(2)
                writer.close()

    def test_active_discard_does_not_claim_unsupported_hq_recordings(self):
        env, _ = terminal_env(None)
        env.begin_episode()
        env._recorder = object()
        with self.assertRaisesRegex(RuntimeError, 'separate record_camera'):
            env.discard_episode()
        self.assertEqual(env._ep_count, 3)
        self.assertTrue(env._active_episode)

    def test_completed_discard_only_deletes_owned_files_after_all_encoders_finish(self):
        entered, release = threading.Event(), threading.Event()
        with tempfile.TemporaryDirectory() as directory:
            keep = Path(directory)/'unrelated.mp4'; keep.write_bytes(b'keep')
            def save(frames, video_dir, episode, prefix):
                path = Path(directory)/(prefix+'.mp4'); path.write_bytes(b'partial')
                entered.set(); release.wait(3)
                path.write_bytes(b'complete')
                return path
            writer = EpisodeVideoWriter(save)
            env, _ = terminal_env(writer)
            try:
                with redirect_stdout(io.StringIO()): env.get_info_for_step()
                self.assertTrue(entered.wait(1))
                self.assertFalse(env.discard_last_episode())
                self.assertEqual(env._ep_count, 4)
                release.set(); writer.close()
                self.assertTrue(env.discard_last_episode())
                self.assertEqual(env._ep_count, 3)
                self.assertEqual(list(Path(directory).iterdir()), [keep])
                self.assertFalse(env.discard_last_episode())
            finally:
                release.set(); writer.close()

    def test_preparation_failure_is_logged_and_other_views_still_save(self):
        saved = []
        def prepare(prefix, frame):
            if prefix == 'raw': raise ValueError('bad frame')
            return frame + 1
        def save(frames, directory, episode, **kwargs):
            saved.append((kwargs['prefix'], frames))
        writer = EpisodeVideoWriter(save, prepare)
        with self.assertLogs('async_video', level='ERROR') as logs:
            writer.submit([('raw', [1]), ('record', [2])], 'unused', 0)
            writer.close()
        self.assertIn('bad frame', '\n'.join(logs.output))
        self.assertEqual(saved, [('record', [3])])

    def test_terminal_response_and_reset_buffers_do_not_wait_for_encoding(self):
        encoding = threading.Event()
        release = threading.Event()
        returned = threading.Event()
        saved, result, failures = [], [], []

        def save(frames, directory, episode, **kwargs):
            encoding.set()
            if not release.wait(3):
                raise RuntimeError("test encoder not released")
            saved.append((frames, directory, episode, kwargs["prefix"]))

        writer = EpisodeVideoWriter(save)
        env, _ = terminal_env(writer)
        side, wrist, record = env._video_frames.values()

        def terminal():
            try:
                with redirect_stdout(io.StringIO()):
                    result.append(env.get_info_for_step())
            except BaseException as exc:
                failures.append(exc)
            finally:
                returned.set()

        thread = threading.Thread(target=terminal)
        try:
            thread.start()
            self.assertTrue(encoding.wait(1))
            self.assertTrue(returned.wait(1), "terminal response waited on video encoding")
            self.assertEqual(failures, [])
            self.assertEqual(result, [(True, False, 0.0, 0.0)])
            self.assertEqual(env._ep_count, 4)
            self.assertEqual(env._video_frames, {"side": [], "wrist": [], "record": []})
            env._video_frames["side"].append("next episode frame")
            self.assertEqual(saved, [])
        finally:
            release.set()
            thread.join(2)
            writer.close()
        self.assertIs(saved[0][0], side)
        self.assertIs(saved[1][0], wrist)
        self.assertIs(saved[2][0], record)
        self.assertEqual([(x[2], x[3]) for x in saved], [(3, "side"), (3, "wrist"), (3, "record")])
        self.assertNotIn("next episode frame", side)

    def test_default_terminal_handler_remains_synchronous(self):
        env, saves = terminal_env(None)
        with redirect_stdout(io.StringIO()):
            env.get_info_for_step()
        self.assertEqual(len(saves), 3)
        self.assertEqual([kwargs["prefix"] for _, kwargs in saves], ["side", "wrist", "record"])
        self.assertEqual([kwargs["fps"] for _, kwargs in saves], [env.control_hz] * 3)

    def test_backlog_is_bounded_and_close_drains(self):
        started, release, submitted, closing, closed = (threading.Event() for _ in range(5))
        saved = []

        def save(frames, directory, episode, **kwargs):
            if episode == 0:
                started.set()
                release.wait(3)
            saved.append(episode)

        writer = EpisodeVideoWriter(save)
        writer.submit([("raw", [0])], "unused", 0)
        self.assertTrue(started.wait(1))

        def submit_second():
            writer.submit([("raw", [1])], "unused", 1)
            submitted.set()

        def close():
            closing.set()
            writer.close()
            closed.set()

        second = threading.Thread(target=submit_second)
        closer = threading.Thread(target=close)
        try:
            second.start()
            self.assertFalse(submitted.wait(.05), "unbounded queued episode")
            release.set()
            self.assertTrue(submitted.wait(1))
            closer.start()
            self.assertTrue(closing.wait(1))
            self.assertTrue(closed.wait(1))
        finally:
            release.set()
            second.join(2)
            if closer.ident is not None:
                closer.join(2)
            writer.close()
        self.assertEqual(saved, [0, 1])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            writer.submit([("raw", [])], "unused", 2)

    def test_environment_close_drains_writer_even_on_camera_close_error(self):
        tree = ast.parse((ROOT / "client/envs/droid_env.py").read_text())
        klass = next(n for n in tree.body if getattr(n, "name", None) == "DroidEnv")
        methods = [n for n in klass.body if getattr(n, "name", None) == "close"]
        self.assertEqual(len(methods), 1, "A later close must not override writer cleanup")
        klass.body = methods
        klass.bases = [ast.Name(id="Base", ctx=ast.Load())]
        ast.fix_missing_locations(klass)
        class Base:
            def close(self): pass
        calls = []
        class Camera:
            def disable_cameras(self): raise RuntimeError("disconnected")
        class Writer:
            def close(self): calls.append("drained")
        ns = {"Base": Base}
        exec(compile(ast.Module(body=[klass], type_ignores=[]), "<close>", "exec"), ns)
        env = ns["DroidEnv"]();env.camera_reader=Camera();env._video_writer=Writer()
        env.close();env.close()
        self.assertEqual(calls, ["drained"])

    def test_close_waits_for_active_save(self):
        started, release, closed = (threading.Event() for _ in range(3))
        def save(*args, **kwargs):
            started.set()
            release.wait(3)
        writer = EpisodeVideoWriter(save)
        writer.submit([("raw", [0])], "unused", 0)
        self.assertTrue(started.wait(1))
        thread = threading.Thread(target=lambda: (writer.close(), closed.set()))
        try:
            thread.start()
            self.assertFalse(closed.wait(.05))
        finally:
            release.set()
            thread.join(2)
            writer.close()
        self.assertTrue(closed.is_set())

    def test_failure_is_logged_and_other_views_still_save(self):
        saved = []
        def save(frames, directory, episode, **kwargs):
            if kwargs["prefix"] == "raw":
                raise OSError("test disk failure")
            saved.append(kwargs["prefix"])
        writer = EpisodeVideoWriter(save)
        with self.assertLogs("async_video", level="ERROR") as logs:
            writer.submit([("raw", [0]), ("record", [1])], "unused", 5)
            writer.close()
        self.assertIn("test disk failure", "\n".join(logs.output))
        self.assertEqual(saved, ["record"])


if __name__ == "__main__":
    unittest.main()
