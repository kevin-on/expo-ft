import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

# Avoid expo_ft.data.__init__, which imports the GPU replay/runtime dependencies.
_path = Path(__file__).resolve().parents[1] / "expo_ft/data/replay_initialization.py"
_spec = importlib.util.spec_from_file_location("replay_initialization", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
check_replay_seed = _module.check_replay_seed
resolve_demo_paths = _module.resolve_demo_paths


class DemoPathsTest(unittest.TestCase):
    def test_legacy_and_ordered_robot_sources(self):
        self.assertEqual(resolve_demo_paths("pooled", [], 2, 0), ["pooled"])
        self.assertEqual(resolve_demo_paths("pooled", [], 1, 0.5), ["pooled"])
        self.assertEqual(resolve_demo_paths("", ["r0", "r1"], 2, 0), ["r0", "r1"])
        self.assertEqual(resolve_demo_paths("", ["r0"], 1, 0), ["r0"])

    def test_invalid_sources_fail_before_loading_datasets(self):
        for legacy, paths, robots, ratio in (
            ("pooled", ["r0", "r1"], 2, 0),
            ("", ["r0"], 2, 0),
            ("", ["r0", ""], 2, 0),
            ("", ["r0", "r1"], 2, 0.5),
            ("", [], 2, 0),
        ):
            with self.subTest(legacy=legacy, paths=paths, robots=robots, ratio=ratio):
                with self.assertRaises(ValueError):
                    resolve_demo_paths(legacy, paths, robots, ratio)


class ReplaySeedResumeTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_legacy_resume_needs_no_new_marker(self):
        check_replay_seed(self.root, [], 0, resuming=False)
        check_replay_seed(self.root, [], 0, resuming=True)
        self.assertFalse((self.root / "replay_seed.json").exists())
        with self.assertRaisesRegex(ValueError, "without replay_seed.json"):
            check_replay_seed(self.root, ["r0", "r1"], 0, resuming=True)

    def test_both_ranks_validate_same_initialization_and_only_leader_writes(self):
        paths = ["r0", "r1"]
        check_replay_seed(self.root, paths, 10, resuming=False, write=False)
        self.assertFalse((self.root / "replay_seed.json").exists())
        check_replay_seed(self.root, paths, 10, resuming=False, write=True)
        self.assertEqual(
            json.loads((self.root / "replay_seed.json").read_text()),
            {"robot_dataset_paths": paths, "num_data": 10},
        )
        for leader in (True, False):
            check_replay_seed(self.root, paths, 10, resuming=True, write=leader)
        for changed_paths, limit in ((["r1", "r0"], 10), (paths, 20), (["r0"], 10), ([], 10)):
            with self.subTest(paths=changed_paths, num_data=limit):
                with self.assertRaises(ValueError):
                    check_replay_seed(self.root, changed_paths, limit, resuming=True)


if __name__ == "__main__":
    unittest.main()
