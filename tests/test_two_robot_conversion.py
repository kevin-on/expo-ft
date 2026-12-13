"""CPU checks for saved selections, physical camera eyes and model-frame reflection."""

import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import convert_two_robot_data_to_lerobot as conversion


def example_step():
    # Distinct eyes and columns expose wrong-eye selection or vertical flipping.
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    return {
        "saved_observation": {
            "exterior_image_1_left": image.copy(),
            "exterior_image_2_left": image.copy(),
            "exterior_image_1_right": image + 30,
            "wrist_image_left": image + 60,
            "wrist_image_right": image + 90,
            "cartesian_position": np.array([0.4, 0.2, 0.3, 0.6, -0.4, 0.8], dtype=np.float32),
            "gripper_position": np.float32(0.25),
        },
        "action": {
            "cartesian_velocity": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32),
            "gripper_velocity": np.float32(-1),
        },
    }


def xyz_matrix(angles):
    x, y, z = map(float, angles)
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    sx, sy, sz = math.sin(x), math.sin(y), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


class TwoRobotConversionTests(unittest.TestCase):
    def test_saved_selection_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            selection = root / "selection.json"
            saved = {"mirror_robot": 1, "ordered_top50": {"robot0": ["/old/7/traj.hdf5"], "robot1": []}}
            selection.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "Missing"):
                conversion.load_selection(selection, (root / "r0", root / "r1"), (1, 0), 1)
            p = root / "r0/7/traj.hdf5";p.parent.mkdir(parents=True);p.touch()
            _, selected = conversion.load_selection(selection, (root / "r0", root / "r1"), (1, 0), 1)
            self.assertEqual(selected, [(0, p.resolve())])
            for counts in ((0, 0), (-1, 1), (2, 0)):
                with self.assertRaises(ValueError):
                    conversion.load_selection(selection, (root / "r0", root / "r1"), counts, 1)
            with self.assertRaisesRegex(ValueError, "disagrees"):
                conversion.load_selection(selection, (root / "r0", root / "r1"), (1, 0), 0)
            saved["ordered_top50"]["robot0"] *= 2
            selection.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                conversion.load_selection(selection, (root / "r0", root / "r1"), (1, 0), 1)

    def test_mirror_uses_side_left_wrist_right_and_preserves_source(self):
        step = example_step()
        before = copy.deepcopy(step)
        mirrored = conversion.prepare_step_for_sft(step, sources=conversion.image_sources(True))
        obs = mirrored["saved_observation"]
        np.testing.assert_array_equal(obs["exterior_image_1_left"], np.array([
            [[6, 7, 8], [3, 4, 5], [0, 1, 2]],
            [[15, 16, 17], [12, 13, 14], [9, 10, 11]],
        ], dtype=np.uint8))
        np.testing.assert_array_equal(obs["exterior_image_2_left"], obs["exterior_image_1_left"])
        np.testing.assert_array_equal(obs["wrist_image_left"], obs["exterior_image_1_left"] + 90)
        np.testing.assert_allclose(obs["cartesian_position"], [0.4, -0.2, 0.3, -0.6, -0.4, -0.8])
        np.testing.assert_allclose(mirrored["action"]["cartesian_velocity"], [0.1, -0.2, 0.3, -0.4, 0.5, -0.6])
        self.assertEqual(obs["gripper_position"], before["saved_observation"]["gripper_position"])
        self.assertEqual(mirrored["action"]["gripper_velocity"], -1)
        for group in before:
            for key in before[group]:
                np.testing.assert_array_equal(step[group][key], before[group][key])
        self.assertFalse(np.shares_memory(obs["exterior_image_1_left"], step["saved_observation"]["exterior_image_1_left"]))

    def test_reference_uses_side_right_wrist_left_without_flipping(self):
        step = example_step()
        before = copy.deepcopy(step)
        prepared = conversion.prepare_step_for_sft(step, sources=conversion.image_sources(False))
        obs = prepared["saved_observation"]
        np.testing.assert_array_equal(obs["exterior_image_1_left"], before["saved_observation"]["exterior_image_1_right"])
        np.testing.assert_array_equal(obs["exterior_image_2_left"], obs["exterior_image_1_left"])
        np.testing.assert_array_equal(obs["wrist_image_left"], before["saved_observation"]["wrist_image_left"])
        np.testing.assert_array_equal(obs["cartesian_position"], before["saved_observation"]["cartesian_position"])
        np.testing.assert_array_equal(prepared["action"]["cartesian_velocity"], before["action"]["cartesian_velocity"])
        for group in before:
            for key in before[group]:
                np.testing.assert_array_equal(step[group][key], before[group][key])

    def test_pose_and_rotation_action_match_geometric_reflection(self):
        step = example_step()
        mirrored = conversion.prepare_step_for_sft(step, sources=conversion.image_sources(True))
        reflection = np.diag([1, -1, 1])
        before = step["saved_observation"]["cartesian_position"]
        after = mirrored["saved_observation"]["cartesian_position"]
        np.testing.assert_allclose(after[:3], reflection @ before[:3])
        np.testing.assert_allclose(xyz_matrix(after[3:]), reflection @ xyz_matrix(before[3:]) @ reflection, atol=1e-7)
        before_action = step["action"]["cartesian_velocity"]
        after_action = mirrored["action"]["cartesian_velocity"]
        np.testing.assert_allclose(after_action[3:], -reflection @ before_action[3:])

    def test_physical_hdf5_fields_and_missing_source_eye(self):
        with tempfile.TemporaryDirectory(prefix="two-robot-conversion-") as directory:
            path = Path(directory) / "0" / "traj.hdf5"
            path.parent.mkdir()
            step = example_step()
            with h5py.File(path, "w") as file:
                for group, fields in step.items():
                    target = file.create_group(group)
                    for key, value in fields.items():
                        target.create_dataset(key, data=np.asarray(value)[None])
            self.assertEqual(conversion.validate_episode(path, sources=conversion.image_sources(False)), 1)
            self.assertEqual(conversion.validate_episode(path, sources=conversion.image_sources(True)), 1)
            with h5py.File(path, "a") as file:
                del file["saved_observation/wrist_image_right"]
            with self.assertRaisesRegex(ValueError, "wrist_image_right"):
                conversion.validate_episode(path, sources=conversion.image_sources(True))
            self.assertEqual(conversion.validate_episode(path, sources=conversion.image_sources(False)), 1)

    def test_matches_model_frame_and_profile_camera_eyes(self):
        from client.real_utils.model_frame import ModelFrame
        root = Path(__file__).resolve().parents[1]
        for robot in (0, 1):
            profile = json.loads((root / f"configs/robots/robot-{robot}.json").read_text())
            sources = conversion.image_sources(robot == 1)
            self.assertTrue(sources["side"].endswith(profile["side_camera_id"].rsplit("_", 1)[1]))
            self.assertTrue(sources["wrist"].endswith(profile["wrist_camera_id"].rsplit("_", 1)[1]))
            step = example_step()
            physical = dict(step["saved_observation"])
            physical["exterior_image_1_left"] = step["saved_observation"][sources["side"]]
            physical["exterior_image_2_left"] = physical["exterior_image_1_left"]
            physical["wrist_image_left"] = step["saved_observation"][sources["wrist"]]
            model_frame = ModelFrame(profile["model_frame"])
            expected = model_frame.observation(physical)
            actual = conversion.prepare_step_for_sft(step, sources)
            for key in expected:
                np.testing.assert_array_equal(actual["saved_observation"][key], expected[key])
            action = np.r_[step["action"]["cartesian_velocity"], step["action"]["gripper_velocity"]]
            np.testing.assert_array_equal(actual["action"]["cartesian_velocity"], model_frame.action(action)[:6])

    def test_selected_eye_only_episode_uses_physical_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "traj.hdf5"
            for mirror in (False, True):
                sources = conversion.image_sources(mirror)
                step = example_step()
                with h5py.File(path, "w") as file:
                    for group, fields in step.items():
                        for key, value in fields.items():
                            if "image" in key and key not in (sources["side"], sources["wrist"]):
                                continue
                            file.create_dataset(f"{group}/{key}", data=np.asarray(value)[None])
                    file.attrs["image_keys_are_physical"] = True
                self.assertEqual(conversion.validate_episode(path, sources), 1)
                trajectory = conversion.load_trajectory(path, sources)
                self.assertEqual(len(trajectory), 1)
                converted = conversion.prepare_step_for_sft(trajectory[0], sources)
                expected = conversion.prepare_step_for_sft(step, sources)
                for group in expected:
                    for key in expected[group]:
                        np.testing.assert_array_equal(converted[group][key], expected[group][key])
                with self.assertRaisesRegex(ValueError, "missing required source view"):
                    conversion.validate_episode(path, conversion.image_sources(not mirror))


if __name__ == "__main__":
    unittest.main()
