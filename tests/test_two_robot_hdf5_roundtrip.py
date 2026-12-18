"""CPU conversion contract and real PNG/Parquet → HDF5 roundtrip checks."""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client.real_utils.config import load_task_config
from expo_ft.env.droid_utils import process_droid_dataset
from scripts import convert_two_robot_data_to_lerobot as conversion
from scripts.convert_lerobot_to_hdf5 import convert, IMAGE_KEYS
from test_two_robot_conversion import example_step


def write_parquet_fixture(root, episodes, features, fps):
    """Encode captured writer inputs using LeRobot v2.1's PNG/Parquet schema."""
    info = dict(codebase_version="v2.1", features=features, fps=fps,
                total_episodes=len(episodes), total_frames=sum(map(len, episodes)),
                chunks_size=1000, data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    (root / "meta/info.json").write_text(json.dumps(info))
    episode_info, offset = [], 0
    for index, frames in enumerate(episodes):
        columns = {}
        for key in features:
            if key in IMAGE_KEYS:
                values = []
                for frame in frames:
                    buffer = io.BytesIO()
                    Image.fromarray(frame[key]).save(buffer, format="PNG")
                    values.append(dict(bytes=buffer.getvalue(), path=None))
                columns[key] = pa.array(values, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
            else:
                columns[key] = pa.array([frame[key].tolist() for frame in frames],
                                        type=pa.list_(pa.float32()))
        columns.update(episode_index=np.full(len(frames), index), frame_index=np.arange(len(frames)),
                       index=np.arange(offset, offset + len(frames)))
        path = root / info["data_path"].format(episode_chunk=0, episode_index=index)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), path)
        episode_info.append(dict(episode_index=index, length=len(frames)))
        offset += len(frames)
    (root / "meta/episodes.jsonl").write_text("".join(json.dumps(ep) + "\n" for ep in episode_info))


class TwoRobotHdf5RoundtripTests(unittest.TestCase):
    def test_conversion_inputs_manifest_and_exact_hdf5_export(self):
        with tempfile.TemporaryDirectory(prefix="two-robot-roundtrip-") as directory:
            root = Path(directory)
            for robot in (0, 1):
                for episode in range(2):
                    path = root / f"robot{robot}/{episode}/traj.hdf5"
                    path.parent.mkdir(parents=True)
                    steps = []
                    for index in range(2 + episode + robot):
                        step = example_step()
                        for key, value in step["saved_observation"].items():
                            if "image" in key:
                                step["saved_observation"][key] = value + robot * 20 + episode * 5 + index * 3
                        # Values require the existing float32 output boundary, without intermediate float16 loss.
                        step["saved_observation"]["cartesian_position"] = np.array(
                            [.123456789, .234567891, .345678912, .456789123, .567891234, .678912345]) + index
                        step["action"]["cartesian_velocity"] = step["saved_observation"]["cartesian_position"] / 7
                        steps.append(step)
                    with h5py.File(path, "w") as file:
                        file.attrs["image_keys_are_physical"] = True
                        for group, fields in steps[0].items():
                            for key in fields:
                                file.create_dataset(f"{group}/{key}", data=np.stack([s[group][key] for s in steps]))

            task = root / "task.py"
            task.write_text('from types import SimpleNamespace\ndef get_config():\n'
                            '    return SimpleNamespace(action_space="cartesian_velocity", '
                            'gripper_action_space="velocity", control_hz=10, language_instruction="test pick")\n')
            config = load_task_config(str(task))
            with self.assertRaisesRegex(ValueError, "robot1/0/traj.hdf5.*image_keys_are_physical=True"):
                process_droid_dataset(root / "robot1", config)

            selection = root / "selection.json"
            selection.write_text(json.dumps({"mirror_robot": 1, "shuffle_seeds": {"robot0": 3, "robot1": 4},
                "ordered_top50": {f"robot{r}": [f"/old/robot{r}/{i}/traj.hdf5" for i in (1, 0)] for r in (0, 1)}}))
            for robot1_count in (0, 1, 2):
                count = 2 + robot1_count
                repo_id = f"test/tiny_{count}"
                dataset_root = root / "lerobot" / repo_id
                episodes, current = [], []
                writer_options = {}

                class RecordingWriter:
                    @classmethod
                    def create(cls, **kwargs):
                        writer_options.update(kwargs)
                        (dataset_root / "meta").mkdir(parents=True)
                        return cls()

                    def add_frame(self, frame):
                        self.assert_frame(frame)
                        current.append(frame.copy())
                        frame.pop("task")  # Match the real writer's allowed dictionary mutation.

                    def assert_frame(self, frame):
                        for key in IMAGE_KEYS:
                            assert frame[key].shape == (180, 320, 3) and frame[key].dtype == np.uint8
                        assert frame["cartesian_position"].shape == (6,)
                        assert frame["gripper_position"].shape == (1,)
                        assert frame["actions"].shape == (7,)
                        for key in ("cartesian_position", "gripper_position", "actions"):
                            assert frame[key].dtype == np.float32

                    def save_episode(self):
                        episodes.append(current.copy())
                        current.clear()

                    def stop_image_writer(self):
                        pass

                module = ModuleType("lerobot.common.datasets.lerobot_dataset")
                module.HF_LEROBOT_HOME = root / "lerobot"
                module.LeRobotDataset = RecordingWriter
                with patch.dict(sys.modules, {module.__name__: module}):
                    conversion.main(root / "robot0", root / "robot1", 1, str(task), repo_id,
                                    selection, 2, robot1_count, hdf5_root=root / "direct")
                replay = process_droid_dataset(root / "direct" / repo_id, config)
                np.testing.assert_array_equal(
                    [row["actions"] for row in replay],
                    [frame["actions"] for episode in episodes for frame in episode],
                )
                write_parquet_fixture(dataset_root, episodes, writer_options["features"], writer_options["fps"])
                manifest_text = (dataset_root / "meta/source_episodes.json").read_text()
                self.assertEqual(manifest_text, (root / "direct" / repo_id / "source_episodes.json").read_text())
                manifest = json.loads(manifest_text)
                report = convert(dataset_root, root / f"exported_{count}")
                self.assertEqual(report["episodes"], count)
                self.assertEqual(report["frames"], sum(e["frames"] for e in manifest["episodes"]))
                expected_robots = {0: [0, 0], 1: [0, 1, 0], 2: [0, 1, 0, 1]}[robot1_count]
                self.assertEqual([e["robot_id"] for e in manifest["episodes"]], expected_robots)
                self.assertEqual([e["source_episode"] for e in manifest["episodes"] if e["robot_id"] == 0], [1, 0])
                self.assertEqual([e["mirrored"] for e in manifest["episodes"]], [r == 1 for r in expected_robots])
                self.assertEqual(manifest["episodes_per_robot"], {"robot0": 2, "robot1": robot1_count})
                for robot in (0, 1):
                    self.assertEqual(manifest["image_sources"][f"robot{robot}"], conversion.image_sources(robot == 1))
                expected_keys = {
                    "saved_observation/exterior_image_1_left", "saved_observation/exterior_image_2_left",
                    "saved_observation/wrist_image_left", "saved_observation/cartesian_position",
                    "saved_observation/gripper_position", "action/cartesian_velocity", "action/gripper_velocity",
                }
                for index, entry in enumerate(manifest["episodes"]):
                    with h5py.File(entry["source_hdf5"]) as source:
                        sign = np.ones(6, dtype=np.float32)
                        if entry["mirrored"]:
                            sign[[1, 3, 5]] = -1
                        np.testing.assert_array_equal(episodes[index][0]["cartesian_position"],
                            source["saved_observation/cartesian_position"][0].astype(np.float32) * sign)
                        np.testing.assert_array_equal(episodes[index][0]["actions"][:6],
                            source["action/cartesian_velocity"][0].astype(np.float32) * sign)
                    with h5py.File(root / "direct" / repo_id / str(index) / "traj.hdf5") as direct, \
                         h5py.File(root / f"exported_{count}/{index}/traj.hdf5") as exported:
                        self.assertEqual(dict(direct.attrs), dict(exported.attrs))
                        keys = set()
                        direct.visititems(lambda key, obj: keys.add(key) if isinstance(obj, h5py.Dataset) else None)
                        self.assertEqual(keys, expected_keys)
                        for key in sorted(keys):
                            self.assertEqual(direct[key].dtype, exported[key].dtype)
                            np.testing.assert_array_equal(direct[key][:], exported[key][:])
                with self.assertRaises(FileExistsError):
                    convert(dataset_root, root / f"exported_{count}")
                info_path = dataset_root / "meta/info.json"
                info = json.loads(info_path.read_text())
                info["features"]["actions"]["dtype"] = "float64"
                info_path.write_text(json.dumps(info))
                with self.assertRaisesRegex(ValueError, "precision"):
                    convert(dataset_root, root / "bad_precision")


if __name__ == "__main__":
    unittest.main()
