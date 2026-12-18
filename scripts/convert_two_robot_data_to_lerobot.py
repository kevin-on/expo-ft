r"""Build matching LeRobot and online-FT HDF5 datasets from two robots' demos.

Preserve the original converter's image resizing, action assembly and LeRobot
feature conventions without importing its camera/robot dependencies.
Only the selected robot is mirrored across base-frame y=0. This assumes matching
mirrored tool frames and horizontally mirrored side/wrist camera geometry.
Reference views: side right, wrist left. Mirrored views: side left, wrist right.
Output image names retain the original SFT schema, regardless of the input eye.

Example (in the existing SFT/LeRobot environment, from the repository root):
    python scripts/convert_two_robot_data_to_lerobot.py \
        --robot0-dir data/pick_cube_balance/robot0/success \
        --robot1-dir data/pick_cube_balance/robot1/success \
        --mirror-robot 1 --task-config configs/task/pick.py \
        --selection selection_seed3.json --robot0-count 40 --robot1-count 5 \
        --repo-id expo_ft/pick_r0_40_r1_5

Outputs one <repo-id> under HF_LEROBOT_HOME, using saved permutation prefixes.
The same final frames are also saved to <hdf5-root>/<repo-name>/<episode>/traj.hdf5.
--hdf5-root defaults to HF_LEROBOT_HOME/hdf5. No second mirror/resize is applied.
The physical right-hand robot is not inferred from its ID: set --mirror-robot.
Existing output directories are refused. Raw HDF5 files are never modified.
Normalization and SFT are separate steps; neither is launched here.
"""

import argparse
import json
import hashlib
from pathlib import Path
import sys

import h5py
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expo_ft.env.contract import mirror_image, reflect_cartesian_inplace


def load_selection(selection, robot_dirs, counts, mirror_robot):
    """Use saved order, remapping episode IDs to current successful-demo roots."""
    selection = Path(selection)
    saved = json.loads(selection.read_text())
    if saved["mirror_robot"] != mirror_robot:
        raise ValueError("mirror_robot disagrees with saved selection")
    if any(count < 0 for count in counts) or not sum(counts):
        raise ValueError("Episode counts must be nonnegative with a positive total")
    pools = []
    for robot, (directory, count) in enumerate(zip(robot_dirs, counts)):
        ordered = saved["ordered_top50"][f"robot{robot}"]
        if count > len(ordered):
            raise ValueError(f"robot{robot}: requested {count}, selection has {len(ordered)}")
        ids = [Path(path).parent.name for path in ordered]
        if any(not name.isdigit() for name in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"robot{robot}: invalid or duplicate episode IDs")
        root = Path(directory).resolve()
        paths = [(root / name / "traj.hdf5").resolve() for name in ids[:count]]
        for path in paths:
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Missing or out-of-root source episode: {path}")
        pools.append(paths)
    if set(pools[0]) & set(pools[1]):
        raise ValueError("The two robot inputs contain the same source episodes")
    # Alternate while both robots have episodes; append the remaining robot's tail.
    selected = [(robot, pools[robot][i]) for i in range(max(counts))
                for robot in (0, 1) if i < len(pools[robot])]
    return saved, selected


def image_sources(mirror):
    """Physical eyes used by the reference and mirrored robot profiles."""
    if mirror:
        side, wrist = "exterior_image_1_left", "wrist_image_right"
    else:
        side, wrist = "exterior_image_1_right", "wrist_image_left"
    return {"side": side, "wrist": wrist, "horizontal_flip": mirror}


def validate_episode(path, sources):
    """Require physical eye fields; never substitute a model image alias."""
    image_keys = (sources["side"], sources["wrist"])
    with h5py.File(path, "r") as file:
        fields = [
            "saved_observation/cartesian_position", "saved_observation/gripper_position",
            "action/cartesian_velocity", "action/gripper_velocity",
            *(f"saved_observation/{key}" for key in image_keys),
        ]
        for key in fields:
            if key not in file:
                raise ValueError(f"{path}: missing required source view or field {key}")
        count = len(file[fields[0]])
        if count == 0 or any(len(file[key]) != count for key in fields):
            raise ValueError(f"{path}: empty or inconsistent step counts")
        for key in (fields[0], fields[2]):
            if file[key].shape != (count, 6):
                raise ValueError(f"{path}: {key} must contain six values per step")
        for key in image_keys:
            shape = file[f"saved_observation/{key}"].shape
            if len(shape) != 4 or shape[-1] != 3:
                raise ValueError(f"{path}: {key} must contain HWC RGB images")
    return count


def prepare_step_for_sft(step, sources):
    """Return the SFT fields in the reference robot's frame; do not mutate input.

    Reference uses side right/wrist left; mirrored uses flipped side left/wrist right.
    Rotation uses the repository's xyz Euler convention with R' = S R S,
    S = diag(1, -1, 1). The gripper is unchanged. Transform before normalization.
    Only fields consumed by the original converter's Cartesian SFT path are returned.
    """
    obs = step["saved_observation"]
    action = step["action"]
    pose = np.array(obs["cartesian_position"], dtype=np.float32, copy=True)
    velocity = np.array(action["cartesian_velocity"], dtype=np.float32, copy=True)
    side = obs[sources["side"]]
    wrist = obs[sources["wrist"]]
    if sources["horizontal_flip"]:
        reflect_cartesian_inplace(pose)
        reflect_cartesian_inplace(velocity)
        side = mirror_image(side)
        wrist = mirror_image(wrist)
    return {
        "saved_observation": {
            "exterior_image_1_left": side,
            "exterior_image_2_left": side,
            "wrist_image_left": wrist,
            "cartesian_position": pose,
            "gripper_position": obs["gripper_position"],
        },
        "action": {
            "cartesian_velocity": velocity,
            "gripper_velocity": action["gripper_velocity"],
        },
    }


def load_trajectory(path, sources):
    """Read only the raw fields consumed by Cartesian SFT, in saved step order."""
    fields = {
        "saved_observation": (sources["side"], sources["wrist"],
                              "cartesian_position", "gripper_position"),
        "action": ("cartesian_velocity", "gripper_velocity"),
    }
    with h5py.File(path, "r") as file:
        arrays = {group: {key: file[f"{group}/{key}"][:] for key in keys}
                  for group, keys in fields.items()}
    return [{group: {key: values[index] for key, values in entries.items()}
             for group, entries in arrays.items()}
            for index in range(len(arrays["saved_observation"]["cartesian_position"]))]


def resize_image(image):
    return np.array(Image.fromarray(image).resize((320, 180), resample=Image.Resampling.BICUBIC))


def save_final_episode(frames, path, episode_index, fps):
    """Write the exact final frames passed to LeRobot in the online loader schema."""
    from scripts.convert_lerobot_to_hdf5 import IMAGE_KEYS, write_verified_episode

    arrays = {f"saved_observation/{key}": np.stack([frame[key] for frame in frames])
              for key in (*IMAGE_KEYS, "cartesian_position")}
    arrays["saved_observation/gripper_position"] = np.stack(
        [frame["gripper_position"] for frame in frames]).reshape(len(frames))
    actions = np.stack([frame["actions"] for frame in frames])
    arrays["action/cartesian_velocity"] = actions[:, :6]
    arrays["action/gripper_velocity"] = actions[:, 6]
    write_verified_episode(path, arrays, episode_index, fps)


def main(robot0_dir, robot1_dir, mirror_robot, task_config, repo_id, selection,
         robot0_count, robot1_count, hdf5_root=None):
    if mirror_robot not in (0, 1):
        raise ValueError("mirror_robot must be 0 or 1")
    prefix = Path(repo_id)
    if prefix.is_absolute() or ".." in prefix.parts or len(prefix.parts) != 2:
        raise ValueError("repo_id must be a dataset ID such as expo_ft/pick_mixed")
    saved_selection, episode_paths = load_selection(
        selection, (robot0_dir, robot1_dir), (robot0_count, robot1_count), mirror_robot)
    sources = {robot: image_sources(robot == mirror_robot) for robot in (0, 1)}
    lengths = {path: validate_episode(path, sources[robot_id])
               for robot_id, path in episode_paths}

    # LeRobot is needed only for a real conversion; helper tests stay CPU-only.
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
    from client.real_utils.config import load_task_config

    task_cfg = load_task_config(task_config)
    if task_cfg.action_space != "cartesian_velocity" or task_cfg.gripper_action_space != "velocity":
        raise ValueError("This mirror conversion requires Cartesian velocity + gripper velocity actions")
    fps = task_cfg.control_hz
    if fps <= 0 or int(fps) != fps:
        raise ValueError("task control_hz must be a positive integer for LeRobot fps")
    fps = int(fps)
    language_instruction = task_cfg.language_instruction
    hdf5_root = Path(hdf5_root) if hdf5_root is not None else HF_LEROBOT_HOME / "hdf5"
    repo_name = repo_id
    for output_path in (HF_LEROBOT_HOME / repo_name, hdf5_root / repo_name):
        if output_path.exists():
            raise FileExistsError(f"Output already exists; choose a new --repo-id: {output_path}")
    if (HF_LEROBOT_HOME / repo_name).resolve() == (hdf5_root / repo_name).resolve():
        raise ValueError("LeRobot and HDF5 output directories must be different")
    hdf5_path = hdf5_root / repo_name
    hdf5_path.mkdir(parents=True, exist_ok=False)
    print(f"Creating {repo_name}: robot0={robot0_count}, robot1={robot1_count}, fps={fps}")
    # Same Cartesian-state feature schema and writer options as the original converter.
    dataset = LeRobotDataset.create(
        repo_id=repo_name,
        robot_type="panda",
        fps=fps,
        features={
            "exterior_image_1_left": {
                "dtype": "image", "shape": (180, 320, 3),
                "names": ["height", "width", "channel"],
            },
            "exterior_image_2_left": {
                "dtype": "image", "shape": (180, 320, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image_left": {
                "dtype": "image", "shape": (180, 320, 3),
                "names": ["height", "width", "channel"],
            },
            "cartesian_position": {
                "dtype": "float32", "shape": (6,), "names": ["cartesian_position"],
            },
            "gripper_position": {
                "dtype": "float32", "shape": (1,), "names": ["gripper_position"],
            },
            "actions": {
                "dtype": "float32", "shape": (7,), "names": ["actions"],
            },
        },
        image_writer_threads=4,
        image_writer_processes=0,
    )
    try:
        manifest = {
            "repo_id": repo_name,
            "episodes_per_robot": {"robot0": robot0_count, "robot1": robot1_count},
            "selection_file": str(Path(selection).resolve()),
            "selection_sha256": hashlib.sha256(Path(selection).read_bytes()).hexdigest(),
            "shuffle_seeds": saved_selection["shuffle_seeds"],
            "mirror_robot": mirror_robot,
            "mirror": "y reflection; xyz Euler; horizontal flip of selected side and wrist views",
            "image_sources": {f"robot{robot}": source for robot, source in sources.items()},
            "fps": fps,
            "task_config": str(Path(task_config).resolve()),
            "episodes": [],
        }
        for episode_index, (robot_id, episode_path) in enumerate(episode_paths):
            print(f"processing robot{robot_id} traj: {episode_path}")
            trajectory = load_trajectory(episode_path, sources[robot_id])
            if len(trajectory) != lengths[episode_path]:
                raise ValueError(f"Episode changed since validation: {episode_path}")
            final_frames = []
            for step in trajectory:
                step = prepare_step_for_sft(step, sources[robot_id])
                # Same image/state/action assembly as the original Cartesian converter.
                frame = {
                    "exterior_image_1_left": resize_image(
                        step["saved_observation"]["exterior_image_1_left"]),
                    "exterior_image_2_left": resize_image(
                        step["saved_observation"]["exterior_image_2_left"]),
                    "wrist_image_left": resize_image(
                        step["saved_observation"]["wrist_image_left"]),
                    "cartesian_position": np.asarray(
                        step["saved_observation"]["cartesian_position"], dtype=np.float32),
                    "gripper_position": np.asarray(
                        step["saved_observation"]["gripper_position"][None], dtype=np.float32),
                    "actions": np.concatenate([
                        step["action"]["cartesian_velocity"],
                        np.atleast_1d(step["action"]["gripper_velocity"]),
                    ]).astype(np.float32),
                    "task": language_instruction,
                }
                final_frames.append(frame)
                # LeRobot may add/pop dictionary keys while buffering the frame.
                dataset.add_frame(frame.copy())
            dataset.save_episode()
            save_final_episode(final_frames, hdf5_path / str(episode_index) / "traj.hdf5",
                               episode_index, fps)
            manifest["episodes"].append({
                "episode_index": episode_index,
                "robot_id": robot_id,
                "source_hdf5": str(episode_path),
                "source_episode": int(episode_path.parent.name),
                "mirrored": robot_id == mirror_robot,
                "frames": len(trajectory),
            })
        manifest_path = HF_LEROBOT_HOME / repo_name / "meta" / "source_episodes.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        (hdf5_path / "source_episodes.json").write_text(manifest_path.read_text())
        print(f"Saved {repo_name}; source episode manifest: {manifest_path}")
        print(f"Online FT HDF5 episodes: {hdf5_path}")
    finally:
        dataset.stop_image_writer()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot0-dir", required=True, help="robot0 successful-episode directory")
    parser.add_argument("--robot1-dir", required=True, help="robot1 successful-episode directory")
    parser.add_argument("--mirror-robot", type=int, choices=(0, 1), required=True,
                        help="Physical robot whose data should be mirrored into the other robot's frame")
    parser.add_argument("--task-config", default="configs/task/pick.py")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--robot0-count", type=int, required=True)
    parser.add_argument("--robot1-count", type=int, required=True)
    parser.add_argument("--hdf5-root", type=Path, default=None,
                        help="Online FT HDF5 output root (default: HF_LEROBOT_HOME/hdf5)")
    main(**vars(parser.parse_args()))
