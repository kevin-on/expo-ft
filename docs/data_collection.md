# Robot demonstration collection

Run workstation commands from the EXPO repository root with `client/.venv`
active. Start the [NUC launcher](multi_robot.md#robot-servers) for the selected
arms and wait for `Ready`. The WS robot profiles
select server ports, SpaceMouse paths, camera serials/eyes and model-frame transforms.
The task's `robot_workspaces[str(robot_id)]` supplies bounds and reset joints;
`camera_kwargs` supplies capture parameters: pick uses 1080p side / 720p wrist
at 15 FPS; dynamic pick uses 720p for both at 30 FPS. A robot profile is required.
Only one process can own a camera; close rollout clients or camera viewers before
starting collection on those cameras. Collection does not need a learner or GPU.

## Collect episodes

Use one terminal per robot. Each collector checks its cameras and opens
its SpaceMouse before attaching to the running controllers. Check the
[device assignments](multi_robot.md#device-checks) after a USB change.

```bash
ROBOT_ID=0 NUM_EPISODES=15 bash scripts/pick/collect_data.sh --keep-vertical
ROBOT_ID=1 NUM_EPISODES=15 bash scripts/pick/collect_data.sh --keep-vertical
```

The default output is `data/pick_cube_balance/robotN/success/ID/traj.hdf5`.
`SAVE_ROOT=/path/to/robotN` overrides each robot's root. `NUM_EPISODES` counts
successful episodes; zero or a negative value runs until stopped. The
`dynamic_pick/collect_data.sh` launcher accepts the same settings and defaults to
25 successful episodes under `data/dynamic_pick/robotN`.

Both supplied profiles explicitly set `record_camera: null`: all four configured
cameras serve side/wrist observations, so there is no dedicated HQ recorder.
Serial `29838012` is robot1's side camera. Normal side/wrist MP4 recording
remains enabled. To use the optional HQ recorder, set `record_camera` in that
robot's profile to an additional camera's bare serial and use a task with
`record_fps` set (dynamic pick by default). Recording resolution, FPS and
post-roll are task parameters. Keep the extra serial outside `camera_serials`
and distinct from every robot's observation and recording cameras; the HQ
recorder opens it separately. A recording camera that
matches the same environment's side/wrist camera is rejected before hardware
initialization.

For other tasks, invoke the collector directly:

```bash
python -m client.collect_data --task_config configs/task/pick.py \
  --robot_config configs/robots/robot-0.json --save_root /data/pick/robot0 \
  --num_episodes 15 --keep-vertical
```

Focus the corresponding terminal: `1` marks success, `D` or `2` discards the
current attempt and resets, and Ctrl+C exits. No Enter is needed. Discard waits
for accepted writes to finish, closes the files, removes that attempt's temporary
directory, then resets. It does not delete earlier successful episodes. A hotkey
cannot interrupt an already running hardware or storage operation.

`--keep-vertical` keeps tool +Z toward base -Z, using the yaw measured after each
reset. Mouse rotation is ignored; XYZ and gripper inputs remain active. The saved
action includes the vertical correction and the environment's bounds handling.
Collection ignores the task's episode step limit; detector/manual outcomes end
attempts. `--test_detector` saves nothing and continues checking after a detector
verdict; use D/2 to reset.

Raw observations and actions remain in physical robot coordinates. HDF5 image
keys identify physical camera eyes. By default `--save_right_images=true` captures
and saves both eyes of side and wrist; `--save_right_images=false` requests only
the profile-selected eye. For the supplied profiles these are robot0 side right /
wrist left and robot1 side left / wrist right. Selected right images are stored
under `*_right`, not relabeled as left. Camera selection is recorded in HDF5
attributes. `exterior_image_2_left` remains a schema alias, not a third camera.

The same capture thread as in rollouts prepares RGB images
for every requested eye. The same post-reset freshness checks apply. A single
bounded worker writes paired HDF5 rows and MP4s in order. It waits for storage
when the queue fills and aborts collection on write failure.
HDF5 images use the task's `image_size`. MP4s default to 320×180,
with `--video_save_width`, `--video_save_height`, and `--video-encoder-threads`
available. MP4s are under `success/ID/recordings/MP4/`, one per saved physical
view. The duplicate `exterior_image_2_left.mp4` is omitted. Playback follows
the task's configured `control_hz`. The terminal and HDF5 report `recorded_fps`
from actual action intervals, excluding reset and finalization. There is no
empty `images/` directory.

## Teleop and camera alignment

Teleop uses no cameras and performs no initial joint reset. `--keep-vertical`
starts active orientation correction immediately, even without mouse input.
Start the NUC session before opening teleop.

```bash
python -m client.teleop_spacemouse \
  --robot-config configs/robots/robot-0.json \
  --task-config configs/task/pick.py --measure-bounds

python -m client.teleop_two_robots \
  --robot0-config configs/robots/robot-0.json \
  --robot1-config configs/robots/robot-1.json \
  --task-config configs/task/pick.py --keep-vertical --use-bounds
```

`--task-config` defaults to `configs/task/pick.py` in both teleop tools and
camera alignment. Single-robot `r` + Enter resets to the task workspace's joints.
In two-robot teleop, `0` mirrors robot0's pose onto robot1, `1` mirrors robot1
onto robot0, `r` resets
robot0, `t` resets robot1, and `q` exits. Release the SpaceMouse before resuming
control after a reset/mirror move. `--measure-bounds` reports physical-base XYZ;
`--use-bounds` limits two-robot teleop targets and rejects outside mirror targets,
but does not constrain joint reset trajectories. Standalone teleop holds the
gripper when buttons are released; collection opens it on release.

On the workstation desktop, camera alignment opens independent side/wrist
windows with physical-eye selection, mirror toggles and adjustable overlays:

```bash
python scripts/align_cameras.py --task-config configs/task/pick.py
python scripts/align_cameras.py --dataset-root /data/pick
```

The optional dataset root contains `robot0/success/ID/traj.hdf5` and
`robot1/success/ID/traj.hdf5`. Episode/frame controls compare stored stereo views
with live frames. Both physical eyes must be present for dataset references;
collect with the default stereo setting for this use. `--check-reference` with
`--dataset-root` validates references without opening cameras. `--side-only` or
`--wrist-only` limits opened cameras; `--fps` and `--flip` override preview
defaults. The viewer reads capture settings from the task and eye/mirror settings
from the profiles, can apply configured crops to live previews, and never rewrites JSON.
Esc or closing a window releases cameras. It does not connect to robot controllers.

## Convert to model coordinates

Use the server/SFT environment with the repository's pinned LeRobot v2.1
installation. The two-robot converter writes both a LeRobot dataset for SFT and
matching HDF5 episodes for online replay. Convert raw collection data exactly once:

```text
physical HDF5
  → select physical side/wrist eyes
  → reflect the specified robot's images, pose and velocity
  → resize RGB to 320×180 and assemble float32 state/actions
  → LeRobot + matching model-coordinate HDF5
```

`--mirror-robot` explicitly identifies the reflected robot. The supplied layout
uses `1`: reference side right / wrist left, mirrored side left / wrist right.
The converter uses the saved selection and these eye conventions independently
of the current robot profiles. It flips both images horizontally and reverses
Cartesian Y/roll/yaw signs for the mirrored robot, preserving gripper values.
Missing required physical eyes are rejected.

Supply an existing selection JSON to preserve experiment ordering. For a manually
chosen set of two episodes per robot, `selection.json` can contain:

```json
{
  "mirror_robot": 1,
  "shuffle_seeds": null,
  "ordered_top50": {
    "robot0": ["0/traj.hdf5", "1/traj.hdf5"],
    "robot1": ["0/traj.hdf5", "1/traj.hdf5"]
  }
}
```

`ordered_top50` is the existing field name; lists need not contain 50 episodes.
The converter uses each path's numeric parent directory as the episode ID and
resolves it under the supplied robot root. Counts take prefixes of those saved
lists; robot episodes alternate while both lists have entries, then the remaining
tail follows. No random selection is generated by the converter.

```bash
python scripts/convert_two_robot_data_to_lerobot.py \
  --robot0-dir data/pick_cube_balance/robot0/success \
  --robot1-dir data/pick_cube_balance/robot1/success \
  --mirror-robot 1 --task-config configs/task/pick.py \
  --selection selection.json --robot0-count 2 --robot1-count 2 \
  --repo-id expo_ft/pick_two --hdf5-root /data/model_hdf5
```

LeRobot is written under `$HF_LEROBOT_HOME/expo_ft/pick_two`, and replay episodes
under `/data/model_hdf5/expo_ft/pick_two/ID/traj.hdf5`. With no `--hdf5-root`, the
latter defaults to `$HF_LEROBOT_HOME/hdf5`. Both outputs record the source episode
manifest, selection hash and eye/reflection settings. Existing output directories
are refused. Images, state and actions in the HDF5 export are verified against
the same final arrays sent to LeRobot. Raw input files are unchanged.

To export an already converted LeRobot dataset separately, without another
reflection, resize or normalization:

```bash
python scripts/convert_lerobot_to_hdf5.py \
  --dataset /path/to/lerobot/expo_ft/pick_two --output /data/exported_hdf5
```

This exporter supports LeRobot v2.1 image datasets, verifies episode/frame order
and decoded RGB/state/action values, and requires PyArrow, Pillow, NumPy and h5py.
It does not need LeRobot/Torch or robot SDKs. Compute normalization and run SFT on
the converted dataset using the [multi-robot training setup](multi_robot.md#training).
