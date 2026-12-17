# Multi-robot EXPO-FT

`train_multi_robot.py` runs one EXPO-FT learner with a separate online replay
buffer for each robot. Each WS connection collects one episode per round. Robots step
independently; inference calls share one lock and advance one agent RNG.
All episodes finish before replay insertion, updates, or checkpointing. One
robot uses the same path as two robots.

The original single-robot entrypoints and learning/replay implementations remain
available. This entrypoint supports ordinary EXPO-FT (`delay=0`) on one process,
including multiple local GPUs. It has no remote learner, policy transfer, or
real-time chunking mode.

The EXPO inference cache omits optimizer state and reuses frozen actor weights
after updates. Trainable actor weights and the other inference parameters are
refreshed; parameter dtypes and compute precision are unchanged.

## Responsibility and data flow

- WS and NUC read the same `configs/robots/robot-N.json`. The NUC uses the RPC
  port, arm IP and port, and gripper device and port. WS uses the RPC address,
  cameras, bounds, reset joints, SpaceMouse and coordinate transforms.
- Each rollout worker owns one environment, action plan and episode. It returns
  complete transitions with the **executed** action and its subsequent outcome.
  Human takeover discards that robot's plan. When control returns to the
  policy, the worker adds the release poll's reward to the last human action
  and transfers its terminal flag and mask if the episode ended. The poll
  adds no replay row. Ordinary zero actions from humans or the policy stay in replay.
- The driver alone manages agent state, replay insertion, updates and saving.
  Each complete episode enters its robot's buffer, so action chunks and
  next observations stay on that robot.
  The next physical resets run alongside updates. All resets and GPU updates
  finish before workers read fresh initial observations for the next round.
  The final round starts no extra reset.

Camera side/wrist flips and Cartesian reflection are explicit in each robot
profile, independent of port or connection order. Supplied robot0 uses no
reflection; robot1 reflects images and Cartesian Y/roll/yaw. GPU observations
and replay actions are already in model coordinates. Demonstrations and SFT
normalization must use the same convention; this trainer does not convert them.

## Workstation setup

Use `kevin-on/droid` and `kevin-on/openpi`, both on `multi-robot-v2`.
The DROID branch starts at `pd-perry/droid` main `04b7551`. Its camera
buffer, per-robot routing and NUC launcher are required. Install the ZED SDK
and [configure HID access](../README.md#setup) first. From the EXPO root,
link the sibling checkouts if the paths are absent.

```bash
ln -s ../../droid-multi-robot-v2 client/droid
ln -s ../../../../openpi-multi-robot-v2 expo_ft/agents/vla/openpi
uv sync --project client --python 3.11 --locked --inexact
bash client/install_pyzed.sh  # fresh environment or SDK change only
source client/.venv/bin/activate
python -c 'import droid, pyzed.sl, pyspacemouse; print(droid.__file__, pyzed.sl.Camera.get_sdk_version())'
```

The client lock includes Cython for the separately installed pyzed wheel
and ipywidgets for Open3D. Keep `--inexact` on subsequent syncs to preserve
pyzed. Verify the printed DROID path points to the intended checkout.

The robot JSONs configure side capture at 1080p and wrist at 720p, both at 15 FPS.
During training/evaluation, only the eye named by each `side_camera_id` /
`wrist_camera_id` is retrieved:
robot0 uses side right / wrist left; robot1 uses side left / wrist right.
No ROI cropping is enabled. Demonstration collection defaults to both eyes;
see [data collection, teleop and conversion](data_collection.md).
The supplied profiles set `record_camera: null` to prevent task-level HQ camera
settings from acquiring another robot's observation camera. Optional dedicated
HQ recording is configured separately in the robot profile, as described there.

The capture thread runs at up to the slowest active camera's configured FPS.
With a robot profile, it converts each requested eye to RGB and resizes it to
the task's image size. DROID publishes the native and prepared images together
in one latest snapshot. DROID fixes the maximum frame age at
250ms and the wait timeout at 10 seconds; there are no robot-profile buffer
settings or enable/disable options. After physical reset, every camera's SDK
frame timestamp must also be later than reset completion. Reads wait for a
fresh snapshot until the timeout; capture errors propagate.
Freshness uses the SDK's `*_frame_received` timestamps in host epoch time,
not buffer publication time or the heuristic `*_estimated_capture`. This checks
SDK frame reception after reset, not the sensor's exposure time.
Each observation reads the current robot state and reuses the prepared images.
Episode videos retain the selected native frames without another copy.
Camera reconfiguration and closure wait for in-flight reads.

### Joint checks for training and evaluation

Run matching WS and GPU code. With fixed resets (`reset_random=False`), WS checks
all seven joints against the profile's `reset_joints` after reset, before the
first observation and before the pick success drop. An error above
`reset_joint_tolerance_rad` (default 0.1) triggers one joint-only retry.
Recovery at start cancels that start before recording or inference. Start
again manually, or let auto mode recheck. Invalid telemetry, a failed retry
or immediate drift after recovery leaves that robot BLOCKED.

Use `r` / `t` to reset a BLOCKED slot, including in auto mode. Peers can
finish independently. Headless training then stops without applying the
incomplete round. Demonstration collection keeps its ordinary reset.

### Robot servers

Keep the same `configs/robots/robot-N.json` on the GPU, WS and NUC. Verify
the arm IP, ports, gripper device, bounds and reset joints before use.
The NUC uses the DROID branch above with Polymetis from
[kevin-on/fairo `multi-robot` at `7258138`](https://github.com/kevin-on/fairo/tree/7258138e2460dae53d5a5ae204b4aa63f9d16f54/polymetis).
After building Polymetis, check both the Python import and native binaries
from the DROID root in its environment. Compare hashes with the intended build.

```bash
export DROID_PYTHON="$(command -v python)"
git submodule status droid/fairo
"$DROID_PYTHON" -c 'import droid, polymetis; print(droid.__file__, polymetis.__file__)'
build=$("$DROID_PYTHON" -c 'from polymetis.utils.data_dir import BUILD_DIR; print(BUILD_DIR)')
sha256sum "$build/run_server" "$build/franka_panda_client"
ldd "$build/run_server" | grep libtorch_server_ops
```

For one or both arms, run **one** launcher on the eight-CPU NUC. It changes
host CPU and IRQ assignments for the session. Review the companion DROID
`docs/software-setup/host-installation.md` prerequisites first. Pass only the
selected JSON for one arm. Adjust the EXPO path for your checkout.

```bash
robots=../expo-ft/configs/robots
scripts/server/launch.sh --robot-type panda --control-config config/control/experiment.json \
  --robot-config "$robots/robot-0.json" "$robots/robot-1.json"
```

Wait for `Ready`. The launcher owns the controllers until Ctrl+C and keeps
them running across WS reconnects. It prompts for sudo or uses
`DROID_SUDO_PASSWORD`. The robot type selects `config/panda` or `config/fr3`.
The EXPO control profile uses 15 Hz IK, a 4 s maximum move, gripper speed
0.05 and force 0.1. The task sets rollout Hz.

Profile-based teleop, collection, training and eval attach by default.
Use `--launch-controllers` only with a standalone DROID server when the WS
should start or restart controllers. Original collection and rollout commands
without a robot profile keep their existing controller startup behavior.

From two terminals on the WS, using the client environment:

```bash
python -m client.run_client --host GPU_HOST --port 8102 \
  --config-task-path configs/task/pick.py \
  --robot-config configs/robots/robot-0.json

python -m client.run_client --host GPU_HOST --port 8103 \
  --config-task-path configs/task/pick.py \
  --robot-config configs/robots/robot-1.json
```

### Device checks

WS loads the selected profile at startup. Restart after edits. Set
`robot_server_ip` and `robot_server_port` in each profile. Keep the
`robot-N.json` files together so collection and rollout can reject duplicate
RPC endpoints, explicit SpaceMouse paths and camera serials (including HQ).
Only the selected robot's devices need to be connected.

At environment creation the GPU sends the expected robot ID, side and wrist
IDs (serial plus eye), task language, control rate, action spaces and episode
limit. WS checks these before opening devices. Use matching GPU and client
versions. Collection and rollout also check that the required ZEDs report
`AVAILABLE` before connecting to the robot.

R0 uses `/dev/hidraw0`. R1 uses `/dev/hidraw4` with `spacemouse_model` set to
`SpaceMouse Wireless` because the USB ID identifies the Universal Receiver.
Check the paths after reconnecting USB devices. Teleop, collection and
intervention open the selected HID before connecting to the robot. Set
`"enable_spacemouse": false` in a WS robot profile for policy-only training.
Profile eval never opens a mouse. Collection always needs one.
Collection and training check the first nonblocking read before robot setup.
A read error or a nonzero axis held without fresh axis reports for over one
second stops collection or the training round. Idle and button-only states
do not time out.

## Training

Use the accompanying `openpi-multi-robot-v2` worktree on the learner. Its
`multi-robot-v2` branch starts at `pd-perry/openpi` `expo_ft`, commit
`46407a41183b037313a383ff679683f2773b766d`; `origin` remains `kevin-on/openpi`.
Its SFT recipe saving/restoration and omitted-camera settings are required
by this trainer. Before installing the learner dependencies from the root
README, link it if OpenPI is not installed:

```bash
ln -s ../../../../openpi-multi-robot-v2 expo_ft/agents/vla/openpi
```

Run from the repository root in the learner environment:

```bash
python train_multi_robot.py \
  --run_name=pick-two --output_dir=/path/to/runs \
  --robot_dataset_path=/path/to/robot0_20/hdf5/expo_ft/robot0_dataset \
  --robot_dataset_path=/path/to/robot1_20/hdf5/expo_ft/robot1_dataset \
  --offline_ratio=0 --num_data=0 \
  --config=configs/model/multi_robot_pi_config.py \
  --config.initial_sft_checkpoint=/path/to/sft/checkpoints/20000 \
  --config_task=configs/task/pick.py \
  --num_robot=2 --client_port=8102 \
  --num_updates=3 --warmup_episodes=10 \
  --batch_size=64 --utd_ratio=20 --replan_steps=8 \
  --replay_capacity=20000 --max_steps=20000 --checkpoint_interval=10000
```

`initial_sft_checkpoint` is a full SFT step directory containing `params/`,
`assets/config.json` (the SFT config recipe), and
`assets/<asset_id>/norm_stats.json`. Actor and replay use the saved model,
action horizon, freeze filter, image settings, preprocessing and normalization.
The recipe must reproduce the saved settings with the installed OpenPI source.
SFT must use Cartesian pose plus gripper state and 7D actions in the same model
coordinates as the demonstrations and online observations. Training and evaluation
require `action_space=cartesian_velocity` and `gripper_action_space=velocity`.
See the companion OpenPI
[EXPO SFT example](https://github.com/kevin-on/openpi/blob/multi-robot-v2/examples/droid/README_train.md#expo-multi-robot-sft)
for normalization, training and optional camera omission. Bare weight
directories and compact checkpoints are not supported by this config.

Online Pi optimization is configured separately in `multi_robot_pi_config.py`:
constant `pi05_learning_rate=2.5e-5`, AdamW with b1=0.9, b2=0.95, eps=1e-8,
weight decay=1e-10 and gradient clipping=1.0, without EMA. These are the previous
EXPO defaults; the SFT optimizer and schedule are not inherited. The saved model
dtype and existing frozen/trainable parameter dtype handling are preserved.
The original `expo_ft_pi_config.py` and its
single-robot commands still use the separate preset/weight/assets settings.

For multi-robot training and evaluation, WS checks that the profile's
`robot_id` matches the GPU's expected ID for `client_port + robot_id` before
opening hardware. Single-robot training accepts either ID on `client_port` and checks the camera
views against the GPU profile for that ID.
To train only robot1 with the WS commands above, use `--num_robot=1 --client_port=8103`
and pass only robot1's demo path.

### Demonstrations and replay

Pass one `--robot_dataset_path` per connection in ascending port order, with
`offline_ratio=0`. Each path points to a directory of numbered, model-frame
HDF5 episodes. `num_data` limits episodes **per path** (0 loads all). For
example, `num_data=20` with two full datasets seeds 20 episodes per robot.
The SFT checkpoint can still use the combined dataset.

Alternatively, pass a single `--dataset_path`. With `offline_ratio=0` this seeds
only the first robot. With a positive ratio, demos go into a separate offline
buffer of the same capacity and supply that fraction of each batch. A ratio
of 1 samples only demos. The two path options are mutually exclusive.

`--replay_capacity` is required and counts transitions **per robot**, including
seeded demos. Each robot overwrites its own oldest rows when full. To retain
all demos, allow room for that robot's demos and online transitions through
the final round.

Online samples are drawn with replacement. Each robot's share is proportional
to its eligible start rows (`max(0, len(buffer) - replan_steps)`). Success-only
actor sampling counts just successful starts in that range. The samples are
shuffled together before the learner update.

Scheduling is explicit:

- `num_updates=K` means **K calls per eligible round**, for any robot count.
  `utd_ratio` is handled inside each update; `num_updates=0` disables updates.
- Warmup counts completed online episodes **per robot**, including this round.
  With two robots, `warmup_episodes=10` permits updates after round 10 (20 total
  episodes). Values 0 and 1 permit updates after the first round. Updates also require
  at least `batch_size` collected online transitions. When sampling online,
  at least one robot buffer must have more than `replan_steps` rows.
  No warmup backlog accrues.
- `max_steps` and checkpoint numbers count online replay transitions across
  robots, excluding demos and release polls. The last round finishes even
  if it crosses the limit.

Logs report each robot's measured control Hz roughly once per second
and at episode end. This rate uses action-dispatch intervals, including inference,
observation and RPC time, excluding reset/update waits. A one-action episode has
no measured interval. WandB receives episode Hz, round/update counts, per-slot
success, episode lengths and human intervention rates.
`robotN/had_intervention` and `robotN/success_without_intervention` are episode
0/1 indicators. Their `training/` counterparts average those indicators across
the current round (0, 0.5 or 1 with two robots). `training/intervention_rate`
is total human-controlled steps divided by total control steps in that round.
Control Hz, episode length and intervention rates include release polls.
Set `WANDB_MODE=disabled` for local-only runs. Videos use the
WS-side path `<output_dir>/<run_name>/videos/robotN/episode_0001/`.
That path must be writable on the WS, even if the machines have separate disks.
Each robot's episode number matches the training round. Resume continues from
the checkpoint. If a directory already exists, WS appends a unique suffix to
the new directory and leaves the existing video intact.
Profile clients save `side.mp4` and `wrist.mp4` at their native capture resolutions,
before policy resize or reflection. Encoding runs in a background worker with
bounded pending work and two FFmpeg threads; shutdown finishes outstanding saves.
If encoding falls behind, the next completed episode waits for the prior save
instead of accumulating an unbounded queue. Training and evaluation observation
videos play at the task's configured `control_hz` (10 FPS for pick, 30 FPS for
dynamic pick). A dedicated HQ camera uses its own `record_fps`.

### Interactive training

Training starts automatically by default. Add `--rollout_dashboard --rollout_mode=manual`
to the training command in an interactive terminal (`ssh -tt`, `srun --pty`).
Use `--rollout_dashboard` alone for an automatic start with the same controls.
Logs go to `<output_dir>/<run_name>/rollout.log` unless you set `--rollout_log`.

- `0` / `1` start one READY slot. Space starts all READY slots. With one WS
  connection use `0`, even if the connected profile is robot1.
- `r` / `t` reset a READY or BLOCKED slot. A reset adds no episode.
- `D` / `F` discard the active attempt on slot 0 / 1 and switch training to
  manual. That slot deletes its video, resets and waits for a new start in the
  same round with the same policy. Its peer continues or stays DONE. Discarded
  attempts contribute no replay rows, metrics or checkpoint steps.
- `m` toggles manual/auto. Auto starts waiting robots. Running episodes continue.
- `q` or loss of terminal input stops training without requesting a checkpoint.
  An incomplete round is dropped.
  An RPC already executing on the workstation can still finish.

Both dashboards accept Korean two-set keys (`ㅇ/ㄹ` discard, `ㄱ/ㅅ` reset,
`ㅂ` quit, `ㅡ` toggle training mode). Training ignores escape sequences and
bracketed paste.

Each robot contributes one accepted episode per round. A finished robot waits in DONE for its peers.
The next round starts only after all resets, updates and saving finish.
Live Hz uses up to ten recent step intervals, including human control and the
wait for the next step. The step counter includes release polls. The live
transition total counts only rows going into online replay. Resume rebuilds
per-robot totals and the last verdict through the restored checkpoint.
`Policy` shows the aggregate transition count at the last online update.
It stays at zero during warmup or with `--num_updates=0`, including after resume.

## Checkpoints and failures

Training stops if an executed action returned by WS or a metric from any
`agent.update()` contains NaN or Inf. The failed round is never saved.

After each round's updates, `episodes/ROUND.pkl` stores that round's complete
episodes; `episodes/step-STEPS.json` stores counters and sampling RNGs at the
aggregate transition count. These records are saved even during warmup.
Model checkpoints are numbered by **aggregate transitions**. With the default
`checkpoint_interval=10000`, a round crossing 10,000 and ending at 10,180 saves
checkpoint `10180`. A round crossing multiple thresholds still saves once.
The final round also saves; zero disables interval saves. Model saves finish
before the next round. Both episode records and model checkpoints are required
to resume.

To request a checkpoint after the current round's updates, create
`<output_dir>/<run_name>/checkpoints/save.request`. For the example above:

```bash
touch /path/to/runs/pick-two/checkpoints/save.request
```

This also works with `checkpoint_interval=0`. The trainer removes the request
and logs confirmation only after saving completes, then continues training.
Manual saves do not shift the periodic transition thresholds.

Repeat the training command with `--resume` and the same learning/model/task
settings. For runs initialized with `initial_sft_checkpoint`, `settings.json`
records the resolved SFT config and the SHA-256 of the declared `norm_stats.json`.
Resume and EXPO evaluation reject missing or mismatched records, including
older runs that lack this information.

Resume checks each physical robot's side and wrist serials and eyes against
`camera_views` in `settings.json`. For a single slot, the first completed round
records only the connected robot. Resume requires that same robot even if its
port changes. Runs without this record cannot resume.

Resume also requires the same demo paths in the same order, `num_data`, and
per-robot capacity. Older shared-buffer runs cannot resume here. The driver
reloads demos, restores complete rounds to each robot's buffer, and restores
the model and RNGs for robot selection, replay and offline mixing. Sampling
is on demand, with no prefetched batches left at checkpoint time. New rounds
replace records after the checkpoint. `max_steps`, output location, connection address,
RPC timeout and checkpoint cadence may change.

A disconnect, RPC timeout or rollout exception aborts the round and closes the
connections. It does not silently recreate an environment and splice a reset
into an episode. Partial rounds are not inserted or checkpointed. Resume from
the last completed checkpoint and restart the WS clients, which exit after a
profile-based session disconnects. In-flight physical RPCs cannot be recalled.

## Evaluation

Use an interactive GPU terminal (`ssh -tt`). Select `--robot_ids 0`, `1` or `0 1`.
Each robot connects to `client_port + robot_id`, so robot1 alone still uses 8103.
The GPU warms up one shared model before opening the rollout ports. Inference
is serialized. Each robot has its own RNG derived from the seed and robot ID.

```bash
# SFT baseline: one base-policy sample, without EXPO critic/edit selection.
python eval_multi_robot.py --policy sft \
  --sft_checkpoint /path/to/sft/checkpoints/20000 \
  --config_task configs/task/pick.py --robot_ids 0 1 \
  --num_episodes 10 --replan_steps 8 --output_dir /path/to/evals/pick-sft

# Full EXPO: saved model settings and replan_steps, latest completed checkpoint.
python eval_multi_robot.py --policy expo \
  --training_run /path/to/runs/pick-two \
  --config_task configs/task/pick.py --robot_ids 0 1 \
  --num_episodes 10 --output_dir /path/to/evals/pick-expo
```

Use `--checkpoint_step 10180` to select an EXPO checkpoint by transition count.
The training run's `settings.json` and referenced SFT recipe/normalization must
remain accessible. The eval task must match the saved training task. Evaluation
does not require demonstrations or replay, and performs no learning updates.

On WS, run the profile clients above in separate terminals. For pick, this
shortcut opens both in separate tmux panes. Use `0` or `1` for a single client.
Set `EXPO_EVAL_BASE_PORT` if the GPU uses a different `--client_port`.

```bash
EXPO_EVAL_HOST=GPU_HOST bash scripts/pick/run_eval_client.sh both
```

Connecting triggers a physical reset. Each robot waits in READY for a manual
start, reads a fresh observation on start and resets after every episode.
`--num_episodes` counts retained episodes per robot. Reaching the target leaves
the robot in DONE until you discard its last episode or exit.

- GPU dashboard, no Enter required. `0` / `1` start one READY robot. Space starts
  all currently READY robots. `r` / `t` reset READY or BLOCKED robot0 / robot1.
- `D` / `F` (`ㅇ` / `ㄹ`) discard robot0 / robot1. During rollout this stops further actions
  and resets that robot. An RPC already sent can still finish. In READY or DONE
  it deletes the last completed episode. Both remove the corresponding videos
  and free the episode number for reuse.
- Esc or `q` closes the session. The dashboard shows each robot's status, step count,
  live Hz, success count and last verdict. Live Hz uses the last 10 completed
  step intervals and drops while waiting for the next step.
- WS keeps automatic detection and manual verdicts. Use `1` + Enter for success
  or `2` + Enter for failure in that robot's terminal. SpaceMouse input is disabled.

Use a fresh output directory. `settings.json` records the checkpoint, seed, ports
and WS video root. `results.json` is replaced after each completed episode or
deletion with per-episode success, return, length and Hz plus current summaries.
Saved `rollout_hz` measures the mean action dispatch rate over the entire episode.
WS writes `robotN/episode_0001/{side,wrist}.mp4` under `<output_dir>/videos`.
Use `--client_video_dir /absolute/WS/path` for a separate filesystem or
`--no-save_video` to disable recordings.

## Focused checks

The tests use fake hardware, local sockets and tiny synthetic checkpoints, not
robots or pretrained model weights:

```bash
JAX_PLATFORMS=cpu python -m pytest tests -q
```

Install pytest, the client dependencies and CPU JAX/Flax/Orbax for these checks. The replay
test supplies only the OpenPI transform fixture in an isolated subprocess; the
buffer, batch sampling and replay restore code run directly.
SFT config tests use the installed OpenPI recipe and checkpoint code; without
OpenPI they are skipped.
Camera integration tests check both robot profiles against `client/droid`, or
the checkout named by `DROID_SOURCE=/path/to/droid`, including its uncommitted
changes. Without either checkout, they are skipped. Camera-buffer unit tests
live in DROID; run `python -m pytest tests -q` from that worktree too.
