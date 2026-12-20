# Multi-robot EXPO-FT

Use `train_multi_robot.py` for local synchronous EXPO-FT with one or two robots
and one or more GPUs. [Split training](#split-training) runs the same rounds
with a separate learner process. Each robot collects one episode per round.
Robots step independently and share a lock for inference and sampling RNG.
All episodes finish before replay insertion, updates or checkpointing.

Async EXPO, Real-Time EXPO and BC keep their single-arm entrypoints and
`eval_droid_policy.py`. Select `--robot_id 0` or `--robot_id 1` (default 0).
Their connection uses `client_port + robot_id`.

## Responsibility and data flow

- GPU and WS share the hardware-only `configs/robots/robot-N.json`: RPC
  endpoint, camera serials and selected eyes, SpaceMouse, `model_frame` and
  an optional dedicated `record_camera` serial. Task configs own camera capture
  and recording parameters, and `robot_workspaces[str(robot_id)]` supplies
  bounds and reset joints. `dynamic_pick` inherits the workspaces from `pick`.
  The NUC has its own hardware settings in DROID's `scripts/local/nuc.json`.
- Each rollout worker owns one environment, action plan and episode. It returns
  complete transitions with the **executed** action and its subsequent outcome.
  Human takeover discards that robot's plan. When control returns to the
  policy, the worker adds the release poll's reward to the last human action
  and transfers its terminal flag and mask if the episode ended. The poll
  adds no replay row. Ordinary zero actions from humans or the policy stay in replay.
- `EXPOPolicy` runs inference without optimizer state and reuses frozen actor
  weights. The learner supplies updated parameters between rounds.
- `EXPOLearner` owns training state. The learner process manages replay,
  updates and saving.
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
buffer and per-robot routing are required. Install the ZED SDK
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

The task's `camera_kwargs` configure capture: pick uses 1080p side / 720p wrist
at 15 FPS; dynamic pick uses 720p for both at 30 FPS.
During training/evaluation, only the eye named by each `side_camera_id` /
`wrist_camera_id` is retrieved:
robot0 uses side right / wrist left; robot1 uses side left / wrist right.
No ROI cropping is enabled. Demonstration collection defaults to both eyes;
see [data collection, teleop and conversion](data_collection.md).
The supplied profiles set `record_camera: null`; serial `29838012` is robot1's
side camera. HQ recording requires an additional camera assigned in the profile
and a task with `record_fps` set (only dynamic pick by default). Recording
resolution, FPS and post-roll belong to the task, as described there.

The capture thread runs at up to the slowest active camera's configured FPS.
It converts each requested eye to RGB and resizes it to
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
all seven joints against the task workspace's `reset_joints` after reset,
before the first observation and before the pick success drop. An error above
`reset_joint_tolerance_rad` (default 0.1) triggers one joint-only retry.
Recovery at start cancels that start before recording or inference. Start
again manually, or let auto mode recheck. Invalid telemetry, a failed retry
or immediate drift after recovery leaves that robot BLOCKED.

Use `r` / `t` to reset BLOCKED robot0 / robot1, including in auto mode. Peers can
finish independently. Training waits for the blocked robot to recover and
complete the round, even while the dashboard is detached. Demonstration
collection keeps its ordinary reset.

### Robot servers

Use matching DROID versions on the NUC and WS. The NUC needs only the
DROID checkout. In `scripts/local/nuc.json`, verify each arm IP, gripper
device, controller port and CPU assignment. Match each `robot_id` and
`zerorpc_port` to the corresponding EXPO profile's `robot_id` and
`robot_server_port` (R0 4242, R1 4243). Set `robot_server_ip` to the NUC
address. RPC does not check the physical arm's identity.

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

From the DROID root, run **one** launcher for the selected arms. It
changes host CPU and IRQ assignments for the session. Review DROID's
`docs/software-setup/host-installation.md` first.

```bash
scripts/local/launch.sh --config scripts/local/nuc.json \
  --control-config config/control/experiment.json
```

This starts all configured arms. Append `--robot-ids 1` for R1 alone.
Wait for `Ready`. Teleop, collection, training and eval all connect to
running servers. WS reconnects leave the controllers running. Ctrl+C on
the NUC stops the session and restores CPU and IRQ settings.

The launcher prompts for sudo or uses `DROID_SUDO_PASSWORD`. Each robot's
type selects `config/panda` or `config/fr3`. The EXPO control profile uses
15 Hz IK, a 4 s maximum move, gripper speed 0.05 and force 0.1. The task
sets rollout Hz.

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

Every WS client requires `--robot-config`; collection requires `--robot_config`.
Training and evaluation use the corresponding physical robot profiles.
WS loads the selected profile at startup. Restart after edits. Set
`robot_server_ip` and `robot_server_port` in each profile. Keep the
`robot-N.json` files together so collection and rollout can reject duplicate
RPC endpoints, explicit SpaceMouse paths and camera serials (including HQ).
Only the selected robot's devices need to be connected.

At environment creation the GPU sends the expected robot ID, side and wrist
IDs (serial plus eye), task language, control rate, action spaces and episode
limit. It also sends the selected workspace, camera capture settings, recording
FPS and resolution. WS checks these before opening devices. Use matching GPU and client
versions. Collection and rollout also check that the required ZEDs report
`AVAILABLE` before connecting to the robot.

R0 uses `/dev/hidraw0`. R1 uses `/dev/hidraw4` with `spacemouse_model` set to
`SpaceMouse Wireless` because the USB ID identifies the Universal Receiver.
Check the paths after reconnecting USB devices. Teleop, collection and
intervention open the selected HID before connecting to the robot. Set
`"enable_spacemouse": false` in a WS robot profile for policy-only training.
Evaluation never opens a mouse or permits intervention. Collection always
needs one. In training, gripper button presses and releases both count as
intervention, including when the mouse axes are idle.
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
  --control_socket=/tmp/expo-$UID/train.sock --rollout_mode=manual \
  --run_name=pick-two --output_dir=/path/to/runs \
  --robot_dataset_path=/path/to/robot0_20/hdf5/expo_ft/robot0_dataset \
  --robot_dataset_path=/path/to/robot1_20/hdf5/expo_ft/robot1_dataset \
  --offline_ratio=0 --num_data=0 \
  --config=configs/model/multi_robot_pi_config.py \
  --config.initial_sft_checkpoint=/path/to/sft/checkpoints/19999 \
  --config_task=configs/task/pick.py \
  --robot_ids 0 1 --client_port=8102 \
  --num_updates=3 --warmup_episodes=10 \
  --batch_size=64 --utd_ratio=20 --replan_steps=8 \
  --replay_capacity=20000 --max_steps=20000 --checkpoint_interval=10000
```

Use the [terminal dashboard](#interactive-training) on the rollout host to start robots.
Set `initial_sft_checkpoint` to a [compact SFT file](#compact-checkpoints)
or a full step directory with `params/`, `assets/config.json` and
`assets/<asset_id>/norm_stats.json`. Actor and replay use the saved model,
action horizon, freeze filter, image settings, preprocessing and normalization.
The recipe must reproduce the saved settings with the installed OpenPI source.
SFT must use Cartesian pose plus gripper state and 7D actions in the same model
coordinates as the demonstrations and online observations. Training and evaluation
require `action_space=cartesian_velocity` and `gripper_action_space=velocity`.
See the companion OpenPI
[EXPO SFT example](https://github.com/kevin-on/openpi/blob/multi-robot-v2/examples/droid/README_train.md#expo-multi-robot-sft)
for normalization, training and optional camera omission. Bare weight
directories lack the required config and normalization.

Online Pi optimization is configured separately in `multi_robot_pi_config.py`:
constant `pi05_learning_rate=2.5e-5`, AdamW with b1=0.9, b2=0.95, eps=1e-8,
weight decay=1e-10 and gradient clipping=1.0, without EMA. These are the previous
EXPO defaults; the SFT optimizer and schedule are not inherited. The saved model
dtype and existing frozen/trainable parameter dtype handling are preserved.
The single-arm async, Real-Time and BC commands retain their separate
preset/weight/assets settings.

Select `--robot_ids 0`, `--robot_ids 1`, or `--robot_ids 0 1` (the default).
IDs must be unique; `--robot_ids 1 0` is also supported and preserves that order.
WS checks the profile's ID and camera views before opening hardware. Ports,
video paths, metric keys and dashboard controls always use the physical ID.
To train only robot1 with the WS commands above, use `--robot_ids 1` and
`--client_port=8102`, and pass only robot1's demo path; its connection uses 8103.

### Split training

Use this option for synchronous EXPO-FT when inference and updates run on
different machines. Both processes need matching EXPO-FT and OpenPI code
and the same SFT checkpoint. The checkpoint path may differ by machine.

```text
WS clients ← WebSocket → rollout GPU                    learner GPU(s)
                         ← policy weights and RNG       replay, updates
                         → complete episodes and RNG    checkpoints, WandB
```

Only the optional launcher imports `nodelink`. Install it in both Python
environments, for example with `uv pip install -e /path/to/nodelink`. Start
one dedicated daemon per side with `nlink serve --config /path/to/local.json`
using your paired routes and local socket paths. Check both daemon configs
before starting them.

- Set `transfer_timeout` to at least `--link_timeout` (3600 seconds by default).
  The daemon defaults to 600 seconds and caps idle receives, including
  compilation and manual starts.
- Each policy snapshot or round of episodes is one message. Both
  `max_message_bytes` and `max_pending_bytes` must fit the largest message.
  Full Pi0.5 fine-tuning can exceed the default 8 GiB message limit. For the
  full Cartesian preset, allow at least 16 GiB (`17179869184` bytes) for both.

Choose a fresh session ID for each launch and use it on both sides. From the
repo root, run the following commands in separate terminals.

```bash
# Learner host
python -m scripts.split.run_nodelink learner \
  --session_id=pick-two-001 --link_socket=/tmp/learner.sock \
  --run_name=pick-two --output_dir=/path/to/runs --robot_ids 0 1 \
  --config.initial_sft_checkpoint=/path/to/sft/checkpoints/19999 \
  --robot_dataset_path=/path/to/robot0_20/hdf5/expo_ft/robot0_dataset \
  --robot_dataset_path=/path/to/robot1_20/hdf5/expo_ft/robot1_dataset \
  --replay_capacity=20000 --max_steps=20000 --num_updates=3 --fsdp_devices=1

# Rollout host
python -m scripts.split.run_nodelink rollout \
  --session_id=pick-two-001 --link_socket=/tmp/rollout.sock \
  --run_name=pick-two --output_dir=/path/to/rollout-logs --robot_ids 0 1 \
  --config.initial_sft_checkpoint=/path/to/sft/checkpoints/19999 \
  --client_port=8102 --control_socket=/tmp/expo-$UID/train.sock --rollout_mode=manual
```

Connect WS clients and the [terminal dashboard](#interactive-training) to the rollout host.
The local control socket is separate from the nodelink socket. Allow enough
idle time for manual starts and BLOCKED recovery on both nodelink daemons. Keep the run name, robot order,
model, task and replan settings identical. The learner checks the settings,
normalization and frozen weights before collection. Policy weights transfer
at startup and after updates. Only round boundaries and update checks
require communication between processes. Each robot step uses local inference.

After a failure, discard both links and restart both processes with fresh
daemons and a new session ID. If the learner created a run directory but
never completed a checkpoint, choose a new `--run_name` on both sides.
To restore a completed checkpoint, keep the run name and pass `--resume`
only on the learner. It supplies the rollout process with the restored
counters and current policy.

For other transports, call `run_learner` and `run_rollout_worker` in
`expo_ft/split/runner.py` with a dedicated ordered, duplex connection per
run. It must support concurrent `send_bytes(data)` and `recv_bytes()` and
preserve message boundaries.

### Demonstrations and replay

Pass one `--robot_dataset_path` per selected robot in `--robot_ids` order, with
`offline_ratio=0`. Each path points to a directory of numbered, model-frame
HDF5 episodes. `num_data` limits episodes **per path** (0 loads all). For
example, `num_data=20` with two full datasets seeds 20 episodes per robot.
The SFT checkpoint can still use the combined dataset.

Alternatively, pass a single `--dataset_path`. With `offline_ratio=0` this seeds
only the first selected robot. With a positive ratio, demos go into a separate
offline buffer of the same capacity and supply that fraction of each batch. A ratio
of 1 samples only demos. The two path options are mutually exclusive.

Both dataset options reject raw episodes marked `image_keys_are_physical=True`.
Use the [converter's HDF5 output](data_collection.md#convert-to-model-coordinates)
for replay. Older files without this attribute are assumed to be in model coordinates.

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
no measured interval. WandB receives episode Hz, round/update counts, per-robot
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

The training process (split rollout worker for split runs) always serves
`--control_socket`. It needs no TTY. Once the socket opens, attach from
another shell on that host with Python's standard library.

```bash
python scripts/terminal_dashboard.py --socket /tmp/expo-$UID/train.sock
```

The examples use `--rollout_mode=manual`. The default `auto` starts READY
robots even without an attached client. Both modes wait for an explicit
reset when BLOCKED. Logs go to `<output_dir>/<run_name>/rollout.log` unless
you set `--rollout_log`.

- `0` / `1` start READY robot0 / robot1. Space starts all READY robots.
- `r` / `t` reset READY or BLOCKED robot0 / robot1. A reset adds no episode.
- `d` / `f` (also `D` / `F`) discard the active attempt on robot0 / robot1 and
  switch training to manual. That robot deletes its video, resets and waits for
  a new start in the same round with the same policy. Its peer continues or stays DONE. Discarded
  attempts contribute no replay rows, metrics or checkpoint steps.
- `m` toggles manual/auto. Auto starts waiting robots. Running episodes continue.
- `x`, Ctrl+C or a closed terminal detaches the client. Reattach with the same command.
- `q` requests a training stop without requesting a checkpoint.
  An incomplete round is dropped.
  An RPC already executing on the workstation can still finish.

Robot1 alone still uses `1`, `t` and `f`. Both dashboards accept Korean two-set
keys (`ㅇ/ㄹ` discard, `ㄱ/ㅅ` reset, `ㅂ` quit, `ㅡ` toggle training mode).
The client ignores escape sequences and bracketed paste.

Each robot contributes one accepted episode per round. A finished robot waits in DONE for its peers.
The next round starts only after all resets, updates and saving finish.
Live Hz uses up to ten recent step intervals, including human control and the
wait for the next step. The step counter includes release polls. The live
transition total counts only rows going into online replay. Resume rebuilds
per-robot totals and the last verdict through the restored checkpoint.
`Policy` shows the aggregate transition count at the last online update.
It stays at zero during warmup or with `--num_updates=0`, including after resume.

### Control socket API

Use a short path in a private directory for each run. An existing socket is
never overwritten. For each request, connect to the Unix stream socket, send
one newline-terminated JSON object and read one JSON line. For example:

```json
{"action":"status"}
{"action":"start","robot":1}
```

- `status` returns `{"ok":true,"state":{...}}`. State includes `kind` (`training` or
  `eval`), `run_name`, `max_steps` and a `robots` list with physical `robot_id`,
  status, notice, steps, Hz and results. Training also reports mode, round,
  policy step and phase. Eval reports the per-robot `num_episodes` target.
- `start`, `reset`, `discard` and Eval `undo` take a physical `robot` ID.
  `start_all`, `stop` and training `manual` / `auto` take no ID.
- Commands return `{"ok":true,"accepted":true}` once accepted. Poll `status`
  for completion. A command inapplicable in the current state returns
  `accepted:false`. Malformed requests return `ok:false` and an error.
  Use one operator at a time. Commands apply to the current state and
  repeating an undo may delete another episode.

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

At startup, `settings.json` records the ordered `robot_ids` and selected robots'
side/wrist serials and eyes in `camera_views`. Resume requires the same ordered
IDs and camera views, even if the base port changes. For earlier per-robot
runs, the trainer can recover the original order from `num_robot` and
`camera_views` (one identified arm, or robot0 then robot1).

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
connected session ends. Restart both sides intentionally; there is no automatic
connection recovery. In-flight physical RPCs cannot be recalled.

## Compact checkpoints

Export on demand in the learner environment. Use a new output filename.
For a 20,000-step OpenPI run, the final SFT directory is `19999`.

```bash
python scripts/export_compact_checkpoint.py sft \
  --checkpoint /path/to/sft/checkpoints/19999 --output sft.safetensors
python scripts/export_compact_checkpoint.py expo \
  --training_run /path/to/runs/pick-two --step 10180 --output expo.safetensors
```

EXPO export reads the saved SFT recipe and normalization. If the original
SFT moved, pass `--sft_checkpoint` with its new directory or compact SFT
file. The exporter checks both against `settings.json`. The EXPO file includes
the actor, batch encoder, edit actor, target critic and evaluation settings.

Default LoRA exports omit frozen weights. On each machine, point
`--base_params` to the matching local Pi0.5 `params/` directory. Its frozen
weights are checked by hash. Full fine-tuning and SFT with EMA export the
entire actor and need no base. EMA rounding can change frozen BF16 values.

For a new synchronous run use these flags in the training command above.
In split training pass them to both processes with their local paths.

```bash
--config.initial_sft_checkpoint=/path/to/sft.safetensors \
--base_params=/models/pi05_base/params
```

Keep the original training run and its SFT input for resume. Compact files
omit optimizer, replay and RNG state. A resumed split rollout worker still
initializes from SFT before receiving the current policy.

## Evaluation

Select `--robot_ids 0`, `1` or `0 1`.
Each robot connects to `client_port + robot_id`, so robot1 alone still uses 8103.
The GPU warms up one shared model before opening the rollout ports. Inference
is serialized. Each robot has its own RNG derived from the seed and robot ID.

```bash
# SFT baseline: one base-policy sample, without EXPO critic/edit selection.
python eval_multi_robot.py --policy sft \
  --sft_checkpoint /path/to/sft/checkpoints/19999 \
  --control_socket /tmp/expo-$UID/eval.sock \
  --config_task configs/task/pick.py --robot_ids 0 1 \
  --num_episodes 10 --replan_steps 8 --output_dir /path/to/evals/pick-sft

# Full EXPO: saved model settings and replan_steps, latest completed checkpoint.
python eval_multi_robot.py --policy expo \
  --training_run /path/to/runs/pick-two \
  --control_socket /tmp/expo-$UID/eval.sock \
  --config_task configs/task/pick.py --robot_ids 0 1 \
  --num_episodes 10 --output_dir /path/to/evals/pick-expo
```

With `--training_run`, use `--checkpoint_step 10180` to select an EXPO step
by transition count. Keep the run's `settings.json` and referenced SFT input
accessible. With compact weights, copy just the exported file to a machine
with the matching base. Compact EXPO evaluation needs no SFT files or run.

```bash
python eval_multi_robot.py --policy sft --sft_checkpoint sft.safetensors \
  --control_socket /tmp/expo-$UID/eval.sock \
  --base_params /models/pi05_base/params --output_dir /path/to/evals/sft-compact
python eval_multi_robot.py --policy expo --weights expo.safetensors \
  --control_socket /tmp/expo-$UID/eval.sock \
  --base_params /models/pi05_base/params --output_dir /path/to/evals/expo-compact
```

Both EXPO modes require the saved task settings and `replan_steps`.
Evaluation needs no demonstrations or replay and performs no updates.

After warmup, attach from a second shell on the GPU host.

```bash
python scripts/terminal_dashboard.py --socket /tmp/expo-$UID/eval.sock
```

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
- `x` detaches the terminal. Esc or `q` stops evaluation. The dashboard shows each robot's status, step count,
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
