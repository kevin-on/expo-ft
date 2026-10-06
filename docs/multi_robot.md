# Multi-robot EXPO-FT

`train_multi_robot.py` runs one EXPO-FT learner and one shared online replay
buffer. Each WS connection collects one episode per round. Robots step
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

- WS owns hardware selection, camera eyes, bounds, reset joints, SpaceMouse and
  physical/model coordinate transforms. Only WS reads `configs/robots/*.json`.
- Each rollout worker owns one environment, action plan and episode. It returns
  complete transitions with the **executed** action and its subsequent outcome.
  Human takeover discards that robot's plan; human commands stay physical.
- The driver alone manages agent state, replay insertion, updates and saving.
  Completed episodes enter replay in connection order, never interleaved by step.
  This preserves the original buffer's action-chunk and episode boundaries.
  The next physical resets run alongside updates. All resets and GPU updates
  finish before workers read fresh initial observations for the next round.
  The final round starts no extra reset.

Camera side/wrist flips and Cartesian reflection are explicit in each robot
profile, independent of port or connection order. Supplied robot0 uses no
reflection; robot1 reflects images and Cartesian Y/roll/yaw. GPU observations
and replay actions are already in model coordinates. Demonstrations and SFT
normalization must use the same convention; this trainer does not convert them.

## Workstation setup

The supplied profiles require the accompanying `droid-multi-robot-v2` worktree at
`kevin-on/droid` commit `685f19e08619ad23b82ee287d2bd63b4376ba1e5`, which
includes per-camera settings, selected-eye retrieval and background capture.

```bash
# If client/droid is absent, link the sibling worktree before installing dependencies.
ln -s ../../droid-multi-robot-v2 client/droid
```

The existing client dependency setup installs `client/droid` editable.
Push both repositories' commits before fetching them on another workstation.
The robot JSONs configure side capture at 1080p and wrist at 720p, both at 15 FPS.
Only the eye named by each `side_camera_id` / `wrist_camera_id` is retrieved:
robot0 uses side right / wrist left; robot1 uses side left / wrist right.
No ROI cropping is enabled.

Camera reads always use background capture, retaining one latest complete
camera snapshot without a frame queue. DROID fixes the maximum frame age at
250ms and the wait timeout at 10 seconds; there are no robot-profile buffer
settings or enable/disable options. After physical reset, every camera's SDK
frame timestamp must also be later than reset completion. Reads wait for a
fresh snapshot until the timeout; capture errors propagate.
Freshness uses the SDK's `*_frame_received` timestamps in host epoch time,
not buffer publication time or the heuristic `*_estimated_capture`. This checks
SDK frame reception after reset, not the sensor's exposure time.
Robot-state reads, preprocessing and episode-video collection stay in the
observation path. Camera reconfiguration and closure wait for in-flight reads.

Check each profile's NUC address/port, serials, SpaceMouse path, bounds and reset
pose against the actual setup. Start the appropriate DROID servers on the NUCs.
From two terminals on the WS, using the client environment:

```bash
python -m client.run_client --host GPU_HOST --port 8102 \
  --config-task-path configs/task/pick.py \
  --robot-config configs/robots/robot-0.json

python -m client.run_client --host GPU_HOST --port 8103 \
  --config-task-path configs/task/pick.py \
  --robot-config configs/robots/robot-1.json
```

WS loads each profile once at startup. Restart it after editing the file. Task
language, control rate, action spaces and episode limit must agree with the GPU
task; robot JSON cannot override them. WS checks these task settings before
hardware creation. Run the same code version on the GPU and WS. Existing
single-robot commands without a robot profile retain their original behavior.

## Training

Use the accompanying `openpi-multi-robot-v2` worktree on the learner at
`kevin-on/openpi` commit `d681c9923e587229b065338bd00126a852f77e21`.
This includes SFT config recipe saving and restoration. Before installing the
learner dependencies from the root README, link it if OpenPI is not installed:

```bash
ln -s ../../../../openpi-multi-robot-v2 expo_ft/agents/vla/openpi
```

Run from the repository root in the learner environment:

```bash
python train_multi_robot.py \
  --run_name=pick-two --output_dir=/path/to/runs \
  --dataset_path=/path/to/model-space-demonstrations \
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
Bare weight directories and compact checkpoints are not supported by this config.

Online Pi optimization is configured separately in `multi_robot_pi_config.py`:
constant `pi05_learning_rate=2.5e-5`, AdamW with b1=0.9, b2=0.95, eps=1e-8,
weight decay=1e-10 and gradient clipping=1.0, without EMA. These are the previous
EXPO defaults; the SFT optimizer and schedule are not inherited. The saved model
dtype and existing frozen/trainable parameter dtype handling are preserved.
The original `expo_ft_pi_config.py` and its
single-robot commands still use the separate preset/weight/assets settings.

GPU binds `client_port + slot`; it never infers physical robot
identity from the slot. To run only robot1 with the WS commands above, use
`--num_robot=1 --client_port=8103`.

Scheduling is explicit:

- `num_updates=K` means **K calls per eligible round**, for any robot count.
  `utd_ratio` is handled inside each update; `num_updates=0` disables updates.
- Warmup counts completed online episodes **per robot**, including this round.
  With two robots, `warmup_episodes=10` permits updates after round 10 (20 total
  episodes). Values 0 and 1 permit updates after the first round. Updates also require
  at least `batch_size` collected online transitions and more than `replan_steps`
  rows in online replay. No warmup backlog accrues.
- `max_steps` counts all executed transitions, including zero commands during
  human-control handoff. The last round finishes even if it crosses the limit.
- Sampling uses the original shared replay distribution, proportional to stored
  transitions. There is no per-robot quota. With `offline_ratio=0`, demonstrations
  seed the online buffer once; other ratios use the existing offline mixer.
- The iterator keeps no unconsumed sampled batches at round boundaries, so its
  saved RNG identifies the next sample on resume.

The terminal reports each robot's measured control Hz roughly once per second
and at episode end. It measures action-dispatch intervals, including inference,
observation and RPC time, excluding reset/update waits. A one-action episode has
no measured interval. WandB receives episode Hz, round/update counts, per-slot
success, episode lengths and human intervention rates.
`robotN/had_intervention` and `robotN/success_without_intervention` are episode
0/1 indicators. Their `training/` counterparts average those indicators across
the current round (0, 0.5 or 1 with two robots). `training/intervention_rate`
is total human-controlled steps divided by total steps in that round.
Set `WANDB_MODE=disabled` for local-only runs. Videos use the
WS-side path supplied by the GPU under `<output_dir>/<run_name>/videos/robotN`.
That path must be writable on the WS, even if the machines have separate disks.
Profile clients save separate side/wrist MP4s at their native capture resolutions,
before policy resize or reflection. Encoding runs in a background worker with
bounded pending work and two FFmpeg threads; shutdown finishes outstanding saves.
If encoding falls behind, the next completed episode waits for the prior save
instead of accumulating an unbounded queue. The video playback
rate remains 30 FPS and is not the measured control Hz.

## Checkpoints and failures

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
settings. The driver reads the latest checkpoint's step metadata, restores the
model, replays complete episodes through its recorded round, and restores replay
and batch-mixing RNGs. Records
after the checkpoint are ignored and replaced by new rounds. Keep the same
connection-to-robot assignment. `max_steps`, output location, connection address,
RPC timeout and checkpoint cadence may change.

A disconnect, RPC timeout or rollout exception aborts the round and closes the
connections. It does not silently recreate an environment and splice a reset
into an episode. Partial rounds are not inserted or checkpointed. Resume from
the last completed checkpoint and restart the WS clients, which exit after a
profile-based session disconnects. In-flight physical RPCs cannot be recalled.

## Focused checks

The tests use fake hardware, local sockets and tiny synthetic checkpoints, not
robots or pretrained model weights:

```bash
JAX_PLATFORMS=cpu python -m pytest tests -q
```

Install pytest, the client dependencies and CPU JAX/Flax/Orbax for these checks. The replay
test supplies only the OpenPI transform fixture in an isolated subprocess; the
buffer and sampling code under test are the actual upstream implementation.
SFT config tests use the installed OpenPI recipe and checkpoint code; without
OpenPI they are skipped.
Camera integration tests check both robot profiles against `client/droid`, or
the checkout named by `DROID_SOURCE=/path/to/droid`, including its uncommitted
changes. Without either checkout, they are skipped. Camera-buffer unit tests
live in DROID; run `python -m pytest tests -q` from that worktree too.
