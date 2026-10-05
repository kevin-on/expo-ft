# Multi-robot EXPO-FT

`train_multi_robot.py` runs one EXPO-FT learner and one shared online replay
buffer. Each WS connection collects one episode per round. Robots reset and
step independently; inference calls share one lock and advance one agent RNG.
All episodes finish before replay insertion, updates, or checkpointing. One
robot uses the same path as two robots.

The original single-robot entrypoints and learning/replay implementations remain
available. This entrypoint supports ordinary EXPO-FT (`delay=0`) on one process,
including multiple local GPUs. It has no remote learner, policy transfer, or
real-time chunking mode.

## Responsibility and data flow

- WS owns hardware selection, camera eyes, bounds, reset joints, SpaceMouse and
  physical/model coordinate transforms. Only WS reads `configs/robots/*.json`.
- Each rollout worker owns one environment, action plan and episode. It returns
  complete transitions with the **executed** action and its subsequent outcome.
  Human takeover discards that robot's plan; human commands stay physical.
- The driver alone manages agent state, replay insertion, updates and saving.
  Completed episodes enter replay in connection order, never interleaved by step.
  This preserves the original buffer's action-chunk and episode boundaries.

Camera side/wrist flips and Cartesian reflection are explicit in each robot
profile, independent of port or connection order. Supplied robot0 uses no
reflection; robot1 reflects images and Cartesian Y/roll/yaw. GPU observations
and replay actions are already in model coordinates. Demonstrations and SFT
normalization must use the same convention; this trainer does not convert them.

## Workstation setup

Keep the upstream OpenPI setup described in the root README. For the supplied
two-robot hardware profiles, the DROID dependency must support separate NUC
ports and camera sets. The compatible source inspected for this implementation
is `kevin-on/droid` commit `5f9df37cf10153868a2f05eab43d6c32a68801bc`:

```bash
# In a new checkout, before installing client dependencies.
git clone https://github.com/kevin-on/droid.git client/droid
git -C client/droid checkout 5f9df37cf10153868a2f05eab43d6c32a68801bc
```

Inspect an existing DROID installation before replacing it. This version uses
its supported robot/camera arguments, without the old branch's camera-buffer
extensions. The profiles request both stereo eyes because robot0 uses the side
right eye and robot1 the wrist right eye. No ROI cropping is applied.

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

Run from the repository root in the learner environment:

```bash
python train_multi_robot.py \
  --run_name=pick-two --output_dir=/path/to/runs \
  --dataset_path=/path/to/model-space-demonstrations \
  --config=configs/model/expo_ft_pi_config.py \
  --config.pi05_weight_loader_path=/path/to/sft/checkpoint/params \
  --config.pi05_assets_dir=/path/to/sft/assets \
  --config.pi05_asset_id=droid \
  --config_task=configs/task/pick.py \
  --num_robot=2 --client_port=8102 \
  --num_updates=3 --warmup_episodes=10 \
  --batch_size=64 --utd_ratio=20 --replan_steps=8 \
  --replay_capacity=20000 --max_steps=20000
```

Use the model config name, weight path and normalization asset ID belonging to
your SFT model. GPU binds `client_port + slot`; it never infers physical robot
identity from the slot. To run only robot1 with the WS commands above, use
`--num_robot=1 --client_port=8103`.

Scheduling is explicit:

- `num_updates=K` means **K calls per eligible round**, for any robot count.
  `utd_ratio` is handled inside each update; `num_updates=0` disables updates.
- Warmup counts completed online episodes across all robots. With two robots,
  `warmup_episodes=10` reaches its threshold after round 5. Updates also require
  at least `batch_size` collected online transitions and more than `replan_steps`
  rows in online replay. No warmup backlog accrues.
- `max_steps` counts all executed transitions, including zero commands during
  human-control handoff. The last round finishes even if it crosses the limit.
- Sampling uses the original shared replay distribution, proportional to stored
  transitions. There is no per-robot quota. With `offline_ratio=0`, demonstrations
  seed the online buffer once; other ratios use the existing offline mixer.
- The iterator keeps no unconsumed sampled batches at round boundaries, so its
  saved RNG identifies the next sample on resume.

WandB receives round/update counts, per-slot success, episode lengths and human
intervention rates. Set `WANDB_MODE=disabled` for local-only runs. Videos use the
WS-side path supplied by the GPU under `<output_dir>/<run_name>/videos/robotN`.
That path must be writable on the WS, even if the machines have separate disks.

## Checkpoints and failures

Every completed round saves its episode records and counters in `episodes/`.
Model checkpoints are numbered by **round**, saved every `checkpoint_interval`
rounds and at the end. Set the interval to zero for final-only saving. Both
episode records and model checkpoints are required to resume.

Repeat the training command with `--resume` and the same learning/model/task
settings. The driver restores the latest model checkpoint, replays complete
episodes up to that round, and restores replay and batch-mixing RNGs. Records
after the checkpoint are ignored and replaced by new rounds. Keep the same
connection-to-robot assignment. `max_steps`, output location, connection address,
RPC timeout and checkpoint cadence may change.

A disconnect, RPC timeout or rollout exception aborts the round and closes the
connections. It does not silently recreate an environment and splice a reset
into an episode. Partial rounds are not inserted or checkpointed. Resume from
the last completed checkpoint and restart the WS clients, which exit after a
profile-based session disconnects. In-flight physical RPCs cannot be recalled.

## Focused checks

The tests use fake hardware and local sockets, not a robot or model weights:

```bash
JAX_PLATFORMS=cpu python -m pytest tests -q
```

Install pytest, the client dependencies and CPU JAX/Flax/Orbax for these checks. The replay
test supplies only the OpenPI transform fixture in an isolated subprocess; the
buffer and sampling code under test are the actual upstream implementation.
