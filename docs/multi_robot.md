# Multi-robot EXPO-FT

Start with the [operating guide](operations.md) for WS/DeltaAI/ILIAD
commands. This page covers current robot configuration and training semantics.
The optional split path is described in [split architecture](split_training.md).
For the same split workflow on one GPU host, use `--split_role=colocated` with
`--num_robot=1` or `2`; see [colocated execution](operations.md#saving-resume-and-colocated-execution).
This reuses the split runners/TUI and the learner's GPU0 parameters. The default
`--split_role=local` below remains the older local loop.

## Configuration and hardware ownership

`configs/robots/robot-0.json` and `robot-1.json` are the source of truth for NUC
endpoint, camera serial/eye, SpaceMouse path, reset joints and workspace bounds.
The removed `robot-*-sft-eval.json` files must not be used. Do not keep a separate
copy of device mappings in launch scripts or assume Linux HID numbering is stable.

| Robot | NUC ZeroRPC | Side / wrist RGB used by policy | Policy frame |
| --- | --- | --- | --- |
| 0 | 172.16.0.1:4242 | side right / wrist left | physical robot0 |
| 1 | 172.16.0.1:4243 | side left / wrist right | reflected to robot0 |

NUC server arguments select the physical arm, controller ports and gripper
serial. Manage those in the user's NUC checkout; a WS JSON does not configure
Polymetis or prove the controller is ready. Do not instantiate `RobotEnv` as a
read-only connection test: it can launch controllers and reset hardware.

`scripts/multi_robot/setup_droid.py` installs its explicit pinned fork and refuses
an existing different revision. Existing workstation and NUC deployments may
have deliberate later changes; inspect Git status/revision before any install.
Do not reset or replace them to satisfy the old install pin.

## Mirror and offline data

Both robots execute physical actions and resets in their own base frames.
For robot1, the WS client reflects the side and wrist images horizontally and applies
the same Cartesian state/action convention used by dataset conversion:

- position `[x, -y, z]`;
- orientation `[−roll, pitch, −yaw]` under the dataset's Euler convention;
- Cartesian action sign changes at zero-based indices `[1, 3, 5]`;
- gripper values unchanged.

The transform is applied to observations before policy inference and inverted
for executed actions. Replay records the actual clipped/human action in the
canonical frame. This assumes the calibrated mirror setup; it is not a generic
transform between arbitrary camera or base placements.

Offline HDF5 must already have the intended camera views and coordinate frame.
The learner does not mirror offline data or consult SFT source manifests.
`scripts/convert_two_robot_data_to_lerobot.py` writes LeRobot and HDF5 from the
same transformed frames. Existing LeRobot export commands are in the
[operating guide](operations.md#5-dataset-preparation-and-sft).

The export preserves decoded image/state/action values and frame order; it does
not mirror, normalize or resize again. Match the SFT checkpoint with its own
normalization assets. The retained dataset/SFT campaign references are indexed
in `/scr/kevinon/workspace/expo-ft-tools/README.md`; dated drivers need adaptation.

## Synchronous training and replay

`train_pi_robo.py --num_robot=N` with N>1 requires `update_type=episode`, `delay=0`.
Each round collects one episode per robot with one policy version. A finished
robot waits for the others; training starts only after the complete round.
One policy owner serializes inference requests/RNG access. This is not batched
multi-observation inference, nor continuous asynchronous RL.

Each robot has its own replay buffer so n-step targets/action backfill cannot
cross robot boundaries. Sampling is uniform over eligible rows across robot
buffers, not a mandatory 50/50 quota. With `offline_ratio=0`, offline demos seed
robot0's buffer once; they are not duplicated into every robot buffer. A positive
offline ratio uses the configured separate offline/online batch mixture.
Success-only actor sampling and the existing EXPO objectives remain unchanged.

Split and colocated mode, with one or two robots and one or two learner hosts,
sample every update batch **after all episodes of that round enter replay**.
There is no batch prefetch across rounds. Critic and actor sampling both use
replacement, including the distributed sampler; robot-local n-step boundaries
remain unchanged. The legacy `--split_role=local` path retains its existing behavior.

The human-to-policy handoff zero poll remains in the control/transport stream,
but is excluded from split/colocated replay files and learning. Normal policy
zeros and human holds remain trainable. If the poll ends the episode, its reward
and terminal mask are attached to the preceding retained action, preserving the
episode boundary. Transition counters count retained online records, not polls.
Episode length and intervention rate still use actual control steps, including
the handoff poll; excluding a row from learning does not change those metrics.

Local multi-robot warmup is ten completed episodes per robot. Split warmup is
controlled by `--split_warmup_episodes` (default 10); the minimum-batch-size gate
also applies. Split/colocated counts the just-completed round: with warmup 10,
the first update follows episode 10 of each robot, not episode 11. Warmup 0 or 1
can update after the first round if the batch-size gate is met.
With `num_updates>0`, that many update calls run per paired round,
each with the configured UTD. With zero, calls are derived from aggregate
transitions and `step_interval`, retaining the remainder. `max_steps` counts
transitions across robots and stops at a round boundary.

Both split and local multi-robot training overlap the next resets with updates
and request background MP4 saving. They wait for the new policy and both resets
before reading fresh observations. The last round starts no extra reset.
Collection/eval/single-robot execution have their own reset/video paths.

Eval and Online FT use the common WS `DroidEnv` video recorder. Each episode
writes separate `side_<timestamp>_train_ep<NNNNNN>.mp4` and
`wrist_<timestamp>_train_ep<NNNNNN>.mp4` files in the existing per-robot video
directory. Each view keeps its capture resolution (for example, 1920×1080 side
and 1280×720 wrist), before policy crop/resize/mirror; views are not joined or
upscaled. Frames are recorded at observation reads, not every camera-buffer
refresh. The existing playback FPS remains 30, so video duration is not a
measurement of rollout duration. Async launchers prepare and encode the views
sequentially in the same bounded episode worker, with two encoder threads.
An explicitly configured recording camera still gets its own `record_*.mp4`.

The online TUI shows total online transitions and per-robot transition counts.
Episode counts, successes, last result and transitions continue across resume:
the learner persists them in `split-<step>.json` and sends them with admission.
Old checkpoints without these totals rebuild them during the existing replay
restore read. Only progress through the restored checkpoint is retained.

During human control, that robot skips policy inference and polls with the
existing zero command. Actual executed actions, terminal/HIL flags and rewards
are retained. RPC disconnections abort the round; physical commands are not
silently retried. Per-step scheduling accounts for observation/RPC/inference
latency in the period and does not issue catch-up bursts after overruns.

## Persistence and resume

Enable `--checkpoint_model --checkpoint_buffer` for recoverable online runs.
Each complete episode produces one batch-PKL under its robot's replay directory.
Names encode global step ranges; files are restored in chronological order for
each robot. Legacy one-transition files remain readable. No `round.records`
archive is needed in addition to those replay files.

Resume with matching model/optimizer checkpoint, task, dataset, robot ordering
and update settings. Records beyond the restored checkpoint are not treated as
completed training. Replay contents/order are checked, but exact sampling-RNG
continuation is not promised. A fresh SFT initialization is not online resume.
The standard split launcher deliberately refuses to overwrite a trained run;
see the operating guide before constructing a resume command.

## Teleoperation and collection

Commands are in [Experiment operations](operations.md#collection-teleoperation-and-camera-alignment).
This section describes behavior and controls. Hardware access requires authorization/readiness.


Start the arm and gripper controllers with the isolated NUC launcher before
collection or teleop. Both clients attach to the running controllers.
Teleop starts at the current pose. Press `r` + Enter in single-robot teleop
to reset to the configured joints.

In two-robot teleop, `x`, `y` and `z` toggle SpaceMouse translation along each
physical base axis for both robots. All three start enabled. The toggles apply
in normal and `--keep-vertical` modes. Reset, mirror, entered XYZ moves,
rotation and gripper commands are unaffected.

Two-robot commands: `0` mirrors pose 0→1, `1` mirrors pose 1→0, `r` resets 0,
`t` resets 1, `q` exits. `g` opens absolute XYZ entry for robot0; `h` for robot1.
Enter three meter values separated by spaces or commas (e.g. `0.4525 -0.140 0.275`),
then Enter to move; Backspace edits and Esc cancels. Telemetry stays live while
typing. Submission requires fresh telemetry and a released SpaceMouse; targets
outside bounds are rejected when `--use-bounds` is enabled. XYZ moves preserve
the current orientation and gripper, or use the vertical orientation when
`--keep-vertical` is enabled. This moves the robot without changing `reset_joints`.
`--keep-vertical` controls orientation; `--use-bounds` enables the configured
Cartesian bounds during two-robot teleop. Bounds are XYZ meters in each physical
base frame; reset joints are radians. Bounds do not constrain reset trajectories
or implement collision checking. Teleop does not require cameras.

Pick uses `success_reset_mode="bounds"`: only the reset after a successful episode
drops the cube, once. It first homes with the gripper unchanged, then samples XY
uniformly from the middle 50% of each robot JSON's physical bounds, preserving
the reset pose's Z and orientation. It releases, performs the existing lift, and
homes again. Startup, failed episodes and repeated READY resets do not randomize
the drop. `reset(allow_success_drop=False)` consumes a pending success without
dropping, for stop/drain callers. Dynamic pick explicitly uses `"offset"` to keep
its configured minimum/maximum XY offsets and drop-height offset after success.

Collection uses the same robot JSONs:


This records new data and can move hardware. The SpaceMouse path comes from the
JSON. Raw eye selection, image size and MP4 flags are documented in the collection
CLI/operating guide; do not infer those settings from an old recording report.

During collection, focus that robot's terminal and press **D** (no Enter) to
discard the current rollout. The collector stops sending teleop actions, drains
and closes its recording worker, removes only that attempt's temporary HDF5/MP4
directory, and starts a fresh attempt with the normal configured reset. Previously
saved episodes remain intact; discarded attempts do not consume a success ID or
count toward `NUM_EPISODES`. **2** is an alias for discard/reset; **1** marks success.
Keys typed during reset/file finalization are cleared before the new rollout.
Ctrl+C exits, and the terminal's original input mode is restored. The hotkey
requires a controlling terminal (including tmux); it is checked by the control
loop and cannot interrupt a camera/RPC/storage operation already in progress.

`scripts/align_cameras.py` opens separate **Side align** and **Wrist align**
windows, each with robot0, robot1, and their overlay:


Run on the workstation graphical desktop. The Tk/Pillow UI reads camera serials,
initial LEFT/RIGHT lenses, per-role `camera_kwargs` resolution/FPS,
`camera_crops`, and initial `model_frame.mirror_images` from
`configs/robots/robot-{0,1}.json`. Live frames are cropped for the selected
serial/lens and capture resolution before preview resizing and mirroring.
Select either lens with the radio buttons; its matching crop is used, or no crop
if none is configured. Each camera's horizontal mirror checkbox remains freely
adjustable; the JSON only sets its initial value. Controls never write configs.
Side and wrist controls are independent. `--fps` and `--flip` explicitly override
the config defaults. The camera labels show capture settings and the active crop.
Recorded dataset references are not cropped again with the live capture crop;
they retain their recorded field of view and share the selected lens/mirror.

Opacity is robot1's percentage: 0 shows robot0, 100 shows robot1. Click or drag
the slider, type a percentage and press Enter, use the +/- buttons or slider
arrow keys for 1% changes, or click the 0/50/100 presets. Source previews include
the selected mirror so they match their overlay contribution. A stale or failed
camera pauses the overlay and is labeled in its source panel. Esc or closing
either window releases all cameras. `--side-only` / `--wrist-only` restrict which
pair is opened; `--flip none` starts without reflection.

This viewer and `test_camera_capture.py` open cameras; do not run them while
collection or another viewer owns the same devices. The alignment tool does not
connect to a robot controller.

For recorded/live comparison, use the operating guide’s `--dataset-root` example.

Dataset comparison requires an explicit `--dataset-root` (no implicit dataset).
Without it, only the live-camera comparison is shown. The root must contain
`robot0/success/<episode>/traj.hdf5` and `robot1/success/<episode>/traj.hdf5`.
The first successful episode by numeric directory name supplies frame 0 for
both side and wrist, with physical stereo images under `saved_observation/`.
Each Side/Wrist window uses this layout:

```text
Robot0 live              | Robot1 live              | Robot0 + Robot1 overlay
Robot0 dataset + live    | Robot1 dataset + live    | Dataset reference controls
```

All three overlays have independent opacity sliders, numeric entries and presets.
For dataset overlays, opacity is the live-camera weight. Each robot's selected
lens and mirror apply equally to its recorded and live image, so robot1 is not
mirrored twice. In each window, choose an episode and zero-based frame index per
robot, then click Load (or press Enter in the frame field). For wrist comparison,
position the robot at the reference pose. An invalid reference blanks that
comparison rather than retaining an old image. `--check-reference` with
`--dataset-root` checks the initial references without opening cameras or a GUI.
Dataset/config files are never modified.

## Verification

Local and split learners log intervention metrics after each completed round.
`robot-N/intervention_rate` is that episode's `is_hil` count divided by its
length; `training/intervention_rate` combines all robots' human steps and
total steps (not the mean of their ratios).
`robot-N/had_intervention` is 1 if any step had `is_hil=True`, otherwise 0.
`robot-N/success_without_intervention` is 1 only for a successful episode with
zero human steps. These are logged alongside that episode's `robot-N/success`.
The corresponding `training/` values are the mean across episodes in the current
round (0, 0.5 or 1 for two robots), not cumulative rates. Single-robot training
logs the same three metrics under `training/`, with binary episode indicators.
Online warmup episodes are included; seeded demos and replay samples are not.
No cumulative intervention statistics are logged or saved in new checkpoint
ledgers. Resuming older checkpoints ignores their unused intervention totals.

See [tests/README.md](../tests/README.md). Mocked client tests exercise routing,
reset/vertical/bounds/recording behavior without devices. CPU replay/RPC tests
cover barriers, mixing, executed actions and persistence. GPU mock tests cover
real models and snapshot installation. None establishes physical safety or
policy success; hardware tests are separate and explicitly authorized.
