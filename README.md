# EXPO-FT and Real-Time EXPO-FT

Code for the papers *"EXPO-FT: Sample-Efficient Reinforcement Learning Finetuning for Vision-Language-Action Models"* and *"Reinforcement Learning for Real-Time Vision-Language-Action Policies"*.

EXPO-FT: **[Project Website](https://pd-perry.github.io/expo-ft)** | **[arXiv](https://arxiv.org/abs/2605.25477)**


Real-Time EXPO-FT: **[Project Website](https://pd-perry.github.io/real-time-expo-ft)** | **[arXiv](https://arxiv.org/abs/2609.18207)**

EXPO-FT is the original framework for sample-efficient RL finetuning for VLAs. Real-Time EXPO-FT finetunes real-time VLA policies for high-frequency control.

[Multi-robot EXPO-FT](docs/multi_robot.md) collects parallel episodes with one
replay buffer per robot and updates between rounds. Run locally or
[split rollout and learning](docs/multi_robot.md#split-training) across processes.

To determine which is best for your task, use the following criteria:
- If your forward pass time fits inside the control step or your environment is static, use [EXPO-FT](#running-expo-ft).
- If your forward pass does not fit inside a control step and your task needs the policy to be reactive to changes in the environment, use [Real-Time EXPO-FT](#running-real-time-expo-ft).


## Setup

The repo has **two independent Python environments**:

- **Server (learner)** — `.venv/` at the repo root, managed by `pyproject.toml` + `uv.lock`. Holds the modern jax / openpi / lerobot stack used for RL training.
- **Client (actor)** — `client/.venv/`, managed by `client/pyproject.toml` + `client/uv.lock`. Holds DROID's older numpy / mujoco / opencv pins for the real-robot SDK.

Both require **Python 3.11+** and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Clone the forks

This branch uses the same companion checkouts and requires robot profiles for
one or two robots. `DroidEnv.reset()` calls the camera buffer's `require_fresh()`.
Clone both forks from the repo root before `uv sync`,
or [link the matching worktrees](docs/multi_robot.md#workstation-setup).

```bash
git clone -b multi-robot-v2 https://github.com/kevin-on/openpi.git expo_ft/agents/vla/openpi
git clone -b multi-robot-v2 https://github.com/kevin-on/droid.git client/droid
```

For the original EXPO-FT or Real-Time EXPO-FT dependencies, follow the
[upstream setup](https://github.com/pd-perry/expo-ft#clone-the-forks)
in a separate upstream checkout.

### Server (Learner)

Installs all server dependencies — including the local `expo_ft/agents/vla/openpi` checkout (editable) — via uv:

```bash
# From the repo root.
uv sync
```

### Client (Actor)

Installs all client dependencies — including the local `client/droid` checkout (editable) — via uv. The client also installs `openpi-client` from the `expo_ft/agents/vla/openpi` checkout, so that fork must be cloned too (see [Clone the forks](#clone-the-forks)).

System prerequisites (install **before** `uv sync`):

- **ZED SDK** (only if you use ZED cameras). Install from [stereolabs.com](https://www.stereolabs.com/developers/release/) — provides the system libraries that `pyzed` loads at runtime.
- **Spacemouse HID access** — see the [PySpaceMouse troubleshooting guide](https://github.com/JakubAndrysek/PySpaceMouse/blob/master/troubleshooting.md) for platform-specific setup. On Linux, you need a udev rule.

Install:

```bash
# From the repo root.
# 1. Install client dependencies into ./client/.venv.
uv sync --project client --python 3.11 --locked --inexact

# 2. (Optional) Install pyzed if you use a ZED camera. Must be a separate step
#    because the pyzed wheel's numpy>=2.0 metadata over-constrains a binary
#    that actually works against numpy 1.x, so we bypass uv's resolver.
bash client/install_pyzed.sh  # Fresh installation or SDK change only. --inexact preserves pyzed.
```

## Overview and Code Structure

The workstation client runs the DROID environment and connects to the rollout
server over WebSocket. By default the server also runs the learner. Split
training moves replay, updates and checkpoints to a separate process.

```
train_multi_robot.py            # Server: ordinary synchronous EXPO, one or two robots
scripts/split/run_nodelink.py   # Optional launcher for separate rollout and learner processes
train_pi_robo.py                # Server: single-arm Real-Time EXPO / BC loop
train_pi_robo_async.py          # Server: asynchronous RL finetuning loop (sampler + updater on separate GPUs)
train_offline_rtc.py            # Server: RTC-SFT base policy (action-prefix conditioning) for Real-Time EXPO-FT
eval_multi_robot.py             # Server: ordinary EXPO / SFT evaluation, one or two robots
scripts/terminal_dashboard.py   # Standalone controls for synchronous training and evaluation
eval_droid_policy.py            # Server: single-arm async / Real-Time / BC evaluation

client/
  run_client.py                 # Client: environment rollout server (WebSocket)
  collect_data.py               # Client: demonstration data collection (spacemouse)
  envs/                         # Environment wrappers (DROID real robot)
  real_utils/                   # Success detectors, spacemouse, visualization

configs/
  task/                         # Task configs (pick, dynamic_pick, light2)
  model/                        # Algorithm configs
    expo_ft_pi_config.py        #   EXPOLearner
    dagger_pi_config.py         #   BCLearner
    realtime_expo_ft_pi_config.py  # RealTimeEXPOFTLearner (Real-Time EXPO-FT: real-time chunking + filtered backup)
    rtc_pi_config.py            #   RTCLearner (prefix-conditioned BC / RTC-SFT base policy)

expo_ft/
  agents/
    alg/                        # RL algorithms (Real-Time EXPO-FT, EXPO-FT, RTC-SFT, BC, base agent)
    vla/                        # VLA wrappers (pi0.5 integration)
  training/                     # Shared collection, learner rounds and CLI flags
  split/                        # Optional round protocol and inference weight transfer
  data/                         # Replay buffer, dataset loading, batch processor
  env/                          # Server-side env utilities (WebSocket client, dataset loading)
  networks/                     # Neural network components (encoders, critics, MLP)
  distributions/                # Action distributions (tanh normal)
  utils/                        # Logging, training utilities, augmentation, control-loop helpers (loop_utils.py)

scripts/                        # Shell scripts for launching experiments
  convert_droid_data_to_lerobot.py
  dynamic_pick/                 # Real-Time EXPO-FT example script set (dynamic pick task)
  pick/                         # EXPO-FT example script set (pick task)
```

## Use your own algorithm & VLA

You can plug in your own online fine-tuning algorithm by implementing it in `expo_ft/agents/alg`, following the learner API used by the existing agents such as `EXPOLearner`, `RealTimeEXPOFTLearner`, `RTCLearner` and `BCLearner`. Custom VLA backends can similarly be added in `expo_ft/agents/vla`, following the wrapper API used by the pi0.5 integration. After adding a new algorithm or VLA, expose it through the corresponding config in `configs/model/` so the training scripts can instantiate it.

## Running Experiments with DROID + pi0.5

### OpenPI Setup

The [companion OpenPI branch](docs/multi_robot.md#training) is based on
`pd-perry/openpi` `expo_ft` and is installed editable at `expo_ft/agents/vla/openpi`.

### DROID Setup

The [companion DROID branch](docs/multi_robot.md#workstation-setup) is installed
editable at `client/droid`. See its local `docs/software-setup/host-installation.md`
for installation and the [upstream DROID documentation](https://droid-dataset.github.io/droid/)
for hardware setup and calibration.

Configure hardware before running the client. Every rollout client requires
`--robot-config configs/robots/robot-N.json`; collection uses `--robot_config`.
These hardware-only profiles select RPC endpoints, camera serials and eyes,
SpaceMouse devices, model-frame transforms and an optional dedicated HQ camera.
Task configs own `camera_kwargs`, recording parameters, and each physical
robot's bounds/reset joints in `robot_workspaces[str(robot_id)]`. Dynamic pick
inherits pick's workspaces. The Light2 example requires replacing `YOUR_ROBOT_ID`
and calibrating both joint poses and bounds. Set `detector_image_key` in that
robot's profile and include its serial in `camera_serials`.
See the [profile setup](docs/multi_robot.md#workstation-setup).

**NUC**

Use the companion DROID checkout with its pinned Polymetis fork. Configure the
hardware in DROID's `scripts/local/nuc.json`. Follow the [robot server guide](docs/multi_robot.md#robot-servers)
to match the RPC endpoints and start the controllers with the EXPO control settings.

### Training Setup

1. **Environment class** -- Create an environment class for your task in `client/envs/droid_env.py`. We include our pick (`PickBlocksEnv`) and light-plug (`Light2Env`) environments as references; modify one to match your task's observation space, action space, and reset behavior. A task that only changes reset behaviour or success thresholds can reuse an existing class -- `dynamic_pick` runs on `PickBlocksEnv` with different constructor arguments.
2. **Task config** -- Create a task config in `configs/task/` to specify task-specific parameters (bounds, reset joints, language instruction, etc.). See `configs/task/pick.py` for a standalone example and `configs/task/dynamic_pick.py` for one that inherits from another task config and overrides only what differs.
3. **Success detector** -- Define a success detector for your task in `client/real_utils/detector.py` and register it in your environment class's `detect()` method.

### Running the Experiment

Two complete script sets ship with the repo: `scripts/dynamic_pick/` runs [Real-Time EXPO-FT](#running-real-time-expo-ft), and `scripts/pick/` runs [EXPO-FT](#running-expo-ft). The shared steps below are written with `scripts/dynamic_pick/` and `scripts/pick/` (or your own script directory) for Real-Time EXPO-FT and EXPO-FT.

The data steps below are shared by both pipelines; after them, select one pipeline end to end based on which method you want to run. 

> **Filesystem note:** The example scripts assume the client and server can see the same repo-relative paths. If they run on different filesystems, collect data on the client/robot machine, then copy or sync the collected `data/...` directory to the server/GPU machine before running conversion, norm stats, SFT, RL training, or evaluation. The `dataset_path`, OpenPI assets, SFT checkpoints, and RL checkpoints in the server scripts are server-local paths. The client only needs the robot environment code, task config, and network access to the learner; keep any task config or environment changes synced on both machines.

#### Data collection

For profile-based one/two-robot collection, teleop, camera alignment and dataset
conversion, follow [the data collection guide](docs/data_collection.md).
Start one [NUC launcher](docs/multi_robot.md#robot-servers) for the selected
arms and wait for `Ready`. Then run one collector
per terminal on the workstation:

```bash
ROBOT_ID=0 NUM_EPISODES=15 bash scripts/pick/collect_data.sh --keep-vertical
ROBOT_ID=1 NUM_EPISODES=15 bash scripts/pick/collect_data.sh --keep-vertical
```

`SAVE_ROOT` overrides each robot's output directory. The dynamic-pick launcher
accepts the same settings. D/2 discards and resets; 1 marks success (no Enter).

#### Data conversion

For data collected with robot profiles, use the [two-robot converter](docs/data_collection.md#convert-to-model-coordinates) to select physical eyes and reflect the mirrored robot before SFT/online replay.

The original single-robot conversion scripts remain available for datasets already following their input conventions:

```bash
# On the server / GPU machine.
bash scripts/dynamic_pick/convert_data.sh
```

Parameters to update in `convert_data.sh`:

- `MAX_EPISODES` -- max number of collected episodes to convert
- `TASK_CONFIG` -- task config used to interpret the raw DROID data
- `DATA_DIR` -- source directory containing successful demonstrations
- `REPO_NAME` -- LeRobot dataset repo/id written into the converted dataset

For a new task, copy one of the wired script directories (`scripts/pick/` or `scripts/dynamic_pick/`) and update the dataset paths, task config, checkpoint paths, and OpenPI asset IDs.

#### Normalization statistics

First time only for a new task. This is a thin wrapper around OpenPI's `expo_ft/agents/vla/openpi/scripts/compute_norm_stats.py`, so it requires the OpenPI checkout from [Clone the forks](#clone-the-forks). Run it from the repo root with the server `.venv` active.

```bash
# On the server / GPU machine.
bash scripts/dynamic_pick/calculate_norm.sh
```

Parameters to update in `calculate_norm.sh`:

- `REPO_ID` -- LeRobot dataset id from the conversion step

> **Fixed-state tasks:** update the state and action standard deviations in
> the OpenPI config after computing normalization stats. Use the q01/q99 values
> and set the standard deviation to `1`.

Both pipelines consume the same dataset and the same normalization assets from here on:

| | [Pipeline: Real-Time EXPO-FT](#running-real-time-expo-ft) | [Pipeline: EXPO-FT](#running-expo-ft) |
| --- | --- | --- |
| Base policy (SFT) | `offline_train.sh` -- `train_offline_rtc.py`, action-prefix conditioned | `finetune_droid.sh` -- OpenPI `train.py` |
| Online learner | `RealTimeEXPOFTLearner` | `EXPOLearner` |
| Inference | overlapped with chunk execution (`--delay`) | blocks at each replan boundary |
| Example scripts | `scripts/dynamic_pick/` | `scripts/pick/` |


## Running EXPO-FT

The standard EXPO-FT ([arXiv 2605.25477](https://arxiv.org/abs/2605.25477)) pipeline does VLA supervised finetuning, then online RL with `EXPOLearner`. The policy plans a chunk and the robot waits for each new chunk to be denoised at the replan boundary. Complete example: `scripts/pick/`.

### 1. Finetune pi0.5 (SFT)

Pretrain the policy with supervised finetuning on the collected demonstrations. The script is a thin wrapper around OpenPI's `expo_ft/agents/vla/openpi/scripts/train.py`, so it requires the OpenPI checkout from [Clone the forks](#clone-the-forks). Run it from the repo root with the server `.venv` active.

```bash
# On the server / GPU machine.
bash scripts/pick/finetune_droid.sh
```

Parameters to update in `finetune_droid.sh`:

- `DATA_ID` / `REPO_ID` -- dataset id used for the converted LeRobot data
- `ASSETS_DIR` / `ASSET_ID` -- OpenPI normalization assets from the stats step

The provided pick script runs about 4000 steps, which was sufficient for all tasks we tested.

### 2. EXPO-FT finetuning

After pretraining, finetune the policy with `EXPOLearner`. The server and client communicate over WebSocket: the client (rollout server) runs the environment, the server (learner) runs the RL training loop.

Start the [NUC controllers and RPC server](docs/multi_robot.md#robot-servers)
for the selected arm and wait for `Ready`.

**Start one client per selected robot** (on the robot machine):

```bash
SERVER_HOST=my-gpu-box ROBOT_ID=0 bash scripts/pick/run_policy.sh
SERVER_HOST=my-gpu-box ROBOT_ID=1 bash scripts/pick/run_policy.sh
```

`ROBOT_ID` defaults to 0 and selects the hardware profile. The pick scripts use
base port 8102: robot0 connects to 8102 and robot1 to 8103. The learner listens
on `client_host` (default `0.0.0.0`) and `client_port + robot_id`; either side may
start first. The robot machine needs outbound access to the selected port.

**Start synchronous EXPO-FT** on the GPU machine with `train_multi_robot.py`.
Use `--robot_ids 0`, `--robot_ids 1`, or `--robot_ids 0 1` (default both):

```bash
python train_multi_robot.py \
  --control_socket=/tmp/expo-$UID/train.sock --rollout_mode=manual \
  --run_name=pick-one --output_dir=/path/to/runs \
  --robot_ids 1 --client_port=8102 \
  --robot_dataset_path=/path/to/robot1/model_hdf5 \
  --offline_ratio=0 --num_data=0 \
  --config=configs/model/multi_robot_pi_config.py \
  --config.initial_sft_checkpoint=/path/to/sft/checkpoints/19999 \
  --config_task=configs/task/pick.py \
  --replay_capacity=20000 --max_steps=20000
```

Once the control socket opens, run the terminal dashboard in another shell on
the same host. Press `1` to start robot1, `x` to detach or `q` to stop training.
With `--rollout_mode=auto` (the default), READY robots start automatically.

```bash
python scripts/terminal_dashboard.py --socket /tmp/expo-$UID/train.sock
```

IDs must be unique; `--robot_ids 1 0` preserves the supplied order. Pass demo
paths in that order. Ports, videos, metric keys and dashboard controls use the
physical ID even for one robot. See [training and replay](docs/multi_robot.md#training)
for scheduling, interactive controls and resume requirements.
[Compact checkpoints](docs/multi_robot.md#compact-checkpoints) let you move
SFT or EXPO policies between machines with a local Pi0.5 base.

**Async EXPO-FT** remains single-arm and requires at least two GPUs (one sampler
and at least one updater):

```bash
ROBOT_ID=1 bash scripts/pick/run_server_async.sh
```

The async, Real-Time and BC entrypoints use `--robot_id 0` or `--robot_id 1`
(default 0), with `--client_port` as the base port. Configure the demonstration
path, model/weight/assets settings and update schedule in their launch scripts.

A connected session ending stops the clients and driver; there is no automatic
connection recovery. Restart intentionally, using a completed checkpoint to
resume synchronous EXPO when available.

### 3. Evaluation

For ordinary synchronous EXPO or an SFT baseline, use
[`eval_multi_robot.py`](docs/multi_robot.md#evaluation) with the selected
`--robot_ids`. For async EXPO and BC, use the single-arm evaluation launcher:

```bash
ROBOT_ID=1 bash scripts/pick/eval_policy.sh
```

Use the same robot ID, base port and model settings as training. All evaluation
uses robot profiles and disables SpaceMouse intervention.


## Running Real-Time EXPO-FT

At a high control frequency, a VLA forward pass may not fit inside one control step. Real-Time EXPO-FT trains `RealTimeEXPOFTLearner` instead, which

- **performs slow VLA inference asynchronously** -- the next chunk is inferred on a background thread while the robot executes the last `--delay` actions of the current one, and it is inpainted on the executed action prefix so the two chunks join smoothly (RTC-SFT, [arXiv 2512.05964](https://arxiv.org/abs/2512.05964));
- **transforms actions with a fast, reactive edit policy at execution** -- a fast, reactive edit policy takes in the latest observation at the time of exection and predict edits on the VLA action candidates. 

`scripts/dynamic_pick/` is the complete example, on the dynamic pick task: pick up a cube that is dropped at a fresh position after every success. Its client and data steps mirror `scripts/pick/` -- the base policy, the control rate and the delay flags are what differ.

### How the control loop works

`AsyncChunkSampler` (`expo_ft/utils/loop_utils.py`) drives it, identically in the synchronous driver, the async driver and evaluation:

1. once exactly `delay` actions remain in the plan, `sample_pre_cache` starts on a background thread from the *current* observation;
2. the robot keeps executing those `delay` actions;
3. at the replan boundary `sample_actions` finishes the chunk, conditioned on the executed prefix.

`--delay=0` collapses this to a plain blocking `agent.sample_actions` at the boundary, i.e. same as [EXPO-FT](#running-expo-ft). If `replan_steps < delay`, more than one chunk would be in flight -- which the single-slot async path cannot represent -- so the sampler falls back to boundary-synchronous delayed inference reconstructed from the executed history (equivalent, just not overlapped). A human takeover discards the prefix and any in-flight inference.

### Flags

| flag | meaning |
| --- | --- |
| `--delay` | inference latency to hide, in env steps; `0 <= delay <= replan_steps`. Size it as `ceil(latency_ms * control_hz / 1000)`; the dynamic pick scripts use `5` at 30 Hz (~167 ms). |
| `--replan_steps` | action-chunk execution horizon (default 8). Keep SFT, RL and eval aligned. |
| `--sim_latency` | extra artificial inference latency in ms per `sample_actions` call; use it to charge a baseline the same latency budget. |
| `--config.filter_N` / `filter_n_edit` / `filter_temperature` | seed pool scored per backup sample, edit count used in the backup (`<0` = reuse `n_edit_samples`), and seed-selection temperature (`0` = argmax over `Q_f`). |
| `--config.filter_add_delayed_obs` | let `Q_f` also see the actor's delayed observation; only matters at `delay > 0`. |
| `--config.p1_max_delay` | offline RTC-SFT only: prefix length is drawn `d ~ Unif{0..p1_max_delay}` per example (`-1` = `replan_steps`). |

`--delay`, `--replan_steps` and `--sim_latency` exist on `train_pi_robo.py`, `train_pi_robo_async.py` and `eval_droid_policy.py` alike, and must match across the three.

### 1. Finetune pi0.5 with action-prefix conditioning (RTC-SFT)

This is where the two pipelines' pretraining differs. [EXPO-FT](#1-finetune-pi05-sft) runs OpenPI's `train.py`, which always denoises a chunk from pure noise. Here, `train_offline_rtc.py` (`RTCLearner`, `configs/model/rtc_pi_config.py`) trains the same pi0.5 LoRA on the same LeRobot dataset and normalization assets, but each example gets a **clean action prefix** of length `d ~ Unif{0..p1_max_delay}` and the flow-matching loss is applied only to the remaining postfix -- so the prefix-inpainted delayed inference used at deployment is in-distribution.

```bash
# On the server / GPU machine.
bash scripts/dynamic_pick/offline_train.sh
```

Parameters to update in `offline_train.sh`:

- `--dataset_path` / `--num_data` -- collected demonstrations and how many episodes to train on
- `--config.p1_max_delay` -- max prefix length; keep it ≥ the `--delay` you plan to deploy (`-1` falls back to `replan_steps`)
- `--config.freeze_pi05_encoder=False` -- offline SFT trains the encoder as well
- `--config.pi05_assets_dir` / `--config.pi05_asset_id` -- normalization assets from the stats step
- `--output_dir` / `--run_name` / `--max_steps` -- checkpoint location and length; the example runs 4000 steps, checkpointing every 2000

The resulting checkpoint loads through the same `--config.pi05_weight_loader_path` flag, so nothing downstream needs to know which SFT produced it. The example script is a SLURM batch file (`#SBATCH` headers); drop them to run it directly.

Online, the prefix length is *not* drawn at random: it is the deployed `--delay`, and `0` for the first chunk of an episode, so the BC term is trained on exactly the conditioning that runs on the robot.

### 2. Online finetuning with hidden latency

After RTC-SFT, finetune online with `RealTimeEXPOFTLearner`. The server and client communicate over WebSocket: the client (rollout server) runs the environment, the server (learner) runs the RL training loop.

Start the [NUC controllers and RPC server](docs/multi_robot.md#robot-servers)
for the selected arm and wait for `Ready`.

**Start the client** (on the robot machine):

```bash
# On the client / robot machine.
SERVER_HOST=my-gpu-box ROBOT_ID=0 bash scripts/dynamic_pick/run_policy.sh
```

Parameters to update in `run_policy.sh`:

- `SERVER_HOST` -- hostname or IP of the GPU training machine (required; the script exits if unset). Set it in the script or pass it inline: `SERVER_HOST=my-gpu-box bash scripts/dynamic_pick/run_policy.sh`. The client dials the learner directly, no SSH tunnel needed
- `ROBOT_ID` -- physical robot 0 or 1 (default 0); selects the required hardware profile
- `--port` -- learner port; keep aligned with `client_port + robot_id`
- `--config-task-path` -- task config for the rollout environment

Real-Time EXPO remains single-arm. The dynamic pick scripts use base port 8103:
robot0 connects to 8103 and robot1 to 8104. The learner listens on `client_host`
and `client_port + robot_id` and waits for the client, so either side may start
first. The robot machine needs outbound access to that port; if needed, forward
the selected port over SSH and dial `localhost`.

**Then start the server** (on the GPU training machine):

```bash
# On the server / GPU machine.
ROBOT_ID=0 bash scripts/dynamic_pick/run_server.sh        # synchronous
ROBOT_ID=0 bash scripts/dynamic_pick/run_server_async.sh  # asynchronous
```

> **Async training:** Requires ≥ 2 GPUs (1 sampler + ≥ 1 updater). Use it when one episode takes a long time; otherwise synchronous training can yield better results.

Key parameters to configure in `run_server.sh` and `run_server_async.sh`:

- `dataset_path` -- path to the collected demonstration data
- `num_data` -- max offline demo episodes to seed into the replay buffer (0 = all)
- `--delay` -- inference latency to hide, in env steps (see [Flags](#flags))
- `--config.pi05_weight_loader_path` -- the RTC-SFT checkpoint from step 1
- `update_type` / `num_updates` -- for synchronous training, recommend: use episode updates with `env_steps / num_updates` close to 20-30
- `step_interval` -- alternative to a fixed `num_updates`: one gradient update per this many collected transitions
- `edit_scale` -- edit scale
- `client_host` / `client_port` -- interface and base port; the listener uses `client_port + robot_id`, and `0.0.0.0` accepts clients from any machine

A connected session ending stops the client and driver. Restart both sides
intentionally; there is no automatic connection recovery.

### 3. Evaluation at the deployed delay

```bash
# On the server / GPU machine.
ROBOT_ID=0 bash scripts/dynamic_pick/eval_policy.sh
```

Use the same `--delay`, `--replan_steps`, model config and `filter_*` settings as training; `--checkpoint_dir` points at the run from step 2.


## Citation

<!-- TODO(release): fill in the author list and arXiv id below. -->

```bibtex
@misc{dong2026reinforcement,
      title={Reinforcement Learning for Real-Time Vision-Language-Action Policies}, 
      author={Perry Dong and Kuo-Han Hung and Dorsa Sadigh and Chelsea Finn},
      year={2026},
      eprint={2609.18207},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2609.18207}, 
}
```


```bibtex
@misc{dong2026expoft,
      title={EXPO-FT: Sample-Efficient Reinforcement Learning Finetuning for Vision-Language-Action Models},
      author={Perry Dong and Kuo-Han Hung and Tian Gao and Dorsa Sadigh and Chelsea Finn},
      year={2026},
      eprint={2605.25477},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2605.25477},
}
```
