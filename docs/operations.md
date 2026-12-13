# Experiment operations: SFT, Online FT and eval

This is the single setup/run guide for the `multi-robot` deployment on WS,
DeltaAI and ILIAD. Updated 2026-10-08. Other documents describe implementation
and artifact formats; keep execution recipes here.

Use existing commands and launchers. Change a run profile or command arguments
instead of generating another dated setup/launch script. Examples below use
variables: resolve them from the intended experiment and live allocation before
running them. A historical job ID, node, checkpoint or source path is not a default.

- [1. Starting another experiment on an existing setup](#1-starting-another-experiment-on-an-existing-setup)
- [2. Machines, access and ownership](#2-machines-access-and-ownership)
- [3. Runtime and source: only stage when needed](#3-runtime-and-source-only-stage-when-needed)
- [4. Shared SSH relay and per-session RAM transport](#4-shared-ssh-relay-and-per-session-ram-transport)
- [5. Dataset preparation and SFT](#5-dataset-preparation-and-sft)
- [6. Online FT: one or two robots, one or two learner nodes](#6-online-ft-one-or-two-robots-one-or-two-learner-nodes)
- [7. Eval: saved local weights or a remote checkpoint](#7-eval-saved-local-weights-or-a-remote-checkpoint)
- [8. WS connections, robot clients and Cube recording](#8-ws-connections-robot-clients-and-cube-recording)
- [9. Verification, stopping and troubleshooting](#9-verification-stopping-and-troubleshooting)
- [10. Reference files and legacy paths](#10-reference-files-and-legacy-paths)

## 1. Starting another experiment on an existing setup

1. Confirm the requested SFT checkpoint, demo subset, robot selection, update
   count and output name. Read the current allocations and steps. Do not stop
   unrelated jobs or release an allocation as cleanup.
2. Reuse staged source, the architecture-correct container, tokenizer, local base
   and caches when unchanged. If the checkpoint/data already exist on the target
   machine, there is no model/dataset transfer to perform.
3. Create the new run directory and profile. Reuse existing launchers. Preserve
   the active SSH agent independently of the run; reuse the relay when its hosts
   and ports are unchanged. Follow section 4
   for the **live state binding**, not a copy of the old run's entire `link/`.
4. Launch the selected workload from sections 5–7. For split Online FT, wait for
   `POLICY_READY version=0`; a listening port or visible TUI alone is insufficient.
5. Prepare the WS client command and a new Cube save root if requested. Starting
   a client opens hardware and may reset the arm; server preparation alone does
   not authorize that. Do not send rollout keys on the user's behalf.

Do not rerun source deployment, dependency installation, norm computation or
GPU correctness tests for an unchanged environment. Check the changed inputs
and startup logs. A new image/source or cache mount needs its corresponding
preflight; model/config mismatch errors must be resolved, not bypassed.

## 2. Machines, access and ownership

| Machine | Responsibility | Persistent paths |
| --- | --- | --- |
| WS `iris-ws-5` | Robot clients, cameras/SpaceMouse, videos, Cube web | `/scr/kevinon/workspace/expo-ft-fork` |
| DeltaAI compute | GH200 learner or SFT | `/work/hdd/bgqe/kon/expo-ft`, `/projects/bgqe/kon/expo-ft` |
| ILIAD compute | H200 inference/eval, allocated dataset conversion | `/iliad/u/kevinon/experiments/expo-ft` |
| Login nodes | SSH routing, Slurm submission, small setup commands | No model/conversion workloads |

On WS:

```bash
source /scr/kevinon/env.sh
cd /scr/kevinon/workspace/expo-ft-fork
git status --short --branch
git rev-parse HEAD
git -C expo_ft/agents/vla/openpi status --short --branch
git -C expo_ft/agents/vla/openpi rev-parse HEAD
tmux list-panes -a -F '#S:#I.#P #{pane_pid} #{pane_current_command}'
ssh -F /scr/kevinon/.ssh/config -o BatchMode=yes deltaai 'squeue -u kon'
ssh -F /scr/kevinon/.ssh/config -o BatchMode=yes scdt \
  'ssh -o BatchMode=yes sc-codex "squeue -u kevinon"'
```

`scdt` is the gateway; `sc-codex` is the Slurm login host. Run the dashboard
tmux on the allocated compute node and attach with `ssh -tt -J scdt` directly
to that compute host. Do not stream dashboard input/output through `sc` or a
login-node `srun --pty` terminal: the 0.05-CPU limit also throttles TUI traffic.
Use `sc` for Slurm submission/control only. To keep compute tmux inside its
workload step, launch it with `srun` and keep that step alive after the tmux
server starts; a detached tmux alone does not keep an `srun` step alive. Use a
dedicated tmux socket so an existing server outside the step is not reused.
Disconnecting the display must not end the workload or its held allocation.
A pane whose current command
is `bash` may be running a holding/agent script: check its foreground process and
prompt before typing commands. Prefer an unused shell/new window to guessing.

Keep robot observation/action tunnels on **WS → scdt → allocated compute host**;
use `sc` only for Slurm commands and submission bookkeeping. Do not substitute
`sc.stanford.edu` as the data-forwarding gateway. On 2026-10-13, `sc` limited the
user slice to 0.05 CPU, throttling SSH despite an idle host; `scdt` allowed 0.5 CPU.
A 521 KB observation-sized transfer through scdt to H200 took 5.4 ms median,
while WS → sc SSH took 196 ms. Recheck live limits if troubleshooting; do not
change site limits. Changing an active tunnel disconnects the robot environment;
the current split actor uses `recover=False`, so save at a round boundary and
resume the roles with a fresh session before reconnecting clients.

Before using a job, inspect `scontrol show job JOB -o` and
`squeue --steps -j JOB`. Request CPU/RAM proportional to the GPUs, as instructed
by the user; stay within the parent allocation and remaining time. A GH200 node
has four GPUs. A two-node launcher needs two nodes in its configured job; separate
allocations are not interchangeable with that launcher. `--overlap` does not prove
GPUs are idle. A CPU-only step with `--gres=none` cannot verify GPU availability
using `nvidia-smi` because its devices may be hidden.

Use `online-ft` for learner + save helper, inference, robot clients and Cube web;
`eval` for sender/receiver, eval clients and Cube web. All shared authentication,
relay and WS-to-compute tunnels belong in the WS `links` session, as defined
below. Start commands in persistent shells so exiting an application returns to
the shell. Check a dead tmux pane's exit status rather than replacing a live job.

### Shared connections: the `links` session

| Window | Responsibility | Pane title |
| --- | --- | --- |
| `agent` | SSH authentication agents and their forwarding ownership | Agent purpose and forwarding destination; no credentials |
| `relay` | Delta learner ↔ ILIAD actor/eval bulk transport | Actual compute hosts, transport ports and route count |
| `online-tunnel` | WS robot clients → online actor | WS local port(s), compute host/port(s), SSH gateway |
| `eval-tunnel` | WS robot clients → eval server | WS local port(s), compute host/port(s), SSH gateway |

Before starting any connection, inspect this session and the actual foreground
process/arguments. Matching healthy connections are reused across experiments;
a window name alone does not prove the destination or health. Agent authentication
can be reused when compute hosts change, but the relay and client tunnels must
point to the new hosts. A listener without an application behind it may legitimately
report connection refused during model startup.

**Reuse SSH authentication before preparing a new run.** Here "agent" means
`ssh-agent`, not the model actor. Inspect `links:agent` and the relay's existing
SSH config to identify the live agent socket and the SSH connection forwarding
it. Check that socket on the host where relay SSH runs (for example,
`SSH_AUTH_SOCK="$EXISTING_AGENT_SOCKET" ssh-add -l >/dev/null`), then preserve
both the agent and its forwarding owner. New run names, checkpoints, GPU types
or compute hosts do not by themselves require a new agent. Configure a new
relay's `IdentityAgent` to use that existing socket from the outset; only start
an agent in `links:agent` when no suitable authenticated connection exists.

If `links` does not exist, create it. If the relevant named window is absent,
create that window **in `links`**, then run the existing connection command there.
Do not create another agent/relay/tunnel window in `online-ft` or `eval`.

```bash
tmux has-session -t '=links' 2>/dev/null || tmux new-session -d -s links -n agent
tmux list-panes -s -t links -F '#S:#W.#P #{pane_id} #{pane_pid} #{pane_current_command} | #{pane_title}'
# Only when the named window is absent (example):
tmux new-window -d -t links -n online-tunnel
```

Use named windows or verified pane IDs, not assumed numeric indices. Keep names
stable with window options `automatic-rename off` and `allow-rename off`; set
`pane-border-status top`, `pane-border-format '#{pane_index}: #{pane_title}'`, and
a descriptive `tmux select-pane -T` title. Status comes from the running tool or
process check, not a static "connected" label.

Move an existing live tunnel with `tmux move-window -d` instead of restarting SSH.
Multiple existing auth agents can share separate panes in `links:agent`; label
their purposes and preserve their sockets/forwarding until dependencies are known.
Never stop an agent merely because it looks duplicated. Keep an empty named window
available after its command exits, rather than making a new dated window each run.

This is terminal organization, not relocation of live files: preserve the current
relay configuration/state paths and agent sockets, even if they live under an older
run directory. Moving a tmux window does not require changing transport mounts.

The ILIAD archive's `README.md` is the canonical storage/record schema. Read it
over SSH; it is not mounted on WS. Keep dataset/SFT/online/eval IDs and relative
paths there. Record the initial SFT and demo subset separately, plus the config
path and W&B URL. Use a dataset-level W&B group, e.g.
`pick_cube_balance_1005_seed42`, and descriptive per-run names. Do not print keys.

## 3. Runtime and source: only stage when needed

### Existing and fresh environments

EXPO, OpenPI and nested DROID are separate checkouts. EXPO/OpenPI use their
matching `multi-robot` revisions; parent Git status does not prove DROID is clean.
Uncommitted WS client/Cube changes are not included in `git archive HEAD`.
Record what was actually deployed; never reset edits to make deployment simpler.

WS uses `client/.venv/bin/python`. Only when that environment needs installation:

```bash
source /scr/kevinon/env.sh
uv sync --project client --python 3.11 --locked --inexact
# Only for a fresh environment or an explicitly needed SDK binding reinstall:
bash client/install_pyzed.sh
```

`--inexact` preserves pyzed. Keep the validated NumPy/SDK combination and the
separately managed DROID checkout. These commands do not prepare the NUC; do not
restart its controllers as a connectivity check.

| Resource | Existing location to verify |
| --- | --- |
| ARM GH200 SIF | `/projects/bgqe/kon/expo-ft/access-runtime/expo-sft-learner-jax053-aarch64-20260923.sif` |
| x86 H200 SIF | `/iliad/u/kevinon/artifacts/expo-ft/access-runtime/expo-ft-sft-jax053-20260922.sif` |
| Delta base/tokenizer cache | `/projects/bgqe/kon/expo-ft/baseline-20260921/openpi-cache` |
| ILIAD frozen base | `/iliad/u/kevinon/experiments/expo-ft/models/pi05_base/params` |
| ILIAD tokenizer | `/iliad/u/kevinon/artifacts/expo-ft/openpi-cache/big_vision/paligemma_tokenizer.model` |

Containers provide dependencies; source bind mounts supply the application.
Reuse a verified node-local stage within an allocation. Stage hot datasets,
tokenizer and fabric libraries on allocated compute, with outputs on persistent
storage. A SIF can run from its existing shared path; do not delay every launch
by copying it again. ARM and x86 environments are not interchangeable.

For a changed committed source, export EXPO and OpenPI separately, copy the small
archives to both clusters, and extract into a new versioned source directory.
Keep full revisions and archive checksums. Do not bundle `.venv`, datasets or
model weights into source deployment. For unchanged source, reuse it.

### Container bindings

Inside the compute container, use these roles consistently:

| Container path | Host input | Access |
| --- | --- | --- |
| `/opt/expo-ft` | Matching EXPO with nested OpenPI source | Read-only |
| `/model-cache` | User-owned tokenizer/cache directory | **Writable** |
| `/checkpoint` | Selected full SFT step or trainable packet | Read-only |
| `/initial-sft-base` | Matching local base `params/` for compact initialization | Read-only |
| `/demo` | Converted HDF5 subset for replay | Read-only |
| `/output/$RUN` | Persistent run directory | Writable |
| `/mailbox` | Fresh private IPC directory for this process session | Writable |

Set `OPENPI_DATA_HOME=/model-cache`, the source `PYTHONPATH`, and cache paths in
the container (`APPTAINERENV_*` when using `--cleanenv`). **Never bind
`/model-cache` read-only**, even if its tokenizer already exists: OpenPI changes
cache-directory permissions. For a new/changed container setup, check once
inside that actual container:

```bash
python -c 'from openpi.models.tokenizer import PaligemmaTokenizer; PaligemmaTokenizer(200)'
```

This needs no robot access. Do not repeatedly run it for unchanged staging.

## 4. Shared SSH relay and per-session RAM transport

These are different lifetimes:

| Component | Reuse across runs? | Must be kept together |
| --- | --- | --- |
| Authentication agent | Yes, independently of the model run | Agent socket and the SSH master/forward exposing it |
| SSH relay + WS client tunnels | Yes, while destinations/ports match | SSH configuration, host keys, live route state |
| Model processes + RAM transport sidecars | Fresh pair for an application restart | Matching TLS/token, fresh mailboxes, matching split session |
| Experiment outputs | New for a fresh run; existing for resume | Checkpoints, replay, logs, W&B identity, records |

Defaults are learner listener `24101`, inference listener `24102`, forward slots
`24200–24263`, reverse slots `24300–24363`, 4 MiB chunks and up to 64 tunnels.
Only one transport pair owns those listener ports. Stop the outgoing eval/online
applications and sidecars before switching; leave the reusable relay/agent alive.
Restarting one sidecar changes its epoch: restart **both** sidecars/applications
with fresh IPC after `peer RAM transport restarted`. Retrying only the sender
does not repair that session.

### Reusing the relay correctly

Do **not** copy an old `link/` wholesale. `relay-state.json` is continuously
updated, not a static config. The transport accepts its `active` indices only
while its timestamp is less than **3 seconds** old. Thus a relay TUI can show
64 connected while a learner reading a copied/stale file sees zero usable routes.

For a new run:

1. Create fresh run/config/output directories. Reuse a deployed matching launcher.
   Copy only matching static TLS/token files, or generate a matching new set on
   both endpoints. Inspect certificate expiry without printing secrets.
2. Build the run's transport configs with the existing endpoints. Mount the
   **directory containing the live relay state** at a stable path, for example
   `/relay:ro`. Set learner `relay_state_file=/relay/relay-state.json`. Mount the
   directory, not the individual file: the writer atomically replaces the file.
3. Match the learner telemetry destination to the file the existing relay reads.
   For example, mount that existing shared relay run at `/relay-metrics` writable
   and set learner `stats_file=/relay-metrics/transfer-stats.json`. Do not retain an
   old `/output/OLD_RUN/...` path unless that path is actually mounted. Telemetry
   is volatile and can be shared across sequential experiments.
4. Preserve the common directory and agent socket for the relay's lifetime.
   Fresh model runs need fresh IPC, not fresh SSH tunnels.

With the current `run_role.sh`, additional common mounts can be passed to
Apptainer through the **host** environment of the learner command:

```bash
# Delta login: these are existing shared relay directories, NOT the new run.
export APPTAINER_BINDPATH="$DELTA_RELAY_LINK:/relay:ro,$DELTA_RELAY_RUN:/relay-metrics"
bash "$LAUNCH/run_role.sh" learner "$RUN" "$PROFILE"
```

This requires the matching transport JSON changes above. `run_role.sh` otherwise
mounts only the run's own `link/`; it does not discover another run's relay state.
`workstation.sh prepare` generates a **new-relay** layout, not an automatic
existing-relay attachment. Do not claim reuse is configured just because prepare
completed. Changing the JSON of a running sidecar does not reload it.

The 2026-10-06 run temporarily forwards state updates with a copy loop in
`links:relay-state`. Preserve it while that run uses it; do not reproduce this as
the normal setup. The shared-directory binding above should be used on the next
fresh launch. This documentation update does not alter the live run.

### When no suitable relay exists

Supply a complete trusted profile, then use existing launchers:

```bash
# WS: creates small launch/link files on both hosts; starts no services.
bash scripts/split/workstation.sh prepare "$RUN" "$PROFILE"
# WS links:agent pane, only when suitable authentication is absent:
bash scripts/split/workstation.sh agent "$RUN" "$PROFILE"
# Configured Delta login host, through WS links:relay, once:
bash "$LAUNCH/run_relay.sh" "$RUN" "$REMOTE_PROFILE"
```

The profile needs `WS_SSH_CONFIG`, `WS_SSH_KEY`, `WS_LINK_ROOT`,
`KNOWN_HOSTS_ROOT`, the actual Delta login/node addresses, ILIAD host, roots and
`CONNECTIONS`. Preparation generates private TLS/token files and currently copies
launcher files as well; do not also write custom setup wrappers. Never overwrite
another run's live files. Generated certificates expire after three days.

The repository's current `common.sh` derives `AGENT_SOCKET` from `RUN`, and
`prepare` writes that value into the generated `link/ssh-config`; merely setting
an existing socket in the profile does not override this behavior. When reusing
authentication, ensure the new relay's generated `IdentityAgent` references the
verified existing socket **before starting the relay**. Do not run the `agent`
subcommand just to populate the generated per-run path.

Relay TUI: `a` adds one route, `d` removes one, `q` stops its owned tunnels.
There is no automatic SSH reconnection. If 64 routes are limited, reduce the
count and recover gradually (32, then 16 if needed), not unbounded respawning.
Keep user-requested shared links between sequential experiments; stop them only
within authorized cleanup. An SSH listener alone does not prove policy transfer.

For the measured DeltaAI → scdt → ILIAD route, put this before the host entries
in the **task-specific** `ssh_config`, so it applies to both the ProxyJump host
and the final compute host (a command-line `-c` on the final SSH alone does not
configure the jump process):

```sshconfig
Host *
  Ciphers aes128-gcm@openssh.com
  ControlMaster no
  ControlPath none
  ForwardAgent no
  Compression no
```

Use 64 distinct `peers` and `reverse_peers` from the relay with 64 bulk workers.
Leave `IPQoS` unchanged. This is a measured setting for this route; other sites
can select different connection counts/ciphers through configuration without
changing the learner or inference code. Do not edit global SSH settings.

For dataset/weight transfers, reuse the authorized existing relay-enabled
transfer tool/reference and verify the destination artifact before using it.
Online policy/eval packets use the RAM transport; raw datasets need a file/archive
transfer path (the retained SFT `exchange.py` example implements one). Do not send
an arbitrary dataset archive through the eval checkpoint protocol. Use direct
SSH/scp for tiny profiles/source files; no new transfer script is needed.

## 5. Dataset preparation and SFT

### Data conversion and normalization

Reuse completed subsets and their manifests. For new data, copy raw recordings to
the ILIAD archive, then convert on an allocated compute node. Keep original raw
IDs and a seed-42 selection manifest. `mixed20` means 10 episodes from each robot;
`robot0_10` means 10 from robot0. Counts and robot1 mirroring must match the plan.

In the conversion runtime, set `HF_LEROBOT_HOME` to the converted dataset root:

```bash
python scripts/convert_two_robot_data_to_lerobot.py \
  --robot0-dir "$RAW/robot0/success" --robot1-dir "$RAW/robot1/success" \
  --mirror-robot 1 --task-config "$COLLECTION_TASK" \
  --repo-id "$REPO_ID" --selection "$SELECTION" \
  --robot0-count "$R0_COUNT" --robot1-count "$R1_COUNT" \
  --hdf5-root "$HDF5_ROOT"
```

Use the collection's eye/frame conventions, not a guess based on current camera
settings. Check episode counts/order and camera/action transformation. Independent
subsets can convert in parallel within allocated CPU/RAM. Retained conversion
workers are referenced in section 10. The retained `prepare.py` now accepts
`--root`, `--stage`, `--job`, `--robot-counts R0 R1`, `--tags`, and
`--repo-prefix`; do not copy it into another dated WS launcher directory.
Optional `--xy-bounds XMIN XMAX YMIN YMAX` replaces only state q01/q99 for X/Y
after computing subset statistics. Use model-frame bounds (robot0 coordinates
for mirrored mixed data); action stats, Z, mean and std remain unchanged.
Use a distinct dataset/repo ID for this normalization variant.

Compute SFT normalization on that SFT subset with the same model/data transforms:

```bash
python expo_ft/agents/vla/openpi/scripts/compute_norm_stats.py \
  --config-name expo_pi05_droid_lora_finetune_sft_cartesian_state \
  --repo-id "$REPO_ID"
```

This command writes under the preset's `assets_dirs/$REPO_ID`; capture its printed
output path and use its parent as `NORM_ROOT`. The campaign worker provides an
explicit output root through its config. Do not invent an unsupported output flag.
Archive the resulting assets with the subset. Copy LeRobot+assets for SFT and
converted HDF5 for Online FT to Delta, preserving relative `repo_id` structure.

To export an already transformed LeRobot dataset separately (without another
mirror/resize/normalization pass):

```bash
python scripts/convert_lerobot_to_hdf5.py \
  --dataset /path/to/lerobot/dataset --output /path/to/new/hdf5/dataset
```

### Training

Inside the allocated GPU container, bind LeRobot at `/datasets`, normalization
root at `/norms`, base/tokenizer at writable `/model-cache`, and the persistent
run at `/output`. Set `HF_LEROBOT_HOME=/datasets` and the dataset W&B group.
Expose the intended GPU count. One SFT using four GPUs is different from four
independent one-GPU runs. Use the user's selection. The retained `campaign.py`
accepts explicit `--root`, `--data`, `--stage`, `--source`, `--runtime`,
`--run-prefix`, `--date`, `--repo-prefix`, `--tags`, and `--gpus-per-run`.
It runs its tags sequentially, exposing all assigned GPUs to each run. For two
nodes/two concurrent SFTs, launch one queue per node in the held allocation with
disjoint tag lists and full per-node resources. `exchange.py ROLE COUNT KEY`
can reuse the existing relay to send datasets and return completed trainable
exports. Its fresh transport configs must use the live relay-state directory and
a writable telemetry path as in section 4.

Recent wrist-on balance runs used:

```bash
python expo_ft/agents/vla/openpi/scripts/train.py \
  expo_pi05_droid_lora_finetune_sft_cartesian_state \
  --exp-name "$SFT_RUN" --data.repo-id "$REPO_ID" \
  --data.assets.assets-dir /norms --data.assets.asset-id "$REPO_ID" \
  --weight-loader.params-path /model-cache/openpi-assets/checkpoints/pi05_base/params \
  --assets-base-dir /output/assets --checkpoint-base-dir /output/checkpoints \
  --batch-size 64 --num-train-steps 5000 --seed 42 --num-workers 2 --fsdp-devices 1 \
  --save-interval 1000 --keep-period 1000 --log-interval 10 \
  --project-name mtexpo --wandb-enabled --no-resume --no-overwrite \
  --model.omit-image-keys right_wrist_0_rgb
```

`right_wrist_0_rgb` is the unused/dummy model view in this mapping; omitting it is
still **wrist on**. Do not interpret it as excluding the physical wrist input.
For a different camera ablation, explicitly select its model config/keys.
`5000` training steps finish at checkpoint `4999`. Confirm the completed step,
`params/`, its own `assets/config.json` and `assets/<asset-id>/norm_stats.json`.
Resume uses the same run/output with `--resume` instead of fresh-run options;
keep config and assets consistent. SFT optimizer state is needed for SFT resume.

### Export and transfer only what deployment needs

Eval and a **new** Online FT run can use `trainable_weights.bin` plus the matching
local frozen base. The packet includes trainable FP32 parameters, config, norm
stats and base identity; do not recast it or transfer the SFT optimizer.
Export/send using section 7, or the existing `expo_ft.eval.checkpoint.export` and
`save` functions used by the retained `export_final.py` reference. This does not
replace full Online FT checkpoint/replay storage needed for resume.

## 6. Online FT: one or two robots, one or two learner nodes

### Configuration and input ownership

Use the existing `scripts/split/run_role.sh` with an explicit absolute profile.
It supports two learner nodes in current `multi-robot`; old notes saying the
implementation lives only in another worktree are obsolete. The profile is shell
configuration, not a program to duplicate per experiment. `RUN` is at most 48
letters/digits/underscores/hyphens; choose a new value for fresh training.

| Profile settings | Meaning |
| --- | --- |
| `DELTA_JOB`, `DELTA_NODE`, `DELTA_CPUS`, `DELTA_MEM`, `DELTA_GPUS` | Live learner allocation/resources; four GPUs per GH200 node |
| `DELTA_NODE_COUNT=2`, `DELTA_NODES`, `DELTA_COORDINATOR`, `DELTA_SHARED_JAX_CACHE` | Eight-GPU setup; coordinator on rank 0, shared cache on both nodes |
| `ILIAD_JOB`, `ILIAD_NODE`, `ILIAD_GPU_TYPE`, `ILIAD_CPUS`, `ILIAD_MEM` | Inference allocation; one GPU, explicitly `h200` or `l40s` |
| `DELTA_STAGE`, `ILIAD_STAGE`, `DELTA_IMAGE`, `ILIAD_IMAGE`, `DELTA_SOURCE`, `ILIAD_SOURCE` | Existing architecture-correct runtime/source locations |
| `DELTA_RUN_ROOT`, `ILIAD_RUN_ROOT`, `WS_LINK_ROOT` | Output roots used by the launcher |
| `DELTA_CHECKPOINT`, `ILIAD_CHECKPOINT` | Same SFT content at each machine's local path |
| `DELTA_BASE_PARAMS`, `ILIAD_BASE_PARAMS` | Matching local base for a compact checkpoint |
| `ASSET_ID` | SFT's normalization asset ID |
| `ROBOT_DEMOS` | Bash array with exactly one converted HDF5 demo path per robot in index order |
| `NUM_ROBOTS`, `NUM_UPDATES`, `WARMUP_EPISODES`, `MAX_STEPS` | Robot count, updates per completed round, warmup per robot, online transition limit |
| `BATCH_SIZE`, `UTD_RATIO`, `FSDP_DEVICES`, `CHECKPOINT_INTERVAL` | Global batch, critic minibatches/update, sharding, automatic save boundary |
| `WANDB_PROJECT`, `WANDB_GROUP`, `WANDB_KEY_FILE` | Dataset-level tracking and protected credential location |
| `CLIENT_PORT`, `WS_VIDEO_ROOT`, `ROLLOUT_DASHBOARD`, `ROLLOUT_MODE` | WS connection base port, WS video root, TUI/manual control |
| `JAX_CACHE_NAME`, `STEP_TIME`, `SPLIT_SESSION` | Cache subdirectory, step walltime within remaining allocation, fresh shared session on restart |

Other fields required by `workstation.sh`/`run_relay.sh` are in section 4. Use the
retained complete profile as a reference for all fields, replacing dated values.
Default experiment choices must be confirmed from the request, not silently
inherited from that example.

**Specify the actor GPU type in the profile for both fresh and resumed runs.**
Set `ILIAD_GPU_TYPE=h200` or `ILIAD_GPU_TYPE=l40s` to match the live allocation,
along with its job, node, CPU and RAM values. A node change alone is insufficient.
The launcher must form its Slurm request from that value:
`--gres="gpu:${ILIAD_GPU_TYPE}:1"`. Inspect the actual launcher being deployed;
do not assume changing the profile overrides a hardcoded GPU request. Reuse the
matching x86 runtime for H200/L40S and keep GH200's ARM runtime separate.

Current launcher compatibility: the retained fresh-run launcher at
`/scr/kevinon/workspace/expo-ft-validation/20261005-online-r0-cube/launch/run_role.sh`
supports `ILIAD_GPU_TYPE` (with an H200 fallback). The repository's
`scripts/split/run_role.sh` still hardcodes `gpu:h200:1`; it must be generalized
before using it for L40S. Always set the type explicitly even when a launcher
provides a default, and keep fresh/resume launchers consistent.

**SFT owns normalization.** For mixed20 SFT with robot0_10 demos, actor input
normalization and action unnormalization use the mixed20 checkpoint's embedded
stats on learner and inference. `ROBOT_DEMOS` only selects replay initialization. Do not
substitute robot0_10 stats or recompute normalization during launch. The loader
restores the SFT config and checks its identity; EXPO optimizer/critic settings
come from `configs/model/expo_ft_pi_config.py`.

The recent robot0 baseline is `NUM_ROBOTS=1`, `NUM_UPDATES=3`, `BATCH_SIZE=64`,
`UTD_RATIO=20`, `FSDP_DEVICES=1`, `WARMUP_EPISODES=10`,
`CHECKPOINT_INTERVAL=1000`, `ROLLOUT_DASHBOARD=true`, `ROLLOUT_MODE=manual`.
`run_role.sh` currently sets `offline_ratio=0` (demo-seeded replay),
`replan_steps=8`, `delay=0`, episode updates and `configs/task/pick.py`.
For two robots set `NUM_ROBOTS=2`; one round then includes both episodes.
Robot count must remain unchanged when resuming an existing run.

Use `ROBOT_DEMOS` in the profile for both one-robot and two-robot runs. Each
entry initializes the corresponding robot's replay buffer:

```bash
NUM_ROBOTS=1
ROBOT_DEMOS=("/path/to/robot0_hdf5")
```

For two robots:

```bash
NUM_ROBOTS=2
ROBOT_DEMOS=("/path/to/robot0_hdf5" "/path/to/robot1_hdf5")
```

The array must contain exactly one nonempty absolute path per robot, without
Apptainer bind delimiters `:` or `,`. The learner binds each read-only at the same
absolute path inside the container and passes repeated `--robot_dataset_path=...`
flags, seeding each buffer from its corresponding dataset. Keeping the real paths
in checkpoint metadata lets resume detect a changed path or robot order. These
datasets must already use the model's canonical frame (including
robot1 mirroring during conversion); initialization does not mirror them again.
This uses `offline_ratio=0`, as set by `run_role.sh`. Inference does not load or
mount demos. The same SFT checkpoint/config/normalization still serves both robots.
The current launcher accepts only this array form; remove the old `DEMO` field
when updating an older profile.

For direct `train_pi_robo.py` use, pass one `--robot_dataset_path=PATH` per robot
in index order and omit `--dataset_path`; `--num_data` limits episodes separately
for each path. New runs using this mode record their ordered paths and limit in
`checkpoints/replay_seed.json`. Resume must use the same mode, ordered paths and
limit, and preserve the dataset contents at those paths. The marker checks paths
and the episode limit, not dataset contents. Restoring an existing run reloads
these demos before its saved per-robot online replay on every learner node; this
option cannot retrofit legacy checkpoints or add a robot to a one-robot checkpoint.

The Python entrypoint retains `--dataset_path` for compatibility with older
checkpoints: those runs seeded the entire demo dataset into buffer0. Use their
original legacy resume command/settings, rather than converting that saved run
to `--robot_dataset_path`. This compatibility flag is not a second demo setting
in new launcher profiles.

### Launch and readiness

For eight GPUs, the launcher runs one JAX process per node with four local GPUs,
loads the site OFI plugin, binds `/dev/cxi*` and staged `fabric-libs/`, and uses a
shared JAX cache. Both nodes need the same source/inputs and ordered demo replay.
Only rank 0 owns the WAN transport, W&B and policy export. A fresh environment
must stage the tested OFI dependencies; do not replace the container's core
libraries. Check NCCL logs for the intended libfabric/CXI path when fabric changes.

Run long-lived launch commands **inside tmux on the appropriate login host**.
For each role, set the Slurm step walltime from that role's allocation's actual
remaining time at launch. Do not impose an arbitrary shorter `STEP_TIME`, or copy
the short interactive learner lifetime onto a long-held actor allocation. A step
timeout kills training even when the GPU allocation remains active. On 2026-10-13,
an unintended 80-minute step limit terminated both roles before their allocations
expired. Recompute walltime after allocation/staging; preserve the parent hold.

WS tmux only attaches to that remote tmux; it does not own `srun`. Running
`ssh ... 'run_role.sh ...'` directly in WS tmux leaves the Slurm workload tied to
that SSH session. On 2026-10-12 a lost Delta SSH connection cancelled both learner
ranks, while the held GPU allocation survived. A WS tmux pane alone does not
protect remote work from SSH disconnection.

Create/reuse a remote login-node `online-ft` session with separate `learner`,
`save`, and (on the inference login host) `inference` windows. Start the existing
launcher in that window, then attach from WS with `ssh -tt HOST 'tmux attach -t
online-ft'`. Record the actual login hostname and reconnect to that same host.
Keep the shared relay in remote login-node `links:relay` as well, with the WS
`links:relay` pane attaching to it. Reuse existing remote sessions/processes;
never start a second learner or relay merely because an attachment disconnected.
If the relay controller exited, its SSH children may still own all 64 ports.
Listeners alone are insufficient: transport rejects `relay-state.json` once its
heartbeat is three seconds old. The controller cannot adopt orphan tunnels;
stop only that relay's exact SSH children, then restart its existing command in
remote `links:relay`. Never launch a duplicate controller over occupied ports.
A forwarded SSH-agent socket may need reconnection even
while established tunnels survive. Remote tmux protects process lifetime, not
network availability or application timeouts.
For independent learner/save views in two WS panes, use a grouped remote tmux
session (`tmux new-session -d -t online-ft -s online-save`, then select its `save`
window); two attachments to the same session otherwise switch windows together.

Inside those **remote tmux** windows:

```bash
# Delta login; include the shared relay mounts from section 4 when reusing links.
bash "$LAUNCH/run_role.sh" learner "$RUN" "$PROFILE"
# Stanford Slurm login, reached through an interactive SSH connection:
bash "$LAUNCH/run_role.sh" inference "$RUN" "$PROFILE"
```

`LAUNCH` is a deployed matching launcher directory containing `common.sh` and
`run_role.sh`; it need not be copied into every new run. Each host has its own
absolute `PROFILE` path with consistent values. The launcher starts Slurm steps;
do not nest it inside an existing `srun` compute shell.

Readiness: expected demo count loaded; both learner ranks running; no transport
failure; initial `POLICY_READY version=0`. The TUI may wait for robot connection
or reset until the WS client is started. Do not start fake clients against the
live run just to probe readiness. See section 8 for real client startup.

### Saving, resume and colocated execution

In a separate learner/save pane:

```bash
bash "$SOURCE/scripts/request_checkpoint.sh" "$DELTA_RUN_ROOT/$RUN/checkpoints"
```

Each Enter requests a save after the current round's updates. Wait for `Manual
checkpoint saved ...`; a request message is not save completion. Automatic saves
use fixed global-transition multiples (1000, 2000, …), independent of manual
saves. A round ending at 1013 saves step 1013; the next boundary stays 2000.
Manual and automatic requests at the same boundary save once.

For Online FT resume, use the existing run's full checkpoint, split ledger and
robot replay files; keep robot order/count and demo identity. Use fresh sidecars,
mailboxes and shared `SPLIT_SESSION`, while reusing SSH tunnels. The current
`run_role.sh` is a **fresh-run** launcher and refuses trained outputs. It has no
general resume switch: use the established resume launcher after checking its
arguments, or launch `train_pi_robo.py --resume` in the same container/fabric
environment. Omit `--overwrite` and learner model-config overrides; checkpoint
settings are restored. The retained `run_role_resume.sh` is a dated reference
with a hardcoded step guard, not a generic script to execute unchanged.

`--split_role=colocated` uses the same round/replay path on one host, without WAN
transport or relay. Inside an allocated matching environment, launch
`train_pi_robo.py` with `--split_role=colocated`, the same SFT/base/demo, output,
batch/UTD/update/save settings, and `--client_host=0.0.0.0 --client_port=8102
--rollout_dashboard --rollout_mode=manual`. Pass flags explicitly; profile names
are launcher inputs, not training CLI flags. `--split_role=local` is the legacy
loop and is not an alias for colocated.

For ILIAD training, keep `APPTAINERENV_NUMPY_MADVISE_HUGEPAGE=0` in the
Apptainer launch environment (`NUMPY_MADVISE_HUGEPAGE=0` inside the container).
This disables NumPy's huge-page advice for this process; do not change the
node-wide transparent-huge-page setting.

When resuming a Delta run on ILIAD in colocated mode, copy the complete selected
checkpoint (`agent`, `params`, `model_config`, `_CHECKPOINT_METADATA`), its
`split-<step>.json`, both robot replay directories, `replay_seed.json` and
`wandb_id.txt`. Keep the original ordered demo paths visible through container
binds to the matching ILIAD subsets; the replay seed marker compares paths
literally. The same `output_dir` also determines the video path sent to WS:
bind the ILIAD run directory at the existing WS video-run path inside the
container, and use that WS video root as `--output_dir`. This preserves WS video
storage while checkpoints and W&B remain in the ILIAD run directory.

## 7. Eval: saved local weights or a remote checkpoint

Use one H200 and the same source/container/cache conventions. Eval does not need
demo replay or an optimizer. Select robots explicitly (`--robots 0`, `1`, or
`0 1`) and set episode count explicitly; do not rely on older launcher defaults.

In the ILIAD compute container, with a matching transport sidecar and fresh
mailbox already started:

```bash
python -m expo_ft.eval.server \
  --mailbox /mailbox --base-params "$BASE_PARAMS" \
  --experiments-root /iliad/u/kevinon/experiments/expo-ft \
  --client-video-dir /scr/kevinon/workspace/expo-ft-fork/data/videos \
  --task configs/task/pick.py --robots 0 1 --episodes 30 --base-port 8202 \
  --weights "$SAVED_TRAINABLE_WEIGHTS"
```

For remote receipt omit `--weights`. Start each sidecar in its respective compute
container with `python -m expo_ft.distributed.transport --config /link/transport-ROLE.json`.
The sidecar and application must see the same mailbox. Sender/receiver wrapper
examples are indexed in section 10. Loading saved weights does not require
retransmitting them or launching the sender. The current receiver still uses a
transport mailbox; reuse its normal wrapper rather than inventing a separate server.

Delta compute, CPU-only sender using the learner-side mailbox:

```bash
# Already-exported packet: keep its embedded checkpoint path/run ID.
python -m expo_ft.eval.send --mailbox /mailbox --weights "$TRAINABLE_WEIGHTS"
# Or export a completed SFT step and send it:
python -m expo_ft.eval.send --mailbox /mailbox --kind sft \
  --checkpoint "$FULL_SFT_STEP" --training-run-id "$SFT_RUN" \
  --checkpoint-path "sft/$SFT_RUN/checkpoints/$STEP"
# Or export a completed online step:
python -m expo_ft.eval.send --mailbox /mailbox --kind online \
  --checkpoint "$ONLINE_STEP" --training-run-id "$ONLINE_RUN" \
  --checkpoint-path "online/$ONLINE_RUN/checkpoints/$STEP" \
  --initial-sft-checkpoint "$INITIAL_SFT"
```

Use a compute step for export, even if CPU-only. Do not reload/export a packet
already available. Keep the sender's root-relative checkpoint path unchanged on
ILIAD; model data belongs at that training checkpoint, eval results in a new
`eval/<eval-id>/`. See the archive README for records.

Receiver controls: `R` arms one receipt, automatically locks after it; `S` saves;
`E` starts eval only when saved. A packet loaded from its canonical saved path is
already saved. `E` does not save/hash everything again. While eval is active,
checkpoint receipt is disabled; leaving eval releases the child GPU model and
returns to receipt mode. Quitting the receiver wrapper may also stop its sidecar:
then restart both transport endpoints before sending again, preserving the relay.

During eval, `D` discards robot0's current attempt and `F` discards robot1's
(lowercase also works). The selected rollout finishes its in-flight RPC/model
call, stops dispatching actions and resets to READY; the other robot continues.
Discarded attempts do not enter `episodes.jsonl` or the completed/success counts,
and the next attempt uses the same evaluation episode number.
At READY, D/F instead undoes that robot's most recently completed attempt:
the WS first checks that its video writer finished, deletes only the files owned
by that attempt, and the eval process removes its JSONL row and restores the
completed/success counts and previous result. If video is still saving, nothing
is deleted and the TUI asks you to press D/F again. Undo does not move the robot.
Only one completed attempt can be undone before the next rollout; repeated keys
cannot delete older history. Once a new rollout starts, D/F applies to that
rollout, not the preceding result. Resetting robots are not eligible yet.
The same keys work in `eval_sft_robots.py`. Eval remains open at the target count
so the final result can also be undone; use Esc (receiver) or q (standalone) to
finish. Starting again after undo collects the replacement episode.
This requires the updated eval server and WS client. The separately configured
HQ `record_camera` recorder is not supported for completed-episode undo.
Cube records are independent: delete an unwanted capture in the Cube web UI.
This is not an emergency stop; it cannot interrupt an in-flight robot RPC.

The step limit comes from the **task config**, not `--episodes`. Current pick
uses `auto_reset_steps=80`; the same task content must reach the eval server and
WS client. There is no receiver `--max-steps` flag. Use an explicit task config
only when different settings are needed; don't generate a new script for a value
the existing config already supplies. Preserve the chosen config in the eval run.

The full-checkpoint alternative is `eval_sft_robots.py`, wrapped by
`scripts/pick/eval_sft_policy.sh` / `eval_policy.sh`. Set `SFT_CHECKPOINT` or
`ONLINE_CHECKPOINT`, `EXPO_EVAL_OUTPUT_DIR`, `EXPO_CLIENT_VIDEO_DIR`, and
`EXPO_EVAL_EPISODES=30`; select `0`, `1` or `both`. Use the RAM receiver for
trainable packets. Both paths keep robot clients separate from GPU preparation.

## 8. WS connections, robot clients and Cube recording

Keep existing forwards to the same inference host/port. Online uses 8102 for
robot0 and 8103 for robot1; eval uses 8202 and 8203. Only add missing forwards.
Use `links:online-tunnel` or `links:eval-tunnel`; create the named window there
if absent, following section 2. For example, in `links:online-tunnel`, with the
verified compute host:

```bash
ssh -F /scr/kevinon/.ssh/config -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -N -L "127.0.0.1:8102:$INFERENCE_HOST:8102" scdt
```

A healthy existing forward that currently reports connection refused can simply
be waiting for the GPU server. Do not restart authentication/relay for that alone.

Robot hardware settings come from `configs/robots/robot-{0,1}.json`: NUC endpoint,
HID path, camera serial/eye, resolution/FPS/crop, mirror, buffer, reset and bounds.
Read the requested config; do not silently change camera settings or open devices
as server preflight. Enumeration/hardware checks require appropriate authorization.
The current robot0 wrist setting is 720p/15fps/no crop; side is 1080p/15fps.
Future run requirements take precedence over this dated example.

Deferred online/eval starts verify fresh physical joint telemetry against each
robot's `reset_joints`, both after `reset_only` and immediately before the first
camera observation/inference. `reset_joint_tolerance_rad` defaults to `0.1` in
`configs/task/real_base.py` and can be overridden in the robot JSON. Equality is
accepted; a larger maximum absolute joint error triggers exactly one joint-home
retry. The retry does not run the success-drop hook, move-up, or a gripper command.
For the bounds success-drop reset, the initial home is also verified before
reading reset Z/orientation or sending the drop target.

If a start needed that retry, the start is cancelled without an episode, frame,
or replay transition. Manual mode returns that robot to READY and requires a new
start key; auto mode rechecks the recovered pose and proceeds. A repeated error
or invalid/unavailable joint telemetry leaves only that robot BLOCKED, preserving
the client connection. Start keys do not retry a BLOCKED robot. Use `r`/`t` to
explicitly reset it; this also works for BLOCKED robots in auto mode. The other
robot can start and finish independently. Online rounds still wait for both
robots before learner updates; a headless auto run without a dashboard reports a
blocked round after the healthy peer finishes. Direct and receiver eval show the
same notice and permit starting the remaining READY robot.

The guard requires fixed joint-home resets (`reset_random=False`). Legacy
`reset` RPCs retain their existing behavior; the guard applies to the deferred
`reset_only` / `start_episode` protocol. Logs include `RESET_GUARD` with target,
fresh joints, maximum error, tolerance, and retry outcome. Mock tests validate
control flow; physical reset timing and motion still require an authorized run.

When authorized to start **robot0** (otherwise leave this typed, without Enter):

```bash
source /scr/kevinon/env.sh
cd /scr/kevinon/workspace/expo-ft-fork
EXPO_CUBE_SNAPSHOT_SOCKET=/scr/kevinon/tmp/cube-tracker/robot-0.sock \
  client/.venv/bin/python -m client.run_client \
    --host 127.0.0.1 --port 8102 \
    --config-task-path configs/task/pick.py --robot-config configs/robots/robot-0.json
```

For robot1 change socket, port and robot JSON together. For eval change the port
to 8202/8203 and match the eval task. Existing `run_sft_eval_client.sh 0|1` and
`run_workstation_rollout.sh 0|1` wrappers are also available. Do not start robot1
for a robot0-only run. `--video-encoder-threads` defaults to 2 per encoder on WS;
change it on the client only when needed. Video streams are saved per camera.

For Cube capture, use a new save root for each new online/eval run; resume reuses
the existing root. **Reuse the fixed socket directory
`/scr/kevinon/tmp/cube-tracker` for online and eval**; do not create a dated or
run-specific socket directory. Robot clients use `robot-0.sock` / `robot-1.sock`
inside it, and the web server uses that same directory. Only the recording save
root and experiment label change between runs. The directory must be owned by
the current user and mode `0700`; an existing `0755` directory causes client
startup to fail even though it is writable.

Start the existing web server, not a new implementation:

```bash
install -d -m 700 /scr/kevinon/tmp/cube-tracker
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 client/.venv/bin/python \
  -m client.cube_tracker.server --save-root "$CUBE_SAVE_ROOT" \
  --socket-dir /scr/kevinon/tmp/cube-tracker --robots 0 --port 8765
```

Set the UI experiment label to `online/<run-id>` or `eval/<eval-id>`. For two
robots use `--robots 0 1` and separate client sockets. On the Mac forward WS port
8765, then open `http://localhost:8765`. Cube capture uses the client's existing
camera producer. Capture/results/deletions persist immediately; switching save
roots does not erase old records. It does not start rollout or automatically
merge records into ILIAD. The socket option must be present when the client starts.

In the Cube web, **Calibrate** captures top-left, top-right, bottom-right and
bottom-left with the robot shown at the top. Place the cube flat against both
inner walls, aligned with the edges. The fourth Capture automatically fits and
applies calibration; no center capture or Apply step is required. Geometry in
`configs/cube_tracker/geometry.json` uses the supplied STL's **185.12892 mm inner
square**, 8.3325 mm rim height above the floor, and the 3MF's 30 mm printed cube.
It assumes the plate was printed at the STL's original scale.
Calibration photos are separate from trajectories. `calibration_state.json`
under the save root preserves progress, active calibration and old versions;
old records retain their original coordinates. Failed fits leave the previous
calibration active. Shared `configs/cube_tracker/robot-{0,1}.json` files own the
current calibration: completing four captures also atomically updates that robot's
file. New and resumed web sessions read the shared value; historical records keep
their original calibration by ID. Do not copy calibration into a per-run directory
or override `--calibration-dir` for ordinary online/eval launches. This option selects
an alternative **read/write** config directory; offline demos never update it.
Camera/plate movement requires recalibration. Updating this feature requires restarting only the Cube web
server with the same arguments, then refreshing the browser.

Changing the socket path only requires matching WS client/web settings, not a
learner or actor restart. Reconnecting the robot client can reset hardware, so
do not restart it during rollout. When only switching recording roots, restart
the web with the new root and keep the fixed socket path. Each socket belongs
to one live client; never unlink a live socket or run two clients for the same
robot on that path. Clients create/remove the socket on start/clean exit. Before
removing a stale socket, confirm its owner process has exited and there is no
Unix listener; remove obsolete empty socket directories with `rmdir`, keeping
recording directories and images intact.

The inference/eval TUI controls rollout. In online mode, `0`/`1` starts the
corresponding READY robot or stops/discards its active attempt. Space starts
READY robots, `m` switches auto/manual, `r`/`t` retries reset for a READY or
BLOCKED robot, and `q` stops inference. Online letter shortcuts also accept
their Korean 2-set keyboard equivalents (`ㅡ`, `ㄱ`, `ㅅ`, `ㅂ` respectively);
SSH delivers text rather than physical key codes. Unknown keys produce a notice,
and interpreted commands/status are logged. The former online D/F commands
are replaced by the numeric toggles. The in-flight RPC/model call finishes, no further actions
are dispatched, and the streamed attempt is discarded before reset. Its video,
replay data and training counters are discarded; the other robot continues.
An accepted numeric stop request switches AUTO to MANUAL immediately. After reset, the
discarded robot waits at READY for a new start; it never automatically retries.
READY or already accepted episodes cannot be drained in online training. Cube
web records are independent: remove an unwanted capture there separately.
Deploy learner, inference and WS client code together for this protocol.
Robot reset can happen on client
connection even in manual mode. Let the user operate these controls. Timing/Hz
and frame-age displays are described in the implementation docs.

### Collection, teleoperation and camera alignment

These commands access hardware. Run only when authorized, with the relevant
controllers/devices available; an alignment viewer must not compete with a live
robot client's camera producer. From the WS repository root:

```bash
client/.venv/bin/python -m client.teleop_spacemouse \
  --robot-config configs/robots/robot-0.json --measure-bounds
client/.venv/bin/python -m client.teleop_two_robots \
  --robot0-config configs/robots/robot-0.json \
  --robot1-config configs/robots/robot-1.json --keep-vertical --use-bounds
ROBOT_ID=0 NUM_EPISODES=50 SAVE_ROOT=/scr/kevinon/data/NEW_COLLECTION/robot0 \
  bash scripts/pick/collect_data.sh --keep-vertical
client/.venv/bin/python scripts/align_cameras.py \
  --dataset-root /absolute/path/to/raw-dataset
```

Omit `--dataset-root` for live-only camera alignment. Use the graphical WS desktop.
The [robot semantics guide](multi_robot.md#teleoperation-and-collection) describes
reset/bounds, collector discard keys and alignment controls. Device mappings
remain in the robot JSONs; no command here changes them automatically.

To enable Cube capture during collection, use `CUBE_CAPTURE=1` with the same
collector. The web runs separately on WS port **8766** (online/eval remains 8765):

```bash
# WS terminal 1, from the repo root after sourcing env.sh:
CUBE_CAPTURE=1 CUBE_SOCKET_DIR=/scr/kevinon/tmp/cube-collection \
  ROBOT_ID=0 SAVE_ROOT=data/pick_cube_balance_NEW/robot0 \
  bash scripts/pick/collect_data.sh --keep-vertical
# WS terminal 2, from the same repo:
client/.venv/bin/python -m client.cube_tracker.server --port 8766 --robots 0 \
  --socket-dir /scr/kevinon/tmp/cube-collection \
  --save-root data/pick_cube_balance_NEW/robot0/cube-records
```

Open `http://127.0.0.1:8766` on WS. Capture after reset/cube placement and **before
moving the SpaceMouse**; then collect as usual. The collector prints the matching
web command. No ILIAD or extra camera reader is involved. For robot1, change both
robot selections and save roots; concurrent separate web servers need distinct
ports (e.g. 8766/8767). Use distinct collection save roots for different datasets.
The web persists every capture/edit immediately, including failed/discarded
attempts, independently of trajectory success. Success/Fail labels stay manual.
`records.jsonl` source `collection_attempt_id` matches the saved `traj.hdf5`
attribute `cube_collection_attempt_id`, even after trajectory folders are
renumbered. Failed/discarded attempts have no retained HDF5; do not join by the
web's displayed trajectory number. Capture remains optional, not a start gate.

## 9. Verification, stopping and troubleshooting

Routine setup requires input/config checks and real startup readiness, not a
five-round test before every experiment. For changed model/distributed code use
the appropriate isolated tests on compute: `tests/gpu/split_wan_smoke.py`,
`tests/gpu/multinode_validation/`, `tests/gpu/robot_eval.py`. Recorded/mock clients
run on compute, never through live WS/NUC endpoints. Preserve the historical
20260927 five-cycle and 20260928 multinode validation evidence; its launchers have
dated allocation guards and are not current experiment commands.

| Symptom | Check/action |
| --- | --- |
| Relay shows 64 but transfer shows 0 | Learner's actual container-visible live state file, timestamp and directory bind; never use a copied snapshot |
| `transfer-stats.tmp` missing | Telemetry output and existing relay reader must agree on a writable mounted path |
| `/model-cache` read-only | Fix the cache bind for the next launch; base/source can remain read-only |
| `peer RAM transport restarted` | Restart the application/sidecar pair with fresh mailboxes, not the SSH relay |
| TUI present but not ready | Inspect model initialization and `POLICY_READY`; don't press rollout keys as a test |
| tmux command appears but doesn't run | Check the foreground process, not just `pane_current_command=bash`; an agent holding script is not an idle prompt |
| WS SSH attachment disconnected | Reconnect to the same login host; inspect remote tmux, Slurm steps and compute processes before restarting. Reattach if alive. If the learner exited, resume the last complete checkpoint with fresh application/transport sessions; do not release the held allocation. |
| Model/config/norm mismatch | Use the exact checkpoint-owned assets and matching source; do not override validation |

Inspect `learner.log`, `learner-rank-1.log`, `inference.log`, `transport-ROLE.log`
and `nccl.*.log` as appropriate. Keep startup/model loading, rollout, replay/update
and policy transfer timings separate. `through_inference_ready_seconds` includes
waiting for transfer; it is not just GPU installation time.

When stopping a run, request/wait for a checkpoint first if continuation is
needed. Ctrl+C or connection loss does not guarantee a final save. Stop only the
intended client/application/transport processes. For a verified workload step,
`scancel --signal=TERM JOB.STEP` leaves a separately held allocation intact;
first inspect the parent holding process/traps. A single Ctrl+C at `srun` may
only print status, so verify it exited. Never use `scancel JOB` unless explicitly
asked to release that allocation. Preserve unrelated forwards and jobs.

## 10. Reference files and legacy paths

Recent retained WS examples are indexed in
`/scr/kevinon/workspace/expo-ft-tools/README.md`: online/resume (20261005), six-run
SFT/conversion (1005), and eval (20261006). They are examples of complete bindings,
not scripts to rerun unchanged. The tools index contains no separate run procedure.
The ILIAD archive README owns record/storage details; this guide owns execution.

The repository still contains generic upstream single-host EXPO/RTC examples in
`scripts/pick/` and `scripts/dynamic_pick/`. Their embedded dataset/model paths,
legacy overrides and resume defaults are not this deployment's configuration.
RTC uses `train_offline_rtc.py` and `RealTimeEXPOFTLearner` with explicit delay/
prefix settings; it is not selected by the split setup above. Do not substitute
these legacy wrappers while preparing the current SFT/Online FT/eval workflow.
