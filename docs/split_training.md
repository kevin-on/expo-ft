# Separate learner and inference machines

For execution and handoff, start with the [operating guide](operations.md).
This document describes the current implementation, not historical experiments.
For a learner spanning two GPU nodes, see the
[two-node guide](multinode_learner.md). Rank 0 owns the WAN connection and replay
files; both ranks hold replay and run updates/checkpoint collectives. Inference
and the WS protocol remain unchanged.

This is an opt-in path in `train_pi_robo.py`. `--split_role=local` (the default)
keeps the existing single-process behavior. The split path supports synchronous
EXPO episode rounds, one or two robots, and `delay=0`.

The current DROID configuration enables `pi05_omit_image_keys=("right_wrist_0_rgb",)`
and requires companion OpenPI commit `19c1b33951bff0a80782a4d21cb552d641555d3f`
on both learner and inference hosts. OpenPI is a separate ignored checkout, so
merging EXPO alone does not update it. This skips the permanently masked dummy
camera in the pi0.5 prefix; the real side and wrist inputs remain present. The
full model config, including this option, participates in snapshot identity checks.

```text
WS robot clients <--> inference application <--> shared RAM <--> transport
                                                                      |
                                                        direct TLS or SSH relays
                                                                      |
                    learner application <--> shared RAM <--> transport
```

The model processes use `Channel.send/receive/send_buffer/receive_buffer`; they have no TCP, SSH,
hostname, port, or connection-count logic for the learner/inference link. The
inference application's existing WS listener is a separate connection.

## Data and update ordering

1. Learner publishes the parameters actually used by EXPO sampling: trainable
   pi0.5 parameters (including trainable vision leaves), image encoder, edit
   actor, and target critic. It does not send optimizer moments or frozen pi0.5
   base weights. This is more than just LoRA. Checkpoint EMA parameters are not
   substituted for the live actor parameters.
2. Inference verifies frozen-base and normalization fingerprints, model/task
   settings, tensor names/shapes/dtypes, and policy version before replacing the
   whole policy. It loads its fixed base once and does not initialize optimizer
   moments, a training critic, temperature, or a target actor.
3. Both robot episodes use that version throughout the round. The existing
   mirror/camera convention is preserved: robot0 side-right/wrist-left;
   robot1 side-left/wrist-right, with RGB, Cartesian state, and actual executed
   actions transformed together. Existing WS camera-view validation remains.
4. Immediately after each completed step, inference queues the **same** record
   returned by `collect_round`: pre-action observation, actual executed action
   (including clipping/human intervention), reward, mask, terminal and HIL flag.
   It copies mutable arrays before handing them to a bounded writer queue.
   Serialization and WAN communication happen off the robot worker. Transport
   payloads are never written to disk.
   At episode end the WS hands its video buffers to a background encoder before
   returning terminal info; normal MP4 encoding no longer delays the last record.
5. Learner admits only complete, correctly versioned episodes from both robots.
   With `checkpoint_buffer`, it durably writes one batch pickle per robot episode,
   then releases the received buffers and inserts records into replay in the
   existing robot order. Partial rounds never enter replay or training.
6. Warmup counts the current completed round: with `split_warmup_episodes=10`,
   updates first run after round 10 has been inserted (subject to the batch-size
   gate). Every batch is sampled after insertion, with replacement, for both
   colocated and remote split, one/two robots and one/two learner hosts. `num_updates=3`
   means three calls **per round**, with each call's UTD unchanged. Zero derives
   calls from collected transition count / `step_interval`. The stop count is
   also transitions across robots, and the final round can exceed it.
   Human-to-policy handoff polls are validated/transferred but omitted from replay
   and transition counters. A terminal poll closes the preceding retained action.
7. A new version is sent after updates, then installed before the next round.
   Warmup rounds reuse the installed version. Inference uses its own RNG stream;
   its barrier RNG state is included in the learner checkpoint ledger.
   The ledger also stores per-robot episode/success/transition totals for the TUI;
   resumed admission restores them and the completed-round count. Older ledgers
   reconstruct these totals from replay while loading it.

### Discarding an active online attempt

Split and colocated rollout dashboards use 0/1 to start a READY robot or discard
that robot's active attempt. Each robot has
an attempt counter within the round. Transition keys include
`session/round/robot/attempt/step`; only an accepted attempt sends `episode_end`,
including its attempt number. A drain races completion through one dashboard
lock: whichever wins determines whether the attempt is discarded or accepted.
Completed online episodes cannot be undone.

The collector finishes its in-flight operation and sends `episode_discard` with
the version, robot, attempt and number of transitions already sent. While waiting
for either robot, the learner polls these boundaries, receives/releases that
attempt's complete prefix, then replies with `discard_ack`. This also handles a
small boundary arriving before its image payloads. No discarded attempt reaches
replay, batch PKL persistence, training counters or updates. The other robot can
continue and its accepted episode remains available for the round.

After the ACK, the collector clears the WS attempt (waiting for any terminal
video save before deleting its owned files), resets and re-arms that robot. It
retries with a new attempt number in the same round and policy version. Accepting
Stopping with 0/1 switches the dashboard to MANUAL immediately, so the reset robot waits for
an explicit start. An already running peer continues its current episode.
Policy RNG may advance for inference already performed on the discarded attempt.
Persistent checkpoint/replay formats are unchanged; deploy both runner roles
and WS clients together. Legacy `role=local` does not use this protocol.

### Reset during learner updates

```text
Both episodes finish (WS encodes their MP4s in the background)
  -> learner receives, durably saves the round, and inserts replay records
  -> prepare_reset for the next round
       learner: updates -> checkpoint if due -> snapshot transfer
       inference/WS: reset both robots concurrently
  -> join policy installation AND both resets
  -> capture fresh observations -> next episode
```

After admitting a complete round into replay, the learner sends `prepare_reset`
for the next round **before** updating. Inference resets both robots in background
RPC workers while waiting for the normal `admit` and updated policy. The main
inference thread alone installs/samples the policy. Once the required policy is
installed and all resets finish, `start_episode` captures a fresh first observation
and collection begins. No initial frame or success check is taken during the wait;
mirror transforms and per-step streaming remain in the existing collector.

The first reset happens only after initial policy/config validation. Warmup uses
the same reset handshake even when no policy update is needed. On the final round,
the learner sends stop instead of reset permission, so there is no extra reset.
Checkpoint/resume cursors and learning settings are unchanged. `installed` still
acknowledges policy installation; it does not claim reset motion has finished.

Reset failures are checked while waiting for admission/policy. Session aborts are
also checked while waiting for resets, before any new rollout. Shutdown closes WS
connections before joining reset workers; a reset already sent to the NUC cannot
be cancelled by closing a connection. **Robots now move during the update interval.**

Deploy these changes to learner, inference and both WS clients together. The NUC
DROID server, OpenPI and WAN transport/relay implementation do not need changes.
Collection and evaluation keep ordinary reset. Local multi-robot training also overlaps reset and update (see below).
No hardware validation is implied by the isolated tests:
`python3 -B tests/test_split_reset_overlap_isolated.py` uses only the standard
library, in-memory peers and fake robots (no sockets, GPU or hardware imports).

### Background episode video encoding

Split inference requests `async_video=True` when creating training environments.
Each WS environment transfers ownership of completed `raw`/`record` frame lists
to one `EpisodeVideoWriter` thread and immediately replaces its own buffers with
empty lists. The encoder only sees those detached frames, never cameras, robot
RPCs or the next episode's mutable buffers. `get_info_for_step` returns terminal
info without waiting for normal encoding, allowing the last transition and
episode-end message to reach the learner. The encoding/MP4 settings are unchanged.

The writer retains at most one completed episode at a time. If a previous save
still runs when the next episode ends, submission explicitly waits and logs a
backlog warning rather than accumulating unbounded full-resolution video in RAM.
Normal environment close/disconnect drains the writer; forced process termination
cannot guarantee unfinished files are saved. Encoding errors remain nonfatal and
are logged, as in the synchronous path. Collection has its own asynchronous persistence worker; evaluation and single-robot
training retain their default video behavior. Local multi-robot training requests
the same background video writer as split training.

`python3 -B tests/test_async_video_isolated.py` checks terminal response while the
encoder is blocked, detached buffer ownership, bounded backlog, close/drain and
error reporting, without importing robot/camera code or running an encoder.

## Latency goal and RAM transport

The split exists to reduce **total experiment wall time**: use the larger GPU
allocation on Delta/DeltaAI for updates, and keep inference close to the WS on
ILIAD so rollout RPC latency stays low. Compare update time saved against the
entire post-update publication/transfer/install delay, not network MB/s alone.

`python -m expo_ft.distributed.transport --config PATH` runs independently of JAX
and NumPy. Large policies use `parallel_connections` (default 64); records/control
use a separate small-message pool (default 4). These are logical sockets; the
SSH adapter below creates the actual independent WAN connections.

The bulk path preserves the earlier compute-to-compute benchmark's mechanism:

1. Serialize the live policy directly into anonymous host RAM (`memfd`). It has
   no disk pathname; no intermediate snapshot is written into the checkpoint directory.
2. Seal the buffer against mutation and pass its descriptor to the sidecar over
   a Unix socket. Both processes reference the same pages; IPC does not copy the
   whole snapshot. This works across container boundaries when the Unix socket
   directory is visible to both; it does not need a shared `/dev/shm` mount.
3. The sidecar splits the buffer into 4 MiB chunks. Persistent TLS workers take
   the next chunk from a shared queue, sending `memoryview` slices directly and
   acknowledging each chunk. Faster links keep working while slower links finish;
   a failed link returns only its current chunk to the queue. No payload fsync.
4. The receiver preallocates one exact-size RAM buffer; each stream uses
   `recv_into` on its disjoint slice. After all ranges arrive, it verifies the
   whole-buffer XXH3-128 and seals the buffer. Only then is it visible to inference.
5. Inference receives a descriptor to those same RAM pages, deserializes and
   installs the complete candidate, waits for GPU readiness, and releases the
   receiver buffer. Frozen base weights stay resident; the snapshot is still
   the trainable actor, encoder, edit actor and target critic, not optimizer state.

Snapshots use the versioned `EXPOARR1` layout: a header, 64-byte-aligned C-order
array bytes, and a JSON manifest containing identity/version, shape/dtype and
byte ranges. GPU installation views the sealed receiver RAM directly, without
ZIP/NPY materialization or a second ZIP CRC scan. Transport XXH3 verification
and parameter identity/shape/dtype checks remain enabled; the receiver does not
scan parameter values for NaN/Inf. Host views stay alive until asynchronous device
copies finish, including on failure;
CPU installation uses owned copies because JAX can retain host buffers there.
Both peers must run this format; legacy ZIP snapshots are rejected. Persistent
checkpoint formats are unchanged. Normal model/replay checkpoints still use persistent
storage; they are not snapshot transport spools.

### Receipts, bounds and failure behavior

- A transport receipt means verified receipt in **RAM**, not disk persistence or
  replay insertion. Receiver pages are retained until application release; sender
  pages are released after the remote transport acknowledges. Small dedup receipts
  remain in RAM for the active session.
- A partial transfer is invisible. Independent link workers take jobs from a
  shared queue. A detected network failure puts only that job back in the queue
  before the failing worker backs off; healthy links keep sending and can take
  over the failed range. Completed ranges are retained. Offer/commit requests
  use the same pool, with no fixed first-link dependency. Record workers retire
  completed messages independently and can reach every configured peer endpoint.
- A repaired link rejoins without a model restart. A total routing outage keeps
  pending buffers in RAM until connectivity returns or the application times
  out. This does not make failure detection instantaneous: TCP/TLS connection
  setup uses `connect_timeout` (default 5 s), capped by `socket_timeout`; an
  established stalled socket still uses `socket_timeout` (default 120 s).
- **RAM transport process/node failure ends the session.** Generation IDs reject a restarted
  sidecar rather than silently forgetting delivered transitions or replaying physical
  commands. Restart both roles/transports with fresh session IDs/mailbox directories
  from a completed learner checkpoint. This differs from the old disk-spool design.
- The record queue remains bounded at 128. Pending sender buffers default to **8 GiB
  RAM**, receiver buffers to **16 GiB RAM**, maximum single payload to **8 GiB**.
  These are upper bounds, not preallocations. The proposed 64 GiB **disk** cap does
  not apply to this RAM path; it is not silently repurposed as a 64 GiB RAM budget.
  Transport config keys: `max_outbox_bytes`, `max_pending_bytes`, `max_message_bytes`.
- `mailbox`/`--split_mailbox` now names only a directory for the local Unix socket,
  locks and tiny diagnostic/session markers. Keep it node-local, private, short
  enough for a Unix socket path, and shared between the app and its sidecar.
- With `--checkpoint_buffer`, each complete robot episode is saved once as
  `robot-N/buffers/START-END.pkl` (12-digit global steps). The ordered raw
  transitions, including `is_success`, are unchanged. Both episode files are
  flushed/fsynced and atomically published before transport release, replay
  admission, reset permission, updates or checkpoint publication. No duplicate
  `received-rounds/*.records` archive is written; existing archives are left alone.
  Without `checkpoint_buffer`, transitions are kept in memory only.
- Resume accepts legacy per-transition `STEP.pkl` files, batch files, or a
  non-overlapping mixture. It checks that global steps through the checkpoint
  are present exactly once, then restores each robot in chronological order.
  Both split and local multi-robot checkpoints occur after complete rounds and
  therefore at batch boundaries; an interior-batch checkpoint is rejected before
  file cleanup. The lower-level replay reader supports partial batch cutoffs.
  Use `--resume --checkpoint_buffer` with the matching run and a fresh session;
  abandoned split replay suffixes are moved aside, not silently trained after
  restart. Model/optimizer and split checkpoint-ledger formats are unchanged.
- Backpressure, checksum/configuration failures and peer timeout abort the session.
  Physical commands are never retried by the transport. Do not delete a live
  mailbox or stop unrelated robot processes, listeners, SSH masters or allocations.
- Payload checksums use **XXH3-128** (`xxhash>=3.0.0`) for both snapshots and small
  messages; the wire field is `xxh3_128` (32 hexadecimal characters). Both applications
  and sidecars must use this version together, with a fresh session/mailbox when
  upgrading from SHA-256 payloads. Legacy payload metadata is rejected. Message IDs
  and model/normalization fingerprints still use SHA-256. TLS/SSH security is unchanged.
  Streaming verification/export is not implemented. The current cross-host
  path is covered by the recorded-data verification in the operating guide.

### Timing

The learner logs `POLICY_READY` and `split/*` W&B metrics:

- `update_seconds`: the round's actual update calls, including batch preparation
  and waiting for update results.
- `export_seconds`: GPU-to-host parameter gathering and RAM serialization.
- `hash_handoff_seconds`: sender XXH3-128 and local descriptor publication.
- `receive_seconds` / `verify_seconds`: receiver range transfer and full-buffer
  verification, measured on that receiver's own monotonic clock.
- `install_seconds`: deserialize, validate and install on the inference GPU,
  including waiting for the inference parameter cache to become ready.
- `through_inference_ready_seconds`: learner-observed time from the last update
  completion until the installed-version ACK returns. This includes intervening
  checkpoint/logging, export, transfer, install and control RTT. For the initial
  policy it starts before export. It does not require synchronized machine clocks.

The transport also logs `RAM_TRANSFER ... send_through_verify_seconds=...`.
Measure the real Delta -> ILIAD route before claiming the old WAN throughput is
preserved. A same-node test can validate copies/lifetimes and establish local
processing overhead, but cannot establish WAN or robot rollout latency.

## Transport configuration schema

The following examples describe the transport schema, not a launch recipe.
Resolve endpoints, credentials and relay state using [Experiment operations](operations.md).
Learner transport example:

```json
{
  "mailbox": "/local/scratch/RUN/learner-mailbox",
  "listen": ["0.0.0.0", 19001],
  "peers": [["INFERENCE_HOST_OR_FORWARD", 19002]],
  "parallel_connections": 64,
  "record_connections": 4,
  "chunk_bytes": 4194304,
  "token_file": "/private/expo-link/token",
  "tls": {
    "cert_file": "/private/expo-link/cert.pem",
    "key_file": "/private/expo-link/key.pem",
    "ca_file": "/private/expo-link/pinned-ca.pem"
  }
}
```

Provision a shared random token (32+ characters) and site-approved/pinned TLS
certificates outside the repository, with private-file permissions. TLS remains
enabled through relays. The explicit `allow_plain_loopback` option exists only
for isolated tests and is rejected for non-loopback listeners/endpoints. Both
ends must use the same `chunk_bytes` (default 4 MiB) for small-message routing.
The receiver chooses the bulk chunk layout. At most 8,192 chunks are allowed
per message to bound the missing-index header (default 8 GiB messages need only
2,048 chunks). Never put credentials into tracked JSON.

If direct compute-to-compute access is unavailable, run
`python -m expo_ft.distributed.relay --config PATH` on the authorized relay host:

```json
{
  "ssh_config": "/private/ssh/config",
  "ssh_host": "REMOTE_LOGIN",
  "connections": 32,
  "max_connections": 64,
  "listen_host": "127.0.0.1",
  "first_port": 20000,
  "destination": ["REMOTE_COMPUTE", 19002],
  "reverse": {
    "listen_host": "127.0.0.1",
    "first_port": 21000,
    "destination": ["LOCAL_COMPUTE", 19001]
  },
  "output": "/local/scratch/RUN/relay-endpoints.json"
}
```

Each SSH connection has both `-L` and `-R`: snapshots and transitions can share
the same SSH/WAN connections in opposite directions during an active job. The adapter
disables SSH multiplexing for these connections, never forwards an agent, and
cleans up only its own SSH children. It emits `peers` and `reverse_peers`; put
these lists into the appropriate transport configurations. TCP application
sockets still exist separately in each direction.

Route setup, SSH settings and relay reuse are documented in
[Experiment operations](operations.md#4-shared-ssh-relay-and-per-session-ram-transport).

The defaults expose forwarded ports only on each relay's loopback. A compute
host cannot dial another machine's `127.0.0.1`: supply an approved internal
forward to reach those listeners, or reachable bind/advertise addresses when
site policy permits. OpenSSH `GatewayPorts` policy can restrict reverse binds;
do not assume requesting a non-loopback address makes it accessible. Configure
and verify both routes before starting model applications. This adapter does
not install credentials or change sshd/firewall policy. Each SSH child has its
own worker: startup failures/disconnections remain DOWN until the operator
presses `a` in the relay TUI. One keypress schedules one attempt in an available slot,
reusing that slot's identical local/reverse ports. Failed manual attempts
do not retry themselves. Startup concurrency/spacing and a shared failure cooldown
still limit connection attempts. Healthy tunnels and transport-level chunk retries
continue independently. The UI reports SSH listener state, not application readiness.
`q`, Ctrl+C or SIGTERM cleans up all owned SSH/ProxyJump process groups.
Preserve shared tunnels across sequential runs; stop them only within authorized cleanup.
The TUI activates on a terminal; `--no-tui` selects logs only and `--log-file PATH`
retains diagnostics without corrupting the TUI. The endpoint JSON is published
while links start; it describes
stable routes, not proof that every link is ready. `first_port` and
`reverse.first_port` also preserve endpoints across whole-adapter restarts, so
live RAM transports can reconnect. If endpoints change, restart a fresh session
with the updated configuration.

## Execution

Source deployment, shared relay setup and model launch belong to
[Experiment operations](operations.md). Use its checkpoint-owned configuration
and normalization procedure for both roles; do not reconstruct model settings
from historical launch flags.

## Verification

See the [test inventory](../tests/README.md) for regression and integration commands,
and the [operating guide](operations.md#9-verification-stopping-and-troubleshooting)
for the current two-machine deployment and exact mock rerun procedure.

Latest fork-based verification (2026-09-27): H200 x1 inference / GH200 x4 learner,
10Hz recorded playback, batch64 / UTD20 / three updates. Five steady cycles had
median47.68s total and9.52s update-end through installed ACK. Snapshot receive
was7.68s, GPU installation0.21s. Initial/first updated GPU parameters matched
exactly;34 batch-PKL files and final checkpoint restore passed. This does not
establish cross-platform action identity, real-robot timing or task success.
The detailed report lives at
`/scr/kevinon/workspace/expo-ft-validation/20260927-fork-10hz-5/REPORT.md`.

### Local multi-robot execution

`--split_role=local --num_robot=2` uses the same asynchronous workstation video
writer and deferred reset RPCs. After both episodes are saved/inserted into replay,
it starts both resets while the learner updates in the calling thread. Before the
next rollout it waits for JAX updates and both resets, then reads fresh observations.
The final round starts no extra reset. Local warmup remains 10 episodes per robot;
`--split_warmup_episodes` only controls the split learner. No inter-machine policy
snapshot or transport sidecar is needed in local mode.

### Interactive relay sizing and throughput

The relay starts 32 tunnels by default, with up to 64 prepared route slots.
Its English TUI uses `a` to add one, `d` to remove one, and `q` to close its owned
SSH processes. A disconnected tunnel stays down until the user adds a tunnel;
there is no automatic SSH reconnect. Closing a link may retry its unfinished
chunk; closing all links pauses delivery subject to application timeouts.

The learner transport publishes current chunk-ACK throughput, payload progress,
and recent completed receive throughput in a tiny shared status file. Reporting
runs on a separate thread, uses atomic replacement without fsync, and never
copies payloads. Completed averages exclude hash verification/SSH setup/GPU
installation. See [Experiment operations](operations.md) for configuration paths and setup.
