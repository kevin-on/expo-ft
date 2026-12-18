# Dashboard sockets

The WS web process can use these private Unix stream sockets with the standard
library alone. The experiment owns the sockets and continues when a viewer
disconnects. Existing commands without socket options keep their CLI behavior.

```text
WS web → WS robot0.sock / robot1.sock → client.run_client → last observation and camera buffer
       → WS eval.sock   → SSH → GPU node eval.sock   → expo_ft.eval.server
       → WS online.sock → SSH → GPU node online.sock → run_inference
```

## Launch

Create a dedicated directory owned by the experiment user with mode 0700 on
each host. Use short paths on local storage. Each socket has mode 0600.
Binding an occupied path fails. Check for a live owner before removing any
socket left after a crash.

On WS, add `--dashboard-socket "$ws/robot0.sock"` or
`--dashboard-socket "$ws/robot1.sock"` to the corresponding existing
`python -m client.run_client` command. The optional cube recorder uses a
different socket and remains independent.

For the multi-robot launchers, set `EXPO_DASHBOARD_DIR` in the GPU profile
to an absolute directory on the allocated host. The launcher binds it to
`/dashboard` in Apptainer. For direct invocations use these extra arguments.

- Eval takes `--dashboard-socket /dashboard/eval.sock`.
- Split inference or colocated Online FT takes
  `--dashboard_socket=/dashboard/online.sock` with `--rollout_dashboard` and
  `--rollout_log=PATH`. Keep `--rollout_mode=manual` for operator starts.

A terminal remains usable when attached. With a socket, the GPU process can
also run without a TTY. Keep the experiment independent of the SSH forward.
On WS, forward only the active service using the allocated compute host and
the **host** path from the profile. For example, for Stanford eval use

```sh
ws="/tmp/expo-$USER"
mkdir -m 700 -p "$ws"
ssh -NT -o ExitOnForwardFailure=yes -o StreamLocalBindMask=0177 -J scdt \
  -L "$ws/eval.sock:$EXPO_DASHBOARD_DIR/eval.sock" "$COMPUTE_HOST"
```

For Online FT substitute `online.sock` at both ends. Camera traffic stays on WS.
The existing rollout transport, control frequency, and record writers are unchanged.

## Protocol

Open one connection per request. Send one UTF-8 JSON object followed by a newline
(up to 4096 bytes including the newline). Read one JSON line. On success,
`ok` is true and exactly `image_bytes` bytes follow it, zero for non-image calls.
On failure the response is `{"ok":false,"error":"..."}`. A lost reply does not
cancel a submitted command. Refresh status before deciding whether to retry.

```python
import json
import socket

def call(path, action, **kwargs):
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(path))
        s.sendall(json.dumps(dict(action=action, **kwargs)).encode() + b"\n")
        with s.makefile("rb") as f:
            reply = json.loads(f.readline())
            if not reply["ok"]:
                raise RuntimeError(reply["error"])
            image = f.read(reply["image_bytes"])
            if len(image) != reply["image_bytes"]:
                raise EOFError("Incomplete frame")
            return reply, image
```

All sockets support `{"action":"status"}`. The response contains `state`.
JSON object keys for robot indices are strings. In requests, `robot` is an integer.

### WS, read only

`state` holds the last physical observation with `environment_id`, `observed_ms`,
`cartesian_position`, `joint_positions` and `gripper_position`. It can predate a
deferred reset. It is null before the first observation. Queries require one
active environment and never poll the robot.

`{"action":"frame","view":"side"}` or `"wrist"` reads the latest available
frame from the configured physical eye. The `frame` header has `shape` (HWC),
`dtype`, `pixel_format` (BGR/BGRA), `camera_id`, `environment_id`,
`frame_timestamp_ms` and `buffer_sequence`. The payload is row-major, at
capture resolution, before mirror, crop, resize or PNG encoding. Consecutive
reads may return the same frame. Finish one request per view before starting
the next one to avoid accumulating full-resolution frames in memory.

### Eval and Online FT

Command replies include `accepted`. This indicates submission. Use status to
observe execution. Both accept `start`, `reset`, and `discard` with a robot
index, for example `{"action":"start","robot":1}`. Use `start_all` for ready
robots. `stop` has the same scope as the corresponding CLI quit command.

- Eval also accepts `arm` and `disarm` for checkpoint reception, `save`, and
  `{"action":"begin","episodes":30}` for a saved checkpoint. The worker
  rechecks readiness and episode limits. `discard` on a ready robot can undo
  its last episode. `stop` exits the worker and retains the receiver. Use
  `quit` to close the idle receiver and remove the socket. Inspect
  `state.meta`, `state.saved`, `state.launching` and `state.worker`. During eval
  `state.worker.robots` contains individual status, steps and results.
- Online FT also accepts `manual` and `auto`. `discard` uses the existing
  drain and reset flow and switches to manual mode. `stop` requests termination
  of the run. Inspect `state.robots`, `state.phase`, `state.mode`, `state.round`,
  `state.policy` and `state.total_transitions`.

## CPU replay check

Run from the repo root with the EXPO-FT dependencies.

```sh
PYTHONPATH=.:tests python -m unittest test_dashboard_replay
EXPO_DASHBOARD_REPLAY=/path/to/fixture PYTHONPATH=.:tests python -m unittest test_dashboard_replay
```

The first command uses a small synthetic success/failure pair. The second plays
the available R0/R1 pairs (at least two steps per episode) at 10 Hz from a
canonical model-frame fixture with
`source_episodes.json` and `<episode_index>/traj.hdf5`. It reads `saved_observation`,
`action/cartesian_velocity` and `action/gripper_velocity`. Each eight-step chunk
starts at a distinct recorded pose within its pair. The mock policy returns the
recorded actions. Fixture episodes signal success at their last step.

The test compares CLI and socket starts, disconnects and reconnects during a
step, and checks actions, resets, eval JSONL and online transitions. It ignores
wall-clock timing differences. It uses the eval worker in a thread with a local
packet socket. Online FT uses the inference runner and checks the messages
received by the colocated learner mailbox. No hardware, GPU inference,
learner updates or live SSH forwarding are involved.

The active eval worker reports its archive directory name as worker.run_id and
per-robot undo_available. Online reports run_id (the training run name).
These fields let a WS observer associate sidecar records with a run. A discard
request still follows the worker's current state at execution time.

With dashboard sockets enabled on both sides, each successful start_episode
keeps the physical side image from the first observation on WS. No additional
camera read occurs. Each robot's recent list holds up to four completed
results with episode, steps, human, success and initial_id. Fetch
{"action":"frame","view":"side","initial_id":"..."} on that robot's socket.
Only an exact match is returned. Four attempts are retained on the WS client,
so a long disconnect or client shutdown can lose images. Eval undo removes
the result. Live previews still use frame without initial_id.
