# Coordinated SFT and online evaluation

`eval_sft_robots.py` owns one GPU model and a terminal dashboard. It supports
robot0, robot1, or both. Model loading is described in [model_config.md](model_config.md).
No checkpoint-config branch changes were merged.

## Execution

All setup/launch commands are in [Experiment operations](operations.md), including
SFT/online checkpoints, one/two robot selection, client forwards, video encoder
threads and Cube capture. The RAM receiver is the usual trainable-packet path;
this document describes the underlying coordinator and recorded timings.

## Coordination and output

The GPU terminal shows each robot's status, step count, completed episodes,
success count and last success/failure. Each robot resets independently. Once
**all selected robots are ready**, Space starts one round. Space while busy is
ignored. No start requests are queued. The first observation is read after Space;
both first plans must be ready before either first action is dispatched. A shared
lock serializes policy/RNG use; the model is not duplicated. This barrier is not a
hard real-time simultaneous-motion guarantee.

Each finished robot resets immediately. The next round again waits for all ready
and another Space. `r` / `t` repeat reset for READY robot0 / robot1, respectively.
The selected robot shows resetting, then returns to READY without adding an
episode or starting rollout; reset/start keys for busy robots are ignored.
`q`/Ctrl+C closes this eval's connections; errors do not silently
recreate robot environments. An RPC already executing on WS cannot be recalled.
The WS client validates camera views and task frequency/episode length/action
format before constructing the environment. Existing single-client eval retains
its client-local pause behavior.

`episodes.jsonl` is flushed after each completed episode and contains robot ID,
round, success, steps, human steps, per-episode intervention rate, `had_intervention` and `success_without_intervention`, plus observation/inference/action
RPC timings. `eval_config.json` records checkpoint/task/eyes/omitted cameras.
Each step's `timings[].observation_breakdown` additionally records local RPC,
request packing/send, response wait/unpack durations and response byte count.
Its `ws` member contains observation processing, termination (including terminal
video submission/backpressure), and response packing durations. `ws.environment`
splits observation construction into raw observation, video-frame preparation,
and image transformation; robot-state and combined camera reads are nested
within raw observation. Side/wrist `*_grab_ms` use existing SDK read timestamps
and exclude image retrieval/resize. They overlap because cameras read in parallel;
do not sum them or add nested fields to their parent durations.
`transport_and_queue_ms` is RPC time minus request packing, response unpacking,
WS processing and WS packing. It includes transport, scheduling, socket queues,
and the final WS serialized-buffer copy; it is not pure network latency. Packing
is measured once before appending the small timing entry to the MessagePack map.
All other durations use local monotonic clocks, without cross-host timestamp
subtraction. Timings are response metadata, never policy inputs. No flag is
required; older WS clients simply omit the WS breakdown. Restart both the WS
client and eval server to apply instrumentation to a new run.
Video-frame preparation (color conversion/concatenation) and MP4 encoding are
asynchronous on WS and drained when the environment closes. During rollout we
retain only selected camera images already copied out of SDK storage; no second
copy/concatenation is made for video in the control loop. At episode end the
worker prepares each frame in place in the detached buffer, then encodes it.
`video_frame_ms` therefore measures buffer bookkeeping for asynchronous eval;
`VIDEO_PREPARE_FINISHED` in the WS log records background preparation time.
The existing one-pending-episode bound remains: if the prior video is still
saving when the next episode ends, submission waits instead of growing memory.
Unfinished episodes are not reported as completed successes/failures.

The eval and online inference TUIs show each robot's live rollout Hz over up to
the latest ten completed-step intervals. This measures control-loop throughput
(including observation/RPC/replanning), not GPU inference calls per second.
It updates after two completed steps, decreases when a running step stalls,
and shows `—` during ready/reset/update states. Every new episode clears the
window, excluding manual waiting and reset time. No CLI option is required.

`tests/test_robot_eval.py` uses fake environments to verify gates, independent
reset, shared policy serialization, mirroring, termination and failure cleanup.
`tests/gpu/robot_eval.py` exercises the same coordinator with a real checkpoint
and recorded observations on an allocated GPU; it never connects to the WS.

Validation on 2026-09-29: five coordinator tests, six async-video tests, five
isolated mirror/eval tests, and fourteen RPC/reset-pause tests passed. On ILIAD
H200, the real wrist-off SFT policy and a newly saved online EXPO checkpoint each
completed one two-robot round against recorded/fake environments. This verifies
software coordination and model loading, not physical timing or task success.
