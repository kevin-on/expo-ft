# Two-node split learner

This opt-in path runs one JAX learner process per GPU node. ILIAD still runs
one inference process, and the robot/client protocol is unchanged. The tested
target is two DeltaAI nodes with four GH200s each, global batch 64, UTD 20,
FSDP 1, two robots, and `offline_ratio=0` (demonstrations seed replay).

The 2026-09-28 validation used
`/scr/kevinon/workspace/expo-ft-multinode`, branch `multi-node-learner`.
The main `expo-ft-fork` checkout was not the source of this test.
That validation used companion OpenPI at `19c1b33951bff0a80782a4d21cb552d641555d3f`.
Use the source manifests in the historical evidence directory below to reproduce
that test. Its bundle
captured working-tree changes on top of its recorded base commit; archiving
only that base commit does not reproduce the tested two-node implementation.

| Mode | Learner processes | Sampling / batch layout | Launcher status |
| --- | --- | --- | --- |
| One-node learner | One process using that node's GPUs | Existing replacement sampling / flat UTD batch | Existing `scripts/split/run_role.sh` |
| Two-node learner | One process per node, four GPUs each | Global index plan / `(UTD, batch, ...)` | `scripts/split/run_role.sh` with `DELTA_NODE_COUNT=2` |

For one-node execution, leave `EXPO_PROCESS_COUNT` unset or set it to `1`.
Do not inherit `EXPO_PROCESS_COUNT=2` from a distributed learner shell when
starting ILIAD inference or a one-node learner.

## Ownership and batch semantics

- Learner rank 0 owns the ILIAD channel, replay files, round ledger, W&B, and
  snapshot export. The WAN relay targets this node only.
- Rank 0 validates a complete paired round, then broadcasts its records over
  the JAX collective connection. Both nodes insert the same records in the same
  replay order. Only rank 0 writes the batch-PKL files. This does not add
  per-transition assembly workers or another disk archive.
- On resume, rank 0 checks the global replay filename sequence, then reads and
  validates each required episode PKL once and broadcasts it over the same
  collective connection. Every host inserts the records into its demo-seeded
  robot buffers in order. Both batch and legacy single-transition PKLs work;
  dummy filtering and success marks are preserved. Files beyond the checkpoint
  are quarantined only after all hosts restore successfully. Single-node
  split/colocated uses the same path without network transfer.
- `DistributedReplaySampler` uses a common seed and the checkpointed actor
  update counter to generate all 20 global minibatches' indices before gathering
  data. Each node takes 32 of each 64-row minibatch. Selection is uniform over
  eligible `(robot, replay-row)` pairs with replacement for every pool size,
  matching single-host split/colocated sampling. Different UTD minibatches may reuse rows.
  The success-only actor pool uses a separate RNG stream. Both nodes have the
  same ordered candidate pools; the sampler needs no RPC or mutable RNG state
  to resume. Existing single-host sampling remains with replacement.
- Critic inputs retain `(UTD, local_batch, ...)` on the host and use
  `PartitionSpec(None, "batch")`. Each GPU owns its slice of every minibatch;
  reshaping a globally sharded flat batch would otherwise redistribute images
  between nodes before the gradient updates. Augmentation keeps the original
  per-image RNG order.
- Both nodes finish replay insertion before reset permission. All nodes run
  the same updates and participate in Orbax save/restore. Rank 0 exports its
  local replicated policy parameters; there is no full-policy all-gather.

The original one-process behavior remains the default. Multi-host FSDP and
separate offline-ratio sampling are intentionally rejected until validated.
Given the same seed, restored update counter and ordered replay candidates,
the distributed sampler reproduces the next indices after resume. This does
not promise bitwise-equivalent floating-point updates across different GPU
counts or reproduction of an entire uninterrupted training trajectory.

## Execution

Use [Experiment operations](operations.md), especially the shared runtime/relay
sections and Online FT configuration. Current `multi-robot` includes the two-node
launcher; one invocation starts both learner ranks. This document describes the
distributed implementation and verification, not a second deployment recipe.

Historical mock drivers are in `tests/gpu/multinode_validation/`. Their dated
allocation IDs, stage paths and source bundles require explicit adaptation before
use. Never use the old allocation watcher as a workload launcher. Historical
reports below establish the scope of those tests, not current GPU availability.

## Verification scope

The validation launcher's `compute.py --phase cpu` runs the distributed/replay
checks with JAX on CPU. If the training image lacks pytest, this phase installs
`pytest==8.3.5` into the allocation's node-local `test-deps/` directory and reuses
it on later checks. Only CPU tests bind that directory and add it to PYTHONPATH;
the shared SIF and GPU training environment stay unchanged. No separate manual
installation or approval is needed for these routine test dependencies.

`tests/gpu/multinode_update.py` provides collective/control correctness and
fixed-global-batch 4/8-GPU update benchmarks. Control tests verify exact small
and multi-chunk array messages and propagation of leader exceptions.

`tests/gpu/split_wan_smoke.py --performance --playback-hz=10` runs recorded
mock clients on ILIAD and the real replay/update/snapshot pipeline. Use the operating guide’s distributed environment for both Delta ranks. `--warmup-episodes=1 --rounds=3`
is a short integration check. Warmup includes the just-completed round; the
first update can follow round 1 if its retained transition count meets batch size.
Exclude the first compiled update and final drain/checkpoint when timing cycles.
Initial and first updated GPU policy parameters get exact transfer checks;
the measured cycles retain normal transport and schema checks.

Use rollout start-to-next-start timestamps on ILIAD for the full iteration;
fixed-batch update timings alone omit replay preparation, persistence and WAN.
Final validation also reloads the Orbax checkpoint and checks every saved
batch-PKL against the original recorded transition hash and success marks.
These checks do not establish physical reset duration or real policy success.

Historical evidence from the 2026-09-28 allocation is kept under
`/scr/kevinon/workspace/expo-ft-validation/20260928-gh200x8/` with source hashes,
remote paths, status and the final report. Consult its status before assuming
that a launched test has passed.

The subsequent distributed-sampler validation (CPU checks, five measured 10Hz
cycles, and checkpoint-counter/next-batch reproduction on both learner hosts)
is recorded in
`/scr/kevinon/workspace/expo-ft-validation/20260928-distributed-sampler/REPORT.md`.
