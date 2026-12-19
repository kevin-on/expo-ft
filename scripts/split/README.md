# Split launchers

All setup and execution instructions now live in the
[experiment operations guide](../../docs/operations.md): shared environments,
SSH relay, SFT, one/two-node Online FT, eval, robot clients, Cube recording,
checkpoint requests, resume and stopping.

Start there for a new experiment. These scripts are implementation entry points:

- `run_role.sh`: fresh learner/inference launch, including two-node GH200 learning.
- `workstation.sh`: initial link preparation and authentication-agent forward.
- `run_relay.sh`: the shared SSH relay.
- `common.sh`: profile loading.

A new run does not require a new relay. In particular, `workstation.sh prepare`
does not automatically attach its generated state path to another running relay;
follow the shared-state binding instructions in the operations guide.

Protocol and persistence details: [split training](../../docs/split_training.md).
Distributed implementation and historical evidence:
[two-node learner](../../docs/multinode_learner.md).

## Dashboard launch

Create a private run profile by copying deltaai_iliad.env. Set the five live
allocation variables at the top before its checks. Fill in DELTA_NODE_IP,
DELTA_LOGIN_IP, DELTA_LOGIN_NODE, WS_SSH_CONFIG, WS_SSH_KEY, KNOWN_HOSTS_ROOT,
WANDB_GROUP and WANDB_KEY_FILE in the private copy. Set ROBOT_DEMOS to the
ordered array of converted R0 and mirrored R1 HDF5 directories on DeltaAI.
Keep credentials out of the profile. Set WANDB_MODE=disabled for a smoke run.

Stage runtime.sif, source/ (including the multi-robot OpenPI checkout),
model-cache/big_vision, base/params and the same compact trainable_weights.bin
on each allocation under its STAGE. Use ARM on GH200 and x86 on ILIAD. Set
DELTA_SHARED_SOURCE to the checkout visible on the relay login host.
Override staged paths after the defaults if they are on shared storage.
For a new relay use prepare, agent and run_relay.sh as in the operations guide.
A Mac with both SSH aliases can run prepare and agent. Set the workstation
SSH paths in the copy used for the dashboard tunnel.

Inside the allocated batch scripts use the same RUN and private profile:

```bash
# DeltaAI
bash scripts/split/run_role.sh --compute learner "$RUN" "$PROFILE"
# ILIAD, one L40S or H200
bash scripts/split/run_role.sh --compute inference "$RUN" "$PROFILE"
# Workstation, keep the forward running
bash scripts/split/workstation.sh dashboard "$RUN" "$PROFILE"
```

The forward exposes online.sock under WS_DASHBOARD_DIR and maps loopback
CLIENT_PORT and CLIENT_PORT+1 to the inference node. Give the dashboard
`--sockets "$WS_DASHBOARD_DIR"` and each WS client its matching
`--dashboard-socket "$WS_DASHBOARD_DIR/robot$i.sock"`. Use 127.0.0.1
and CLIENT_PORT+i for RPC. Use a new RUN and socket directory per session.
Terminal-only profiles can omit EXPO_DASHBOARD_DIR and set ROLLOUT_DASHBOARD=true.
