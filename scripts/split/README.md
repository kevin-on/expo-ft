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
