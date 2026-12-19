# Two-robot runs

Use EXPO-FT and OpenPI from `multi-robot`. Clone OpenPI under
`expo_ft/agents/vla/openpi` before staging EXPO on the compute node.
Use the architecture-specific images, frozen pi05 base and tokenizer in
[operations](../../docs/operations.md). The runtime PYTHONPATH must include
the EXPO checkout, OpenPI src and packages/openpi-client/src.

## Export a compact SFT

Run on an allocated CPU or GPU node inside the EXPO runtime with host RAM
for the complete Orbax checkpoint. Mount the original archive read-only.
Example with the ILIAD runtime, from the EXPO checkout:

```bash
source scripts/multi_robot/profiles/iliad.env
# SOURCE is the original archive, COMPACT a separate writable directory.
mkdir -p "$COMPACT"
APPTAINERENV_JAX_PLATFORMS=cpu \
APPTAINERENV_PYTHONPATH=/opt/expo-ft:/opt/expo-ft/expo_ft/agents/vla/openpi/src:/opt/expo-ft/expo_ft/agents/vla/openpi/packages/openpi-client/src \
apptainer exec --cleanenv --containall --no-mount cwd --pwd /opt/expo-ft \
  --bind "$PWD:/opt/expo-ft:ro,$SOURCE:/original:ro,$COMPACT:/compact" "$EXPO_RUNTIME" \
  python scripts/export_sft.py "/original/sft/$EXPO_SFT_RUN_ID/checkpoints/1999" /compact
```

On CPU-only nodes set EXPO_RUNTIME directly instead of sourcing the GPU profile.
Keep the logical path through `checkpoints` when it is a symlink. The exporter
checks the saved CLI against the resolved config using OpenPI, retains SFT
normalization and writes the compact assets and trainable_weights.bin at
`sft/RUN/checkpoints/STEP` under COMPACT. An unversioned recipe receives the
version field in the temporary copy only. A mismatched recipe fails.

## ILIAD evaluation and IRIS colocated training

Use the corresponding profile in a Slurm batch script. Set EXPO_GPU_IDS to
the allocated CUDA IDs if the runtime needs an override. EXPO_WORK_DIR defaults
to /tmp/expo-$SLURM_JOB_ID. Stage the x86 runtime as runtime.sif and the tokenizer
under model-cache/big_vision there on IRIS. Set EXPO_BASE_PARAMS, EXPO_RUNTIME
and EXPO_MODEL_CACHE to use existing staged copies. Set EXPO_ARCHIVE to the
writable archive holding the compact SFT for eval, or the training output archive
on IRIS. Keep the EXPO_SFT_RUN_ID identical to the source directory name.

```bash
# ILIAD, one GPU
bash scripts/multi_robot/eval.sh scripts/multi_robot/profiles/iliad.env \
  "sft/$EXPO_SFT_RUN_ID/checkpoints/1999" 0 1

# IRIS, four GPUs. DEMO_R0 and DEMO_R1 are the directories containing episode folders.
export EXPO_SFT_RUN_ID EXPO_DATASET_ID
bash scripts/multi_robot/train.sh scripts/multi_robot/profiles/iris.env \
  "$RUN" "$DEMO_R0" "$DEMO_R1"
```

Use robot0_20 and robot1_20 respectively under
`datasets/$EXPO_DATASET_ID/subsets/<subset>/hdf5/expo_ft/<id>`.
The converted R1 episodes are already mirrored. Supply EXPO_SFT_CHECKPOINT
when the exported file is staged separately. Set EXPO_SFT_STEP for other steps.
The dashboard sockets default to $EXPO_WORK_DIR/sockets/{eval,online}.sock.
Forward the selected socket and both RPC ports to the workstation before
starting the robot clients. See [split training](../split/README.md) for
the separate DeltaAI and ILIAD launchers.
