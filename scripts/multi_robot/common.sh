#!/usr/bin/env bash
# Sourced by train.sh / eval.sh. PROFILE is a Bash file containing paths/settings.
# Required absolute paths: EXPO_WORK_DIR, EXPO_RUNTIME, EXPO_ARCHIVE,
# EXPO_BASE_PARAMS, EXPO_MODEL_CACHE, EXPO_CLIENT_VIDEO_DIR.
# Optional: EXPO_SOURCE (this checkout), EXPO_CACHE_DIR, EXPO_ROBOT_CONFIG_DIR,
# EXPO_GPU_IDS, EXPO_CLIENT_HOST, EXPO_CLIENT_PORT, EXPO_TIMEZONE, EXPO_DASHBOARD_DIR.
set -euo pipefail
umask 077
launcher_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
profile=$(realpath "${1:?Pass a profile file}")
source "$profile"
: "${EXPO_WORK_DIR:?}" "${EXPO_RUNTIME:?}" "${EXPO_ARCHIVE:?}"
: "${EXPO_BASE_PARAMS:?}" "${EXPO_MODEL_CACHE:?}" "${EXPO_CLIENT_VIDEO_DIR:?}"
EXPO_SOURCE=${EXPO_SOURCE:-$(cd "$launcher_dir/../.." && pwd)}
EXPO_CACHE_DIR=${EXPO_CACHE_DIR:-$EXPO_WORK_DIR/cache}
EXPO_ROBOT_CONFIG_DIR=${EXPO_ROBOT_CONFIG_DIR:-$EXPO_SOURCE/configs/robots}
mkdir -p "$EXPO_WORK_DIR"/{home,runtime} "$EXPO_CACHE_DIR"
export APPTAINERENV_JAX_PLATFORMS=cuda APPTAINERENV_XLA_PYTHON_CLIENT_PREALLOCATE=false APPTAINERENV_XLA_PYTHON_CLIENT_MEM_FRACTION=.90
export APPTAINERENV_OPENPI_DATA_HOME=/model-cache APPTAINERENV_XDG_CACHE_HOME=/cache
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_HF_DATASETS_OFFLINE=1
export APPTAINERENV_OMP_NUM_THREADS=2 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_FASTVLA_GATHER_THREADS=12 APPTAINERENV_NUMPY_MADVISE_HUGEPAGE=0
export APPTAINERENV_EXPO_FSDP_DEVICES=1 APPTAINERENV_EXPO_PROCESS_COUNT=1 APPTAINERENV_EXPO_PROCESS_ID=0
export APPTAINERENV_TZ=${EXPO_TIMEZONE:-America/Los_Angeles} APPTAINERENV_WANDB_MODE=disabled
export APPTAINERENV_PYTHONPATH=/opt/expo-ft:/opt/expo-ft/expo_ft/agents/vla/openpi/src:/opt/expo-ft/expo_ft/agents/vla/openpi/packages/openpi-client/src
bind="$EXPO_SOURCE:/opt/expo-ft:ro,$EXPO_BASE_PARAMS:/initial-sft-base:ro,$EXPO_MODEL_CACHE:/model-cache,$EXPO_CACHE_DIR:/cache,$EXPO_ROBOT_CONFIG_DIR:/robot-configs:ro"
container=(apptainer exec --nv --cleanenv --containall --no-mount cwd --home "$EXPO_WORK_DIR/home:/home/kon" --workdir "$EXPO_WORK_DIR/runtime" --pwd /opt/expo-ft)

if [[ -n ${EXPO_DASHBOARD_DIR:-} ]]; then
    mkdir -p -m 700 "$EXPO_DASHBOARD_DIR"
    bind+=",$EXPO_DASHBOARD_DIR:/dashboard"
fi
