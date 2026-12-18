#!/usr/bin/env bash
# Usage: eval.sh PROFILE CHECKPOINT [ROBOT ...]
# CHECKPOINT is a trainable_weights.bin or checkpoint directory relative to
# EXPO_ARCHIVE, e.g. online/RUN/checkpoints/10072. Defaults: R0/R1, 30 episodes,
# one GPU. EXPO_EPISODES and EXPO_GPU_IDS override the latter settings.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh" "${1:?Usage: eval.sh PROFILE CHECKPOINT [ROBOT ...]}"
checkpoint=${2:?Specify an archive-relative checkpoint}
shift 2
if (( $# == 0 )); then set -- 0 1; fi
export APPTAINERENV_CUDA_VISIBLE_DEVICES=${EXPO_GPU_IDS:-0} APPTAINERENV_EXPO_LOCAL_DEVICE_COUNT=1
export APPTAINERENV_JAX_COMPILATION_CACHE_DIR=/cache/eval-n1
mail=$(mktemp -d "$EXPO_WORK_DIR/mail.XXXXXXXX")
openssl rand -hex 32 > "$mail/token"
printf '%s\n' '{"mailbox":"/mailbox","token_file":"/mailbox/token","listen":["127.0.0.1",0],"peers":[["127.0.0.1",0]],"parallel_connections":1,"record_connections":1,"allow_plain_loopback":true}' > "$mail/transport.json"
sidecar=(apptainer exec --cleanenv --containall --no-mount cwd --pwd /opt/expo-ft --bind "$EXPO_SOURCE:/opt/expo-ft:ro,$mail:/mailbox" "$EXPO_RUNTIME")
"${sidecar[@]}" python -u -m expo_ft.distributed.transport --config /mailbox/transport.json > "$mail/transport.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; rm "$mail/token"' EXIT
for ((i=0;i<300;i++)); do
    kill -0 "$pid" 2>/dev/null || { cat "$mail/transport.log"; exit 1; }
    [[ -f "$mail/transport-ready.json" ]] && break
    sleep .1
done
test -f "$mail/transport-ready.json"
mkdir -p "$EXPO_ARCHIVE/eval"
command=("${container[@]}" --bind "$bind,$mail:/mailbox,$EXPO_ARCHIVE:/experiments:ro,$EXPO_ARCHIVE/eval:/experiments/eval" "$EXPO_RUNTIME" python -u -m expo_ft.eval.server
 --mailbox /mailbox --base-params /initial-sft-base --experiments-root /experiments
 --weights "/experiments/$checkpoint" --client-video-dir "$EXPO_CLIENT_VIDEO_DIR"
 --task configs/task/pick.py --robot-config-dir /robot-configs --robots "$@"
 --episodes "${EXPO_EPISODES:-30}" --host "${EXPO_CLIENT_HOST:-127.0.0.1}" --base-port "${EXPO_CLIENT_PORT:-8202}")
if [[ -n ${EXPO_DASHBOARD_DIR:-} ]]; then command+=(--dashboard-socket /dashboard/eval.sock); fi
"${command[@]}"
