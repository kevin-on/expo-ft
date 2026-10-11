#!/usr/bin/env bash
set -euo pipefail

source client/.venv/bin/activate

ROBOT_ID=${ROBOT_ID:-0}
# Optional: ROBOT_ID=0 bash scripts/pick/collect_data.sh --keep-vertical
# Bounds are always provided by the robot JSON; touching a boundary ends the episode.
# MP4 defaults to 320x180; HDF5 retains task.image_size.
# During collection: D discards the current rollout and resets (no Enter).
case "$ROBOT_ID" in
    0|1) ;;
    *) echo "ROBOT_ID must be 0 or 1" >&2; exit 2 ;;
esac
NUM_EPISODES=${NUM_EPISODES:-15}
SAVE_ROOT=${SAVE_ROOT:-data/pick_cube_balance/robot${ROBOT_ID}}
CUBE_ARGS=()
if [[ ${CUBE_CAPTURE:-0} == 1 ]]; then
    CUBE_SOCKET_DIR=${CUBE_SOCKET_DIR:-${TMPDIR:-/tmp}/expo-cube-collection-${UID}}
    CUBE_ARGS=(--cube_snapshot_socket "$CUBE_SOCKET_DIR/robot-${ROBOT_ID}.sock")
    echo 'Collection Cube web (run in another WS terminal; online/eval uses 8765):'
    printf 'client/.venv/bin/python -m client.cube_tracker.server --port %q --robots %q --socket-dir %q --save-root %q\n' \
        "${CUBE_PORT:-8766}" "$ROBOT_ID" "$CUBE_SOCKET_DIR" "$SAVE_ROOT/cube-records"
fi

exec python -m client.collect_data \
    --save_root "$SAVE_ROOT" \
    --num_episodes "$NUM_EPISODES" \
    --task_config configs/task/pick.py \
    --robot_config "configs/robots/robot-${ROBOT_ID}.json" \
    "${CUBE_ARGS[@]}" \
    "$@"
