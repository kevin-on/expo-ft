#!/usr/bin/env bash
set -euo pipefail

source client/.venv/bin/activate

: "${SERVER_HOST:?Set SERVER_HOST to the learner or evaluation host}"
ROBOT_ID=${ROBOT_ID:-0}
case "$ROBOT_ID" in
    0|1) ;;
    *) echo "ROBOT_ID must be 0 or 1" >&2; exit 2 ;;
esac

exec python -m client.run_client \
    --host "$SERVER_HOST" --port "$((8103 + ROBOT_ID))" \
    --config-task-path configs/task/dynamic_pick.py \
    --robot-config "configs/robots/robot-$ROBOT_ID.json"
