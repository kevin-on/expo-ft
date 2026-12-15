#!/usr/bin/env bash
# One terminal per robot so that manual verdicts reach only the selected client.
set -euo pipefail
cd "$(dirname "$0")/../.."
selection=${1:-both}
: "${EXPO_EVAL_HOST:?Set the GPU host or tunnel endpoint}"
base=${EXPO_EVAL_BASE_PORT:-8102}
python=${EXPO_CLIENT_PYTHON:-client/.venv/bin/python}
cmd=("$python" -m client.run_client --host "$EXPO_EVAL_HOST" --config-task-path configs/task/pick.py)
case "$selection" in
    0|1)
        exec "${cmd[@]}" --port "$((base+selection))" --robot-config "configs/robots/robot-$selection.json"
        ;;
    both)
        # Run each client with its own controlling tty, even inside an existing tmux.
        if [[ -n ${TMUX:-} ]]; then
            start=(new-window -n "eval-$base")
        else
            start=(new-session -s "eval-$base")
        fi
        tmux "${start[@]}" -c "$PWD" "${cmd[@]}" --port "$base" --robot-config configs/robots/robot-0.json \
            \; split-window -h -c "$PWD" "${cmd[@]}" --port "$((base+1))" --robot-config configs/robots/robot-1.json
        ;;
    *) echo "Usage: $0 [0|1|both]" >&2; exit 2 ;;
esac
