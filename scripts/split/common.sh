#!/usr/bin/env bash
# Sourced only. The profile contains paths/settings, never credentials.
load_profile() {
    RUN=${1:?Usage: SCRIPT RUN [PROFILE]}
    [[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$ ]] || {
        echo 'RUN must be 1..48 letters, digits, underscores or hyphens' >&2; return 2;
    }
    LAUNCH_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    PROFILE=${2:-$LAUNCH_DIR/deltaai_iliad.env}
    PROFILE=$(realpath "$PROFILE")
    source "$PROFILE"
    DELTA_RUN=$DELTA_RUN_ROOT/$RUN
    ILIAD_RUN=$ILIAD_RUN_ROOT/$RUN
    WS_LINK=$WS_LINK_ROOT/$RUN
    AGENT_SOCKET=/tmp/expo-split-$RUN.sock
}
require_file() { [[ -f "$1" ]] || { echo "Missing file: $1" >&2; return 1; }; }

# Learner only: profile paths become read-only mounts and matching training flags.
configure_learner_demos() {
    DEMO_ARGS=()
    DEMO_BINDS=()
    DEMO_SOURCES=()
    local declaration robot path
    declaration=$(declare -p ROBOT_DEMOS 2>/dev/null) || {
        echo 'Set ROBOT_DEMOS to an array of demo paths in robot index order' >&2; return 2;
    }
    [[ "$declaration" == 'declare -a '* ]] || {
        echo 'ROBOT_DEMOS must be a Bash indexed array in robot index order' >&2; return 2;
    }
    [[ ${#ROBOT_DEMOS[@]} == "${NUM_ROBOTS:-2}" ]] || {
        echo 'ROBOT_DEMOS must contain exactly NUM_ROBOTS paths' >&2; return 2;
    }
    for ((robot=0; robot<${#ROBOT_DEMOS[@]}; robot++)); do
        path=${ROBOT_DEMOS[$robot]:-}
        [[ -n "$path" ]] || {
            echo "Missing ROBOT_DEMOS[$robot] path" >&2; return 2;
        }
        [[ "$path" == /* && "$path" != *:* && "$path" != *,* ]] || {
            echo "ROBOT_DEMOS[$robot] must be an absolute path without ':' or ','" >&2; return 2;
        }
        DEMO_SOURCES+=("$path")
        # Preserve paths inside the container so resume metadata can detect
        # a changed dataset/order instead of seeing fixed /demo/robot-N aliases.
        DEMO_BINDS+=("$path:$path:ro")
        DEMO_ARGS+=("--robot_dataset_path=$path")
    done
}
