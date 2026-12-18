#!/usr/bin/env bash
# Usage: train.sh PROFILE RUN DEMO_R0 [DEMO_R1]
# PROFILE additionally sets EXPO_SFT_CHECKPOINT (staged trainable weights),
# EXPO_SFT_RUN_ID, EXPO_SFT_CHECKPOINT_PATH (archive-relative), EXPO_DATASET_ID.
# DEMO paths are absolute host directories, in robot order, with R1 already mirrored.
# Archive labels default to mixed40 and robot{0,1}_20. Override EXPO_DEMO_SUBSET,
# EXPO_R0_SUBSET and EXPO_R1_SUBSET in PROFILE for other demo selections.
# Defaults reproduce the 2026-12-16 colocated experiment: four GPUs, batch 64,
# UTD 20, three updates, ten warmup episodes/robot, 10 Hz from task config.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh" "${1:?Usage: train.sh PROFILE RUN DEMO_R0 [DEMO_R1]}"
run=${2:?Specify a new run name}
shift 2
case $# in 1|2) ;; *) echo 'Supply R0 demos and optionally R1 demos' >&2; exit 2;; esac
: "${EXPO_SFT_CHECKPOINT:?}" "${EXPO_SFT_RUN_ID:?}" "${EXPO_SFT_CHECKPOINT_PATH:?}" "${EXPO_DATASET_ID:?}"
export APPTAINERENV_CUDA_VISIBLE_DEVICES=${EXPO_GPU_IDS:-0,1,2,3}
IFS=, read -r -a gpu_ids <<< "$APPTAINERENV_CUDA_VISIBLE_DEVICES"
export APPTAINERENV_EXPO_LOCAL_DEVICE_COUNT=${#gpu_ids[@]}
out=$EXPO_ARCHIVE/online/$run
mkdir -p "$EXPO_ARCHIVE/online"
mkdir "$out"
mkdir -p "$out"/{config/robots,wandb,cube-records}
cp "$launcher_dir"/{common,train}.sh "$out/config/"
cp "$profile" "$out/config/profile.env"
num_robot=$#
demo_args=()
robot=0
for demo in "$@"; do
    demo=$(realpath "$demo")
    bind+=",$demo:$demo:ro"
    demo_args+=("--robot_dataset_path=$demo")
    cp "$EXPO_ROBOT_CONFIG_DIR/robot-$robot.json" "$out/config/robots/"
    robot=$((robot+1))
done
id=$(openssl rand -hex 4)
export APPTAINERENV_WANDB_MODE=${EXPO_WANDB_MODE:-online} APPTAINERENV_WANDB_RUN_ID=$id
export APPTAINERENV_WANDB_RUN_GROUP=$EXPO_DATASET_ID APPTAINERENV_WANDB_DIR=$EXPO_CLIENT_VIDEO_DIR/$run/wandb
if [[ -f "$HOME/.netrc" ]]; then bind+=",$HOME/.netrc:/home/kon/.netrc:ro"; fi
project=${EXPO_PROJECT_NAME:-mtexpo}
export APPTAINERENV_WANDB_ENTITY=${EXPO_WANDB_ENTITY:-kevinon-stanford-university}
python3 - "$out" "$run" "$EXPO_SFT_RUN_ID" "$EXPO_SFT_CHECKPOINT_PATH" "$EXPO_DATASET_ID" "$num_robot" \
    "https://wandb.ai/$APPTAINERENV_WANDB_ENTITY/$project/runs/$id" \
    "${EXPO_DEMO_SUBSET:-mixed40}" "${EXPO_R0_SUBSET:-robot0_20}" "${EXPO_R1_SUBSET:-robot1_20}" <<'PY'
import json, pathlib, sys
out, run, sft, checkpoint, dataset, count, url, subset, r0, r1 = sys.argv[1:]
base = f'datasets/{dataset}/subsets'
robot_demos = [dict(robot_id=i, dataset_id=dataset, subset_id=name, dataset_path=f'{base}/{name}')
               for i, name in enumerate((r0, r1)[:int(count)])]
record = dict(run_id=run, initial_sft_run_id=sft, initial_checkpoint_path=checkpoint,
              demo_dataset_id=dataset, demo_subset_id=subset, demo_dataset_path=f'{base}/{subset}',
              robot_demos=robot_demos, config_path=f'online/{run}/config/train.sh',
              wandb_url=url)
(pathlib.Path(out)/'record.json').write_text(json.dumps(record, indent=2)+'\n')
PY
command=("${container[@]}" --bind "$bind,$EXPO_SFT_CHECKPOINT:/checkpoint:ro,$out:$EXPO_CLIENT_VIDEO_DIR/$run" "$EXPO_RUNTIME" python -u train_pi_robo.py
 --config=configs/model/expo_ft_pi_config.py --config_task=configs/task/pick.py --initial_sft_checkpoint=/checkpoint --initial_sft_base=/initial-sft-base
 --run_name="$run" --output_dir="$EXPO_CLIENT_VIDEO_DIR" --split_timeout=86400 --split_role=colocated --split_session="$run"
 --num_robot="$num_robot" "${demo_args[@]}"
 --replan_steps=8 --delay=0 --update_type=episode --seed=42 --batch_size=64 --utd_ratio=20 --num_updates=3 --fsdp_devices=1 --offline_ratio=0
 --split_warmup_episodes="${EXPO_WARMUP_EPISODES:-10}" --max_steps="${EXPO_MAX_STEPS:-20000}" --overwrite --checkpoint_model --checkpoint_buffer --checkpoint_interval=1000
 --project_name="$project" --client_host="${EXPO_CLIENT_HOST:-127.0.0.1}" --client_port="${EXPO_CLIENT_PORT:-8102}"
 --rollout_dashboard --rollout_mode="${EXPO_ROLLOUT_MODE:-manual}" --rollout_log="$EXPO_CLIENT_VIDEO_DIR/$run/colocated.log")
if [[ -n ${EXPO_DASHBOARD_DIR:-} ]]; then command+=(--dashboard_socket=/dashboard/online.sock); fi
printf '%q ' "${command[@]}" > "$out/config/command.sh"
printf '\n' >> "$out/config/command.sh"
exec "${command[@]}" 2>>"$out/colocated.log"
