#!/usr/bin/env bash
set -euo pipefail

# Keep multi-node RDMA/EFA net plugin active, but disable config-based NCCL tuner if no config path is provided
if [[ -z "${NCCL_TUNER_CONFIG_PATH:-}" ]]; then
  export NCCL_TUNER_PLUGIN="${NCCL_TUNER_PLUGIN:-none}"
fi

: "${DATA_TASK_ID:?DATA_TASK_ID is required}"
python3 scripts/stage_bolt_data.py --task_id "${DATA_TASK_ID}" --src data_v1 --dst /mnt/data

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-235B-A22B-Instruct}"
python3 scripts/prefetch_hf_model.py --model "${MODEL_PATH}"

export TRAIN_PARQUET=/mnt/data/rl_train.parquet
export VAL_PARQUET=/mnt/data/rl_test.parquet

bash scripts/launch_verl_on_batch.sh configs/rl/verl_dapo_qwen3_vl_235b_a22b.sh

ARTIFACT_ROOT="${IRISCTL_SHARED_ARTIFACT_DIR:-${BOLT_ARTIFACT_DIR:-/mnt/artifacts}}"
if [[ "${IRISCTL_ROLE_RANK:-0}" == "0" ]]; then
  mkdir -p "${ARTIFACT_ROOT}/rl_235b"
  cat > "${ARTIFACT_ROOT}/rl_235b/rl_235b_done.json" <<EOF
{"status": "ok", "profile": "${PIPELINE_PROFILE:-full}", "model": "${MODEL_PATH}"}
EOF
fi
