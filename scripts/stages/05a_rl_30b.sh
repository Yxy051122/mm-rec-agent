#!/usr/bin/env bash
set -euo pipefail

# Single-node intra-host NVLink/SHM: bypass external GCP config_checker_shim (which fails without multi-node config file)
if [[ -z "${NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE:-}" ]]; then
  export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-none}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
fi
if [[ -z "${NCCL_TUNER_CONFIG_PATH:-}" ]]; then
  export NCCL_TUNER_PLUGIN="${NCCL_TUNER_PLUGIN:-none}"
  export NCCL_PROFILER_PLUGIN="${NCCL_PROFILER_PLUGIN:-none}"
  export NCCL_ENV_PLUGIN="${NCCL_ENV_PLUGIN:-none}"
fi

: "${DATA_TASK_ID:?DATA_TASK_ID is required}"
python3 scripts/stage_bolt_data.py --task_id "${DATA_TASK_ID}" --src data_v1 --dst /mnt/data

if [[ -n "${SFT_TASK_ID:-}" ]]; then
  python3 scripts/stage_bolt_data.py --task_id "${SFT_TASK_ID}" --src sft_30b/sft_ckpt --dst /mnt/sft/ckpt
  export MODEL_PATH=/mnt/sft/ckpt
else
  python3 scripts/prefetch_hf_model.py --model Qwen/Qwen3-VL-30B-A3B-Instruct
  export MODEL_PATH=Qwen/Qwen3-VL-30B-A3B-Instruct
fi

export TRAIN_PARQUET=/mnt/data/rl_train.parquet
export VAL_PARQUET=/mnt/data/rl_test.parquet
export NNODES=1
export GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

bash configs/rl/verl_grpo_qwen3_vl_30b_a3b.sh
bash configs/rl/verl_dapo_qwen3_vl_30b_a3b.sh

mkdir -p "${BOLT_ARTIFACT_DIR}/rl_30b"
cat > "${BOLT_ARTIFACT_DIR}/rl_30b/rl_30b_done.json" <<EOF
{"status": "ok", "profile": "${PIPELINE_PROFILE:-full}", "model": "${MODEL_PATH}"}
EOF
