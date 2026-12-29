#!/usr/bin/env bash
set -euo pipefail

export ARTIFACT_DIR="${ARTIFACT_DIR:-${PWD}/artifacts}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${PWD}/checkpoints}"

# Single-node intra-host NVLink/SHM: bypass external NCCL network plugins
if [[ -z "${NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE:-}" ]]; then
  export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-none}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
fi
if [[ -z "${NCCL_TUNER_CONFIG_PATH:-}" ]]; then
  export NCCL_TUNER_PLUGIN="${NCCL_TUNER_PLUGIN:-none}"
  export NCCL_PROFILER_PLUGIN="${NCCL_PROFILER_PLUGIN:-none}"
  export NCCL_ENV_PLUGIN="${NCCL_ENV_PLUGIN:-none}"
fi

PROFILE="${PIPELINE_PROFILE:-full}"
DATA_ARTIFACT_DIR="${DATA_ARTIFACT_DIR:-${ARTIFACT_DIR}/data_v1}"

mkdir -p /mnt/sft
python3 scripts/stage_data.py --src "${DATA_ARTIFACT_DIR}" --dst /mnt/data
python3 scripts/prefetch_hf_model.py --model Qwen/Qwen3-VL-30B-A3B-Instruct

if [[ "${PROFILE}" == "smoke" ]]; then
  RET_EPOCHS=1
  MAX_SFT_SAMPLES=120
  SFT_EPOCHS=1
  SFT_MAX_STEPS=15
else
  RET_EPOCHS=2
  MAX_SFT_SAMPLES=4000
  SFT_EPOCHS=2
  SFT_MAX_STEPS=0
fi

python3 training/retrieval/train_retrieval_alignment.py \
  --train_file /mnt/data/rl_train.jsonl \
  --output_dir "${ARTIFACT_DIR}/retrieval" \
  --epochs "${RET_EPOCHS}"

python3 training/sft/generate_coldstart_trajectories.py \
  --train_file /mnt/data/rl_train.jsonl \
  --output_file /mnt/sft/coldstart_trajectories.jsonl \
  --min_ndcg 0.85 \
  --max_samples "${MAX_SFT_SAMPLES}"

python3 training/sft/train_coldstart_sft.py \
  --sft_file /mnt/sft/coldstart_trajectories.jsonl \
  --data_root /mnt/data \
  --model Qwen/Qwen3-VL-30B-A3B-Instruct \
  --output_dir "${ARTIFACT_DIR}/sft_30b" \
  --epochs "${SFT_EPOCHS}" \
  --max_steps "${SFT_MAX_STEPS}"
