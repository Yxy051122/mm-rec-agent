#!/usr/bin/env bash
set -euo pipefail

mkdir -p /mnt/data /mnt/sft
python3 -c "import apple_bolt as bolt; bolt.copy_artifacts('${DATA_TASK_ID}', src='data_v1', dst='/mnt/data')"

if [[ -n "${SFT_TASK_ID:-}" ]]; then
  python3 -c "import apple_bolt as bolt; bolt.copy_artifacts('${SFT_TASK_ID}', src='sft_30b/sft_ckpt', dst='/mnt/sft/ckpt')"
  export MODEL_PATH=/mnt/sft/ckpt
else
  export MODEL_PATH=Qwen/Qwen3-VL-30B-A3B-Instruct
fi

export TRAIN_PARQUET=/mnt/data/rl_train.parquet
export VAL_PARQUET=/mnt/data/rl_test.parquet
export NNODES=1
export GPUS_PER_NODE=8

bash configs/rl/verl_grpo_qwen3_vl_30b_a3b.sh
bash configs/rl/verl_dapo_qwen3_vl_30b_a3b.sh
