#!/usr/bin/env bash
set -euo pipefail

mkdir -p /mnt/data
python3 -c "import apple_bolt as bolt; bolt.copy_artifacts('${DATA_TASK_ID}', src='data_v1', dst='/mnt/data')"

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-235B-A22B-Instruct}"
export TRAIN_PARQUET=/mnt/data/rl_train.parquet
export VAL_PARQUET=/mnt/data/rl_test.parquet

bash scripts/launch_verl_on_batch.sh configs/rl/verl_dapo_qwen3_vl_235b_a22b.sh
