#!/usr/bin/env bash
set -euo pipefail

mkdir -p /mnt/data /mnt/sft
python3 -c "import apple_bolt as bolt; bolt.copy_artifacts('${DATA_TASK_ID}', src='data_v1', dst='/mnt/data')"

python3 training/retrieval/train_retrieval_alignment.py \
  --train_file /mnt/data/rl_train.jsonl \
  --output_dir "${BOLT_ARTIFACT_DIR}/retrieval" \
  --epochs 2

python3 training/sft/generate_coldstart_trajectories.py \
  --train_file /mnt/data/rl_train.jsonl \
  --output_file /mnt/sft/coldstart_trajectories.jsonl \
  --min_ndcg 0.85 \
  --max_samples 4000

python3 training/sft/train_coldstart_sft.py \
  --sft_file /mnt/sft/coldstart_trajectories.jsonl \
  --model Qwen/Qwen3-VL-30B-A3B-Instruct \
  --output_dir "${BOLT_ARTIFACT_DIR}/sft_30b" \
  --epochs 2
