#!/usr/bin/env bash
set -euo pipefail

mkdir -p /mnt/data "${BOLT_ARTIFACT_DIR}/baselines"
if [[ -n "${DATA_TASK_ID:-}" ]]; then
  python3 -c "import apple_bolt as bolt; bolt.copy_artifacts('${DATA_TASK_ID}', src='data_v1', dst='/mnt/data')"
else
  python3 data_pipeline/fetch_and_pack_images.py --mode dry_run --output_dir /mnt/data
fi

python3 eval/run_retrieval_baselines.py \
  --test_file /mnt/data/rl_test.jsonl \
  --output_dir "${BOLT_ARTIFACT_DIR}/baselines"

python3 eval/run_vlm_baseline.py \
  --model Qwen/Qwen3-VL-30B-A3B-Instruct \
  --test_file /mnt/data/rl_test.jsonl \
  --tp 4 \
  --output_dir "${BOLT_ARTIFACT_DIR}/baselines"

python3 eval/run_vlm_baseline.py \
  --model Qwen/Qwen3-VL-235B-A22B-Instruct \
  --test_file /mnt/data/rl_test.jsonl \
  --tp 8 \
  --output_dir "${BOLT_ARTIFACT_DIR}/baselines"

python3 eval/eval_general.py \
  --model Qwen/Qwen3-VL-30B-A3B-Instruct \
  --stage zero_shot \
  --output_dir "${BOLT_ARTIFACT_DIR}/baselines" \
  --limit 500 || true
