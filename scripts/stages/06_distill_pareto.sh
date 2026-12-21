#!/usr/bin/env bash
set -euo pipefail

mkdir -p /mnt/data /mnt/teacher
python3 -c "import apple_bolt as bolt; bolt.copy_artifacts('${DATA_TASK_ID}', src='data_v1', dst='/mnt/data')"

python3 eval/run_vlm_baseline.py \
  --model "${TEACHER_MODEL:-Qwen/Qwen3-VL-235B-A22B-Instruct}" \
  --test_file /mnt/data/rl_train.jsonl \
  --tp 8 \
  --output_dir /mnt/teacher

TEACHER_PREDS=$(ls /mnt/teacher/*_preds.jsonl | head -n 1)

python3 training/distill/distill_teacher_to_student.py \
  --train_file /mnt/data/rl_train.jsonl \
  --teacher_preds_file "${TEACHER_PREDS}" \
  --student_model Qwen/Qwen3-VL-30B-A3B-Instruct \
  --output_dir "${BOLT_ARTIFACT_DIR}/distill_30b"

python3 eval/bench_latency.py \
  --model "${BOLT_ARTIFACT_DIR}/distill_30b/student_distilled_ckpt" \
  --test_file /mnt/data/rl_test.jsonl \
  --tp 2 \
  --quantization fp8 \
  --output_dir "${BOLT_ARTIFACT_DIR}/latency"
