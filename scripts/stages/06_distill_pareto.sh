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

PROFILE="${PIPELINE_PROFILE:-full}"
: "${DATA_TASK_ID:?DATA_TASK_ID is required}"

mkdir -p /mnt/teacher
python3 scripts/stage_bolt_data.py --task_id "${DATA_TASK_ID}" --src data_v1 --dst /mnt/data
python3 scripts/prefetch_hf_model.py --model "${TEACHER_MODEL:-Qwen/Qwen3-VL-235B-A22B-Instruct}"
python3 scripts/prefetch_hf_model.py --model Qwen/Qwen3-VL-30B-A3B-Instruct

TEACHER_INPUT=/mnt/data/rl_train.jsonl
DISTILL_MAX_STEPS=0
if [[ "${PROFILE}" == "smoke" ]]; then
  head -n 64 /mnt/data/rl_train.jsonl > /mnt/data/rl_train_smoke.jsonl
  TEACHER_INPUT=/mnt/data/rl_train_smoke.jsonl
  DISTILL_MAX_STEPS=15
fi

python3 eval/run_vlm_baseline.py   --model "${TEACHER_MODEL:-Qwen/Qwen3-VL-235B-A22B-Instruct}"   --test_file "${TEACHER_INPUT}"   --tp 8   --output_dir /mnt/teacher

TEACHER_PREDS=$(ls /mnt/teacher/*_preds.jsonl | head -n 1)

python3 training/distill/distill_teacher_to_student.py   --train_file "${TEACHER_INPUT}"   --teacher_preds_file "${TEACHER_PREDS}"   --student_model Qwen/Qwen3-VL-30B-A3B-Instruct   --output_dir "${BOLT_ARTIFACT_DIR}/distill_30b"   --max_steps "${DISTILL_MAX_STEPS}"

python3 eval/bench_latency.py   --model "${BOLT_ARTIFACT_DIR}/distill_30b/student_distilled_ckpt"   --test_file /mnt/data/rl_test.jsonl   --tp 2   --quantization fp8   --output_dir "${BOLT_ARTIFACT_DIR}/latency"
