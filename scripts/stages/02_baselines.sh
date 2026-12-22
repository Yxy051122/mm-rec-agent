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
: "${DATA_TASK_ID:?DATA_TASK_ID is required — never run baselines without real Stage 1 data}"

mkdir -p "${BOLT_ARTIFACT_DIR}/baselines"
python3 scripts/stage_bolt_data.py --task_id "${DATA_TASK_ID}" --src data_v1 --dst /mnt/data

python3 scripts/prefetch_hf_model.py --model Qwen/Qwen3-VL-30B-A3B-Instruct
python3 scripts/prefetch_hf_model.py --model Qwen/Qwen3-VL-235B-A22B-Instruct

python3 eval/run_retrieval_baselines.py   --test_file /mnt/data/rl_test.jsonl   --output_dir "${BOLT_ARTIFACT_DIR}/baselines"

python3 eval/run_vlm_baseline.py   --model Qwen/Qwen3-VL-30B-A3B-Instruct   --test_file /mnt/data/rl_test.jsonl   --tp 4   --output_dir "${BOLT_ARTIFACT_DIR}/baselines"

python3 eval/run_vlm_baseline.py   --model Qwen/Qwen3-VL-235B-A22B-Instruct   --test_file /mnt/data/rl_test.jsonl   --tp 8   --output_dir "${BOLT_ARTIFACT_DIR}/baselines"

GEN_LIMIT=500
if [[ "${PROFILE}" == "smoke" ]]; then
  GEN_LIMIT=50
fi

python3 eval/eval_general.py   --model Qwen/Qwen3-VL-30B-A3B-Instruct   --stage zero_shot   --output_dir "${BOLT_ARTIFACT_DIR}/baselines"   --limit "${GEN_LIMIT}" || true
