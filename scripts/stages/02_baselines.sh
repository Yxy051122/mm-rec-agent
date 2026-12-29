#!/usr/bin/env bash
set -euo pipefail

export ARTIFACT_DIR="${ARTIFACT_DIR:-${PWD}/artifacts}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${PWD}/checkpoints}"

# When the runtime image has no nvcc, disable FlashInfer JIT paths (incl. trtllm_mnnvl_allreduce)
if ! command -v nvcc >/dev/null 2>&1 && [[ ! -x /usr/local/cuda/bin/nvcc ]]; then
  export MM_DISABLE_FLASHINFER_JIT=1
  export PYTHONPATH="${PWD}/scripts/vllm_site:${PYTHONPATH:-}"
  export VLLM_ALLREDUCE_USE_SYMM_MEM="${VLLM_ALLREDUCE_USE_SYMM_MEM:-0}"
  export VLLM_USE_FLASHINFER_ALLREDUCE="${VLLM_USE_FLASHINFER_ALLREDUCE:-0}"
  export VLLM_FLASHINFER_ALLREDUCE_FUSION="${VLLM_FLASHINFER_ALLREDUCE_FUSION:-0}"
  export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
  export VLLM_USE_FLASHINFER_MOE_FP16="${VLLM_USE_FLASHINFER_MOE_FP16:-0}"
  export VLLM_USE_FLASHINFER_MOE_BF16="${VLLM_USE_FLASHINFER_MOE_BF16:-0}"
  export VLLM_USE_FLASHINFER_MOE_FP8="${VLLM_USE_FLASHINFER_MOE_FP8:-0}"
  export VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8="${VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8:-0}"
  export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-TRITON_ATTN}"
fi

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

mkdir -p "${ARTIFACT_DIR}/baselines"
python3 scripts/stage_data.py --src "${DATA_ARTIFACT_DIR}" --dst /mnt/data

python3 scripts/prefetch_hf_model.py --model Qwen/Qwen3-VL-30B-A3B-Instruct
python3 scripts/prefetch_hf_model.py --model Qwen/Qwen3-VL-235B-A22B-Instruct

python3 eval/run_retrieval_baselines.py \
  --test_file /mnt/data/rl_test.jsonl \
  --output_dir "${ARTIFACT_DIR}/baselines"

python3 eval/run_vlm_baseline.py \
  --model Qwen/Qwen3-VL-30B-A3B-Instruct \
  --test_file /mnt/data/rl_test.jsonl \
  --tp 4 \
  --output_dir "${ARTIFACT_DIR}/baselines"

python3 eval/run_vlm_baseline.py \
  --model Qwen/Qwen3-VL-235B-A22B-Instruct \
  --test_file /mnt/data/rl_test.jsonl \
  --tp 8 \
  --output_dir "${ARTIFACT_DIR}/baselines"

GEN_LIMIT=500
if [[ "${PROFILE}" == "smoke" ]]; then
  GEN_LIMIT=50
fi

python3 eval/eval_general.py \
  --model Qwen/Qwen3-VL-30B-A3B-Instruct \
  --stage zero_shot \
  --output_dir "${ARTIFACT_DIR}/baselines" \
  --limit "${GEN_LIMIT}" || true
