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

DATA_ARTIFACT_DIR="${DATA_ARTIFACT_DIR:-${ARTIFACT_DIR}/data_v1}"
python3 scripts/stage_data.py --src "${DATA_ARTIFACT_DIR}" --dst /mnt/data

if [[ -n "${SFT_CKPT_DIR:-}" ]]; then
  export MODEL_PATH="${SFT_CKPT_DIR}"
else
  python3 scripts/prefetch_hf_model.py --model Qwen/Qwen3-VL-30B-A3B-Instruct
  export MODEL_PATH=Qwen/Qwen3-VL-30B-A3B-Instruct
fi

export TRAIN_PARQUET=/mnt/data/rl_train.parquet
export VAL_PARQUET=/mnt/data/rl_test.parquet
export NNODES=1
export GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

CKPT_ROOT="${CHECKPOINT_DIR}"
mkdir -p "${CKPT_ROOT}"
GRPO_DONE_MARKER="${CKPT_ROOT}/.grpo_30b_${PIPELINE_PROFILE:-full}_done"

echo "[05a_rl_30b] Disk status before GRPO:"
df -h /mnt || true

if [[ ! -f "${GRPO_DONE_MARKER}" ]]; then
  bash configs/rl/verl_grpo_qwen3_vl_30b_a3b.sh
  touch "${GRPO_DONE_MARKER}"
  # Prune bulky FSDP optimizer shards from completed GRPO checkpoints so DAPO starts with >1.5TB free
  find "${CKPT_ROOT}/verl_qwen3_vl_30b_a3b_grpo_baseline" -type f -name "optim_*.pt" -delete 2>/dev/null || true
else
  echo "[05a_rl_30b] Skipping GRPO (found completion marker ${GRPO_DONE_MARKER}); resuming directly into DAPO."
fi

echo "[05a_rl_30b] Disk status before DAPO:"
df -h /mnt || true

bash configs/rl/verl_dapo_qwen3_vl_30b_a3b.sh

mkdir -p "${ARTIFACT_DIR}/rl_30b"
cat > "${ARTIFACT_DIR}/rl_30b/rl_30b_done.json" <<EOF
{"status": "ok", "profile": "${PIPELINE_PROFILE:-full}", "model": "${MODEL_PATH}"}
EOF
