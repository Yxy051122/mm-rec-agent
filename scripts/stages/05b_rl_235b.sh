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

# Fall back to plain sockets when the NCCL network-plugin config file is absent
if [[ -z "${NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE:-}" ]]; then
  for cfg in /usr/local/gib/configs/guest_config_checker.json /var/lib/tcpxo/lib64/guest_config_checker.json /etc/nccl/guest_config_checker.json; do
    if [[ -f "${cfg}" ]]; then
      export NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE="${cfg}"
      break
    fi
  done
  if [[ -z "${NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE:-}" ]]; then
    export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-none}"
    export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
    export NCCL_SOCKET_NTHREADS="${NCCL_SOCKET_NTHREADS:-4}"
    export NCCL_NSOCKS_PERTHREAD="${NCCL_NSOCKS_PERTHREAD:-4}"
  fi
fi
if [[ -z "${NCCL_TUNER_CONFIG_PATH:-}" ]]; then
  export NCCL_TUNER_PLUGIN="${NCCL_TUNER_PLUGIN:-none}"
  export NCCL_PROFILER_PLUGIN="${NCCL_PROFILER_PLUGIN:-none}"
  export NCCL_ENV_PLUGIN="${NCCL_ENV_PLUGIN:-none}"
fi

DATA_ARTIFACT_DIR="${DATA_ARTIFACT_DIR:-${ARTIFACT_DIR}/data_v1}"
python3 scripts/stage_data.py --src "${DATA_ARTIFACT_DIR}" --dst /mnt/data

export HF_HOME="${HF_HOME:-/mnt/hf-cache}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/mnt/hf-cache/hub}"
export RAY_AUTH_MODE=disabled

BASE_MODEL="${MODEL_PATH:-Qwen/Qwen3-VL-235B-A22B-Instruct}"
LOCAL_MODEL_DIR="$(python3 scripts/prefetch_hf_model.py --model "${BASE_MODEL}" | tail -n 1)"
export MODEL_PATH="${LOCAL_MODEL_DIR}"
echo "[05b_rl_235b] Using node-local prefetched model: ${MODEL_PATH}"

export TRAIN_PARQUET=/mnt/data/rl_train.parquet
export VAL_PARQUET=/mnt/data/rl_test.parquet

bash scripts/launch_verl_multinode.sh configs/rl/verl_dapo_qwen3_vl_235b_a22b.sh

ARTIFACT_ROOT="${ARTIFACT_DIR}"
IS_RANK0="$([[ "${NODE_RANK:-0}" == "0" ]] && echo 1 || echo 0)"
if [[ "${IS_RANK0}" == "1" ]]; then
  mkdir -p "${ARTIFACT_ROOT}/rl_235b"
  cat > "${ARTIFACT_ROOT}/rl_235b/rl_235b_done.json" <<EOF
{"status": "ok", "profile": "${PIPELINE_PROFILE:-full}", "model": "${BASE_MODEL}", "local_model_dir": "${MODEL_PATH}"}
EOF
fi
