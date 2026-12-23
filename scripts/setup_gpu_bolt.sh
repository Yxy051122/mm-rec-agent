#!/usr/bin/env bash
# GPU stage setup:
#   - Fast-path if prebuilt image already has required packages.
#   - Pins PyTorch to CUDA 12.8 (cu128) so wheels run across ALL Apple Bolt clusters:
#       * Kube V2 (Driver 570 -> max CUDA 12.8, H200)
#       * AWS / GCP (Driver 580 -> max CUDA 13.0, H100/H200/B200/GB200)
#       * Blackwell B200/GB200 (min CUDA 12.6)
#   - Avoids double-downloading torch when vLLM is requested, and skips vLLM entirely
#     on pure-PyTorch CPT/SFT stages (`INSTALL_VLLM=0`).

set -euo pipefail
bash scripts/setup_bolt.sh

CACHE_ROOT="/mnt"
if [[ ! -d "$CACHE_ROOT" ]] || [[ ! -w "$CACHE_ROOT" ]]; then
  CACHE_ROOT="${TMPDIR:-/tmp}/bolt-cache"
fi
export TMPDIR="${CACHE_ROOT}/tmp"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip-cache"
export UV_CACHE_DIR="${CACHE_ROOT}/uv-cache"
export UV_LINK_MODE=copy
export HF_HOME="${CACHE_ROOT}/hf-cache"
export HUGGINGFACE_HUB_CACHE="${CACHE_ROOT}/hf-cache/hub"
export HF_XET_HIGH_PERFORMANCE=1

INSTALL_VLLM="${INSTALL_VLLM:-1}"
TORCH_CU128_INDEX="https://download.pytorch.org/whl/cu128"

pip_install() {
  local extra_args=()
  if [[ -d "${CACHE_ROOT}/wheelhouse" ]]; then
    extra_args+=(--find-links "${CACHE_ROOT}/wheelhouse")
  fi
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system --break-system-packages "${extra_args[@]}" "$@" || uv pip install --system "${extra_args[@]}" "$@"
  else
    python3 -m pip install --no-cache-dir --break-system-packages "${extra_args[@]}" "$@" || python3 -m pip install --no-cache-dir "${extra_args[@]}" "$@"
  fi
}

pip_install_cu128() {
  pip_install --index-url "${TORCH_CU128_INDEX}" --extra-index-url "https://pypi.org/simple" "$@"
}

if [[ "${INSTALL_VLLM}" == "1" ]]; then
  if ! python3 -c "import torch, torchvision, vllm" 2>/dev/null; then
    # Single-pass install so uv never downloads torch twice; prefer cu128 for Driver 570/580 safety.
    if ! pip_install_cu128 torch torchvision "vllm>=0.8.5"; then
      echo "[setup_gpu_bolt] cu128 combined vllm resolve failed; trying uv --torch-backend=cu128..."
      if command -v uv >/dev/null 2>&1 && uv pip install --system --break-system-packages --torch-backend=cu128 torch torchvision "vllm>=0.8.5"; then
        true
      else
        echo "[setup_gpu_bolt] Falling back to default PyPI vllm + torch install..."
        pip_install torch torchvision "vllm>=0.8.5" || pip_install_cu128 torch torchvision
      fi
    fi
  fi
else
  python3 -c "import torch, torchvision" 2>/dev/null || pip_install_cu128 torch torchvision
fi

python3 -c "import transformers, accelerate, safetensors, qwen_vl_utils, sentencepiece, google.protobuf" 2>/dev/null || pip_install "transformers>=4.51.0" accelerate safetensors qwen-vl-utils sentencepiece protobuf

python3 - <<'PYCHECK'
import torch
print(
    f"[setup_gpu_bolt] torch={torch.__version__} cuda={torch.version.cuda} "
    f"avail={torch.cuda.is_available()} ngpus={torch.cuda.device_count()} "
    f"nccl={torch.cuda.nccl.version() if torch.cuda.is_available() else 'n/a'}",
    flush=True,
)
PYCHECK
