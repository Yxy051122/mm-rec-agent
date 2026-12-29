#!/usr/bin/env bash
# GPU stage setup: installs CUDA 12.8 PyTorch wheels, the data stack and (unless INSTALL_VLLM=0) vLLM.
# Packages that are already importable are skipped.

set -euo pipefail

CACHE_ROOT="${CACHE_ROOT:-/mnt}"
if [[ ! -d "$CACHE_ROOT" ]] || [[ ! -w "$CACHE_ROOT" ]]; then
  CACHE_ROOT="${TMPDIR:-/tmp}/mm-rec-cache"
fi
export TMPDIR="${CACHE_ROOT}/tmp"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip-cache"
export UV_CACHE_DIR="${CACHE_ROOT}/uv-cache"
export UV_LINK_MODE=copy
export HF_HOME="${CACHE_ROOT}/hf-cache"
export HUGGINGFACE_HUB_CACHE="${CACHE_ROOT}/hf-cache/hub"
export HF_XET_HIGH_PERFORMANCE=1
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$HF_HOME"

INSTALL_VLLM="${INSTALL_VLLM:-1}"
TORCH_CU128_INDEX="https://download.pytorch.org/whl/cu128"

pip_install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system --break-system-packages "$@" || uv pip install --system "$@"
  else
    python3 -m pip install --no-cache-dir --break-system-packages "$@" || python3 -m pip install --no-cache-dir "$@"
  fi
}

pip_install_cu128() {
  pip_install --index-url "${TORCH_CU128_INDEX}" --extra-index-url "https://pypi.org/simple" "$@"
}

python3 -c "import datasets, pyarrow, pandas, PIL, yaml, aiohttp, tqdm, hf_transfer" 2>/dev/null || \
  pip_install -r requirements.txt hf_transfer huggingface_hub

if [[ "${INSTALL_VLLM}" == "1" ]]; then
  if ! python3 -c "import torch, torchvision, vllm" 2>/dev/null; then
    # Single-pass install so uv never downloads torch twice; prefer cu128 for Driver 570/580 safety.
    if ! pip_install_cu128 torch torchvision "vllm>=0.8.5"; then
      echo "[setup_gpu_env] cu128 combined vllm resolve failed; trying uv --torch-backend=cu128..."
      if command -v uv >/dev/null 2>&1 && uv pip install --system --break-system-packages --torch-backend=cu128 torch torchvision "vllm>=0.8.5"; then
        true
      else
        echo "[setup_gpu_env] Falling back to default PyPI vllm + torch install..."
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
    f"[setup_gpu_env] torch={torch.__version__} cuda={torch.version.cuda} "
    f"avail={torch.cuda.is_available()} ngpus={torch.cuda.device_count()} "
    f"nccl={torch.cuda.nccl.version() if torch.cuda.is_available() else 'n/a'}",
    flush=True,
)
PYCHECK
