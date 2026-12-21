#!/usr/bin/env bash
# GPU stage setup: fast-path if prebuilt image already has torch/transformers/vllm,
# else installs cleanly onto /mnt cache without ever touching host NVIDIA drivers.

set -euo pipefail
bash scripts/setup_bolt.sh

CACHE_ROOT="/mnt"
if [[ ! -d "$CACHE_ROOT" ]] || [[ ! -w "$CACHE_ROOT" ]]; then
  CACHE_ROOT="${TMPDIR:-/tmp}/bolt-cache"
fi
export TMPDIR="${CACHE_ROOT}/tmp"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip-cache"
export UV_CACHE_DIR="${CACHE_ROOT}/uv-cache"
export HF_HOME="${CACHE_ROOT}/hf-cache"
export HUGGINGFACE_HUB_CACHE="${CACHE_ROOT}/hf-cache/hub"
export HF_HUB_ENABLE_HF_TRANSFER=1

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

python3 -c "import torch" 2>/dev/null || pip_install torch torchvision
python3 -c "import transformers, accelerate, safetensors, qwen_vl_utils" 2>/dev/null || pip_install "transformers>=4.51.0" accelerate safetensors qwen-vl-utils
python3 -c "import vllm" 2>/dev/null || pip_install "vllm>=0.8.5" || echo "[warn] vllm install skipped; transformers fallback available"
