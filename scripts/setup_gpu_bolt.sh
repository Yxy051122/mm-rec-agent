#!/usr/bin/env bash
# GPU stage setup: installs base requirements + ensures torch/transformers/accelerate/vllm exist.
# Never installs nvidia-driver-* or full cuda-X-Y (host driver is injected by Bolt).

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
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$HF_HOME"

pip_install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system --break-system-packages "$@" || uv pip install --system "$@"
  else
    python3 -m pip install --no-cache-dir --break-system-packages "$@" || python3 -m pip install --no-cache-dir "$@"
  fi
}

python3 -c "import torch" 2>/dev/null || pip_install torch torchvision
python3 -c "import transformers, accelerate, safetensors" 2>/dev/null || pip_install "transformers>=4.51.0" accelerate safetensors qwen-vl-utils
python3 -c "import vllm" 2>/dev/null || pip_install "vllm>=0.8.5" || echo "[warn] vllm install skipped; transformers fallback available"
