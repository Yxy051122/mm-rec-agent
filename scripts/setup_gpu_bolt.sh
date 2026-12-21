#!/usr/bin/env bash
# GPU stage setup: installs base requirements + ensures torch/transformers/accelerate/vllm exist.
# Never installs nvidia-driver-* or full cuda-X-Y (host driver is injected by Bolt).

set -euo pipefail
bash scripts/setup_bolt.sh

export TMPDIR=/mnt/tmp
export PIP_CACHE_DIR=/mnt/pip-cache
export UV_CACHE_DIR=/mnt/uv-cache
export HF_HOME=/mnt/hf-cache
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$HF_HOME"

INSTALLER="pip install --no-cache-dir"
if command -v uv >/dev/null 2>&1; then
  INSTALLER="uv pip install --system"
fi

python3 -c "import torch" 2>/dev/null || ${INSTALLER} torch torchvision
python3 -c "import transformers, accelerate, safetensors" 2>/dev/null || ${INSTALLER} "transformers>=4.51.0" accelerate safetensors qwen-vl-utils
python3 -c "import vllm" 2>/dev/null || ${INSTALLER} "vllm>=0.8.5" || echo "[warn] vllm install skipped; transformers fallback available"
