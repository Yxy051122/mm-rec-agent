#!/usr/bin/env bash
# 3-layer Bolt container setup: never install nvidia-driver or full cuda-X-Y.
# Redirects all large caches to /mnt scratch so overlayfs never fills up.

set -euo pipefail

export TMPDIR=/mnt/tmp
export PIP_CACHE_DIR=/mnt/pip-cache
export UV_CACHE_DIR=/mnt/uv-cache
export HF_HOME=/mnt/hf-cache
export HUGGINGFACE_HUB_CACHE=/mnt/hf-cache/hub
export TORCH_HOME=/mnt/torch-cache
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$HF_HOME" "$TORCH_HOME"

# Optional HuggingFace mirror override if cluster requires internal proxy/endpoint
if [[ -n "${HF_ENDPOINT:-}" ]]; then
  echo "[setup_bolt] Using custom HF_ENDPOINT=${HF_ENDPOINT}"
fi

if command -v uv >/dev/null 2>&1; then
  uv pip install --system -r requirements.txt
else
  pip install --no-cache-dir -r requirements.txt
fi
