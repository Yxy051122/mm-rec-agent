#!/usr/bin/env bash
# 3-layer Bolt container setup: never install nvidia-driver or full cuda-X-Y.
# Redirects all large caches to /mnt scratch when writable (else /tmp) so overlayfs never fills up.

set -euo pipefail

CACHE_ROOT="/mnt"
if [[ ! -d "$CACHE_ROOT" ]] || [[ ! -w "$CACHE_ROOT" ]]; then
  CACHE_ROOT="${TMPDIR:-/tmp}/bolt-cache"
fi

export TMPDIR="${CACHE_ROOT}/tmp"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip-cache"
export UV_CACHE_DIR="${CACHE_ROOT}/uv-cache"
export HF_HOME="${CACHE_ROOT}/hf-cache"
export HUGGINGFACE_HUB_CACHE="${CACHE_ROOT}/hf-cache/hub"
export TORCH_HOME="${CACHE_ROOT}/torch-cache"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$HF_HOME" "$TORCH_HOME"

if [[ -n "${HF_ENDPOINT:-}" ]]; then
  echo "[setup_bolt] Using custom HF_ENDPOINT=${HF_ENDPOINT}"
fi

if command -v uv >/dev/null 2>&1; then
  uv pip install --system --break-system-packages -r requirements.txt || uv pip install --system -r requirements.txt
else
  python3 -m pip install --no-cache-dir --break-system-packages -r requirements.txt || python3 -m pip install --no-cache-dir -r requirements.txt
fi
