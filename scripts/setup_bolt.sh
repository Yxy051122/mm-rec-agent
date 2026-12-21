#!/usr/bin/env bash
# Base Bolt container setup: redirects all caches to /mnt NVMe scratch, enables hf_transfer,
# and installs lightweight requirements quickly (fast-path skip if prebuilt image already has them).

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
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$HF_HOME" "$TORCH_HOME"

if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "[setup_bolt] HF_TOKEN detected (authenticated HuggingFace downloads enabled)."
else
  echo "[setup_bolt] WARNING: HF_TOKEN not set; large HuggingFace downloads may be rate-limited."
fi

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

# Optional datacenter wheelhouse pull (avoids external PyPI hits across Spot preemptions)
if [[ -n "${ENV_WHEELHOUSE_TASK_ID:-}" ]] && [[ ! -f "${CACHE_ROOT}/wheelhouse/.ready" ]]; then
  mkdir -p "${CACHE_ROOT}/wheelhouse"
  python3 -c "import apple_bolt as bolt; bolt.copy_artifacts('${ENV_WHEELHOUSE_TASK_ID}', dest='${CACHE_ROOT}/wheelhouse', src='wheelhouse')" || true
  touch "${CACHE_ROOT}/wheelhouse/.ready"
fi

python3 -c "import datasets, pyarrow, pandas, PIL, yaml, aiohttp, tqdm, hf_transfer" 2>/dev/null || {
  pip_install -r requirements.txt hf_transfer huggingface_hub
}
