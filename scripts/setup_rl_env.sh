#!/usr/bin/env bash
# RL stage setup: verl + Ray + vLLM (SGLang only when nvcc is available).

set -euo pipefail
export INSTALL_VLLM=1
bash scripts/setup_gpu_env.sh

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

pip_install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system --break-system-packages "$@" || uv pip install --system "$@"
  else
    python3 -m pip install --no-cache-dir --break-system-packages "$@" || python3 -m pip install --no-cache-dir "$@"
  fi
}

python3 -c "import ray, verl, transfer_queue, zmq, msgspec, einops, cachetools" 2>/dev/null || \
  pip_install "ray[default]" verl "TransferQueue>=0.1.12" "tensordict==0.10.0" pyzmq msgspec einops cachetools fastapi uvicorn nvtx mathruler
if command -v nvcc >/dev/null 2>&1 || [[ -x /usr/local/cuda/bin/nvcc ]]; then
  python3 -c "import sglang" 2>/dev/null || pip_install sglang || echo "[setup_rl_env] sglang unavailable; verl will auto-select vllm rollout."
else
  echo "[setup_rl_env] nvcc absent; skipping sglang so verl uses precompiled vllm + TRITON_ATTN rollout."
fi

python3 - <<'PYCHECK'
import importlib
def has(mod):
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False
print("[setup_rl_env] Stack check:", {
    "torch": has("torch"),
    "transformers": has("transformers"),
    "ray": has("ray"),
    "verl": has("verl"),
    "transfer_queue": has("transfer_queue"),
    "vllm": has("vllm"),
    "sglang": has("sglang"),
    "megatron.core": has("megatron.core"),
    "transformer_engine": has("transformer_engine"),
    "hf_transfer": has("hf_transfer"),
}, flush=True)
PYCHECK
