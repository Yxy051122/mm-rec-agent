#!/usr/bin/env bash
# Discover official prebuilt Bolt Docker images (PyTorch/vLLM/verl/Megatron) or build/push custom image.
set -euo pipefail

BOLT_BIN="${BOLT_BIN:-/Users/xiaoyayi/dev/bolt-cli/venv-new/bin/bolt}"
if [[ ! -x "${BOLT_BIN}" ]]; then
  BOLT_BIN="$(command -v bolt)"
fi

bolt_safe() {
  env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
    NO_PROXY=".apple.com,apple.com" "${BOLT_BIN}" "$@"
}

if [[ "${1:-}" == "--build" ]]; then
  IMAGE_URI="${2:?Usage: bash scripts/probe_bolt_images.sh --build docker.apple.com/<org>/mm-rec-agent-qwen3vl:v1}"
  echo "[docker] Building & pushing linux/amd64 image ${IMAGE_URI} from docker/Dockerfile.mm_rec_agent..."
  docker buildx build --platform linux/amd64 -f docker/Dockerfile.mm_rec_agent -t "${IMAGE_URI}" --push .
  echo "[docker] Done! Run: export BOLT_GPU_IMAGE='${IMAGE_URI}'"
  exit 0
fi

echo "=== Searching official Bolt Docker images (cuda 12.6+ / pytorch / vllm / verl / megatron / ray) ==="
bolt_safe image ls --docker | grep -iE "cuda:12\.[6-9]|pytorch|vllm|sglang|verl|megatron|nemo|ray" | tail -n 50 || true
echo ""
echo "Tip: To use a discovered image across all GPU/RL stages without editing YAMLs:"
echo "  export BOLT_GPU_IMAGE='docker.apple.com/...'"
echo "Or build & push the all-in-one prebuilt image once (eliminates Spot reinstall penalty):"
echo "  bash scripts/probe_bolt_images.sh --build docker.apple.com/<your-repo>/mm-rec-agent-qwen3vl:v1"
