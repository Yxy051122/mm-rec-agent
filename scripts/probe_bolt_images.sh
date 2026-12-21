#!/usr/bin/env bash
# Discover official prebuilt Bolt Docker images (PyTorch/vLLM/verl/Megatron) or build custom image.
set -euo pipefail

BOLT_BIN="${BOLT_BIN:-/Users/xiaoyayi/dev/bolt-cli/venv-new/bin/bolt}"
if [[ ! -x "${BOLT_BIN}" ]]; then
  BOLT_BIN="$(command -v bolt)"
fi

bolt_safe() {
  env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy       NO_PROXY=".apple.com,apple.com" "${BOLT_BIN}" "$@"
}

if [[ "${1:-}" == "--build" ]]; then
  TAG="${2:-mm-rec-agent-qwen3vl:v1}"
  echo "[bolt-image] Building custom Bolt image ${TAG} from docker/Dockerfile.mm_rec_agent..."
  bolt_safe image build --dockerfile docker/Dockerfile.mm_rec_agent --tag "${TAG}" .
  echo "[bolt-image] Done! Export BOLT_GPU_IMAGE=<full_registry_uri_from_above> before running autopilot."
  exit 0
fi

echo "=== Searching official Bolt Docker images (cuda 12.6+ / pytorch / vllm / verl / megatron / ray) ==="
bolt_safe image ls --docker | grep -iE "cuda:12\.[6-9]|pytorch|vllm|sglang|verl|megatron|nemo|ray" | tail -n 50 || true
echo ""
echo "Tip: To use a discovered image across all GPU/RL stages without editing YAMLs:"
echo "  export BOLT_GPU_IMAGE='docker.apple.com/...'"
echo "Or build the all-in-one prebuilt image once (eliminates Spot reinstall penalty):"
echo "  bash scripts/probe_bolt_images.sh --build"
