#!/usr/bin/env bash
# Multi-node Ray bootstrap for verl. Run once per node with NODE_RANK, NNODES and MASTER_ADDR set:
# rank 0 starts the Ray head and the training script, the other ranks join as workers.

set -euo pipefail

VERL_SCRIPT=${1:?Usage: launch_verl_multinode.sh <verl_script.sh>}
RAY_PORT=${RAY_PORT:-6379}
RAY_WAIT_TIMEOUT_S=${RAY_WAIT_TIMEOUT_S:-2700}

# Ray 2.56+ enables token auth by default; disable on an isolated training network
# so workers can join the head node without out-of-band ~/.ray/auth_token sync.
export RAY_AUTH_MODE=disabled

# Resolve rank 0 head IP and this node's IPv4 address
to_ip() { python3 -c 'import socket,sys; print(socket.gethostbyname(sys.argv[1]))' "$1"; }
NODE_RANK="${NODE_RANK:-0}"
NUM_NODES="${NNODES:-1}"
HEAD_IP="$(to_ip "${MASTER_ADDR:-127.0.0.1}")"
LOCAL_IP="${NODE_IP:-$([[ "${NODE_RANK}" == "0" ]] && echo "${HEAD_IP}" || to_ip "$(hostname)")}"

echo "[launch_verl_multinode] node_rank=${NODE_RANK}/${NUM_NODES} head_ip=${HEAD_IP} local_ip=${LOCAL_IP} script=${VERL_SCRIPT}"
export NNODES="${NUM_NODES}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

if [[ "${NODE_RANK}" == "0" ]]; then
  ray stop --force >/dev/null 2>&1 || true
  ray start --head     --node-ip-address="${HEAD_IP}"     --port="${RAY_PORT}"     --num-gpus="${GPUS_PER_NODE}"     --disable-usage-stats

  export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"
  echo "[launch_verl_multinode] Head started at ${RAY_ADDRESS}. Waiting up to ${RAY_WAIT_TIMEOUT_S}s for ${NUM_NODES} Ray nodes to join..."
  python3 -c "
import sys, time, ray
ray.init(address='${HEAD_IP}:${RAY_PORT}', ignore_reinit_error=True)
deadline = time.time() + int('${RAY_WAIT_TIMEOUT_S}')
target = int('${NUM_NODES}')
last_alive = -1
while time.time() < deadline:
    alive = sum(1 for n in ray.nodes() if n.get('Alive'))
    if alive != last_alive:
        print(f'[launch_verl_multinode] Alive Ray nodes: {alive}/{target}', flush=True)
        last_alive = alive
    if alive >= target:
        print(f'[launch_verl_multinode] All {alive}/{target} Ray nodes connected!', flush=True)
        ray.shutdown()
        sys.exit(0)
    time.sleep(3)
ray.shutdown()
raise SystemExit(f'Timed out waiting for {target} Ray nodes (only {last_alive} connected)')
"
  set +e
  bash "${VERL_SCRIPT}"
  VERL_RC=$?
  set -e
  ray stop --force >/dev/null 2>&1 || true
  exit "${VERL_RC}"
else
  echo "[launch_verl_multinode] Worker rank ${NODE_RANK} waiting up to ${RAY_WAIT_TIMEOUT_S}s for head ${HEAD_IP}:${RAY_PORT}..."
  python3 -c "
import socket, sys, time
host = '${HEAD_IP}'
port = int('${RAY_PORT}')
deadline = time.time() + int('${RAY_WAIT_TIMEOUT_S}')
while time.time() < deadline:
    try:
        with socket.create_connection((host, port), timeout=3):
            print(f'[launch_verl_multinode] Head {host}:{port} is reachable!', flush=True)
            sys.exit(0)
    except OSError:
        time.sleep(3)
raise SystemExit(f'Timed out waiting for Ray head at {host}:{port}')
"
  ray stop --force >/dev/null 2>&1 || true
  T_START=$(date +%s)
  set +e
  ray start     --address="${HEAD_IP}:${RAY_PORT}"     --node-ip-address="${LOCAL_IP}"     --num-gpus="${GPUS_PER_NODE}"     --block     --disable-usage-stats
  RAY_RC=$?
  set -e
  T_ELAPSED=$(( $(date +%s) - T_START ))
  # When Head finishes training and calls `ray stop --force`, workers unblock cleanly;
  # exit 0 if worker stayed connected >= 15s (or head port closed).
  if [[ "${RAY_RC}" -ne 0 ]] && [[ "${T_ELAPSED}" -lt 15 ]]; then
    echo "[launch_verl_multinode] Worker rank ${NODE_RANK} failed quickly (rc=${RAY_RC}, elapsed=${T_ELAPSED}s)" >&2
    exit "${RAY_RC}"
  fi
  echo "[launch_verl_multinode] Worker rank ${NODE_RANK} exited cleanly after ${T_ELAPSED}s (ray_rc=${RAY_RC})."
fi
