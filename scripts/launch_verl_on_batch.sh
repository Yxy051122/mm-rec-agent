#!/usr/bin/env bash
# Turnkey multi-node Ray bootstrap inside Apple Bolt `bolt batch`!
# Avoids needing a custom prebuilt KubeRay Docker image by installing ray/verl/sglang
# in setup_command and starting Ray Head on Bolt Batch rank 0 + Workers on ranks 1..N-1.

set -euo pipefail

VERL_SCRIPT=${1:?Usage: launch_verl_on_batch.sh <verl_script.sh>}
RAY_PORT=${RAY_PORT:-6379}

# Resolve rank 0 head IP via Bolt Batch env (`IRISCTL_WORKER_HOSTS` or `apple_bolt.batch.api`)
read -r NODE_RANK NUM_NODES HEAD_IP <<< "$(python3 -c '
import os
try:
    import apple_bolt.batch.api as batch
    tasklets = sorted([t for t in batch.distributed_tasklets() if t.role == "worker"], key=lambda t: t.role_rank)
    print(batch.role_rank(), len(tasklets), tasklets[0].host_ip_address)
except Exception:
    print(os.environ.get("NODE_RANK", "0"), os.environ.get("NNODES", "1"), os.environ.get("MASTER_ADDR", "127.0.0.1"))
')"

echo "[launch_verl_on_batch] node_rank=${NODE_RANK}/${NUM_NODES} head_ip=${HEAD_IP} script=${VERL_SCRIPT}"
export NNODES="${NUM_NODES}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

if [[ "${NODE_RANK}" == "0" ]]; then
  ray start --head --node-ip-address="${HEAD_IP}" --port="${RAY_PORT}" --num-gpus="${GPUS_PER_NODE}" --disable-usage-stats
  echo "[launch_verl_on_batch] Waiting for ${NUM_NODES} Ray nodes to join..."
  python3 -c "
import time, ray
ray.init(address='${HEAD_IP}:${RAY_PORT}')
for _ in range(180):
    alive = sum(1 for n in ray.nodes() if n.get('Alive'))
    if alive >= int('${NUM_NODES}'):
        print(f'All {alive} Ray nodes connected!')
        break
    time.sleep(2)
"
  bash "${VERL_SCRIPT}"
  ray stop --force || true
else
  sleep 8
  ray start --address="${HEAD_IP}:${RAY_PORT}" --num-gpus="${GPUS_PER_NODE}" --block --disable-usage-stats
fi
