#!/usr/bin/env bash
# Stage 3b: 64-GPU Multi-Node FSDP2 Multimodal Interleaved CPT — Qwen3-VL-235B-A22B
set -euo pipefail

export ARTIFACT_DIR="${ARTIFACT_DIR:-${PWD}/artifacts}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${PWD}/checkpoints}"

# Fall back to plain sockets when the NCCL network-plugin config file is absent
if [[ -z "${NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE:-}" ]]; then
  for cfg in /usr/local/gib/configs/guest_config_checker.json /var/lib/tcpxo/lib64/guest_config_checker.json /etc/nccl/guest_config_checker.json; do
    if [[ -f "${cfg}" ]]; then
      export NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE="${cfg}"
      break
    fi
  done
  if [[ -z "${NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE:-}" ]]; then
    export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-none}"
    export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
    export NCCL_SOCKET_NTHREADS="${NCCL_SOCKET_NTHREADS:-4}"
    export NCCL_NSOCKS_PERTHREAD="${NCCL_NSOCKS_PERTHREAD:-4}"
  fi
fi
if [[ -z "${NCCL_TUNER_CONFIG_PATH:-}" ]]; then
  export NCCL_TUNER_PLUGIN="${NCCL_TUNER_PLUGIN:-none}"
  export NCCL_PROFILER_PLUGIN="${NCCL_PROFILER_PLUGIN:-none}"
  export NCCL_ENV_PLUGIN="${NCCL_ENV_PLUGIN:-none}"
fi

PROFILE="${PIPELINE_PROFILE:-full}"
DATA_ARTIFACT_DIR="${DATA_ARTIFACT_DIR:-${ARTIFACT_DIR}/data_v1}"

# flock guarantees one copy per node
python3 scripts/stage_data.py --src "${DATA_ARTIFACT_DIR}" --dst /mnt/data

if [[ "${PROFILE}" == "smoke" ]]; then
  MAX_STEPS="${CPT_235B_STEPS:-10}"
  SAVE_EVERY=5
  VERIFY_RESUME=5
  MAX_SEQ_LEN=2048
else
  MAX_STEPS="${CPT_235B_STEPS:-500}"
  SAVE_EVERY=50
  VERIFY_RESUME=0
  MAX_SEQ_LEN=4096
fi

ARTIFACT_ROOT="${ARTIFACT_DIR}"
CKPT_ROOT="${CHECKPOINT_DIR}"
mkdir -p "${ARTIFACT_ROOT}/cpt_235b" "${CKPT_ROOT}/cpt_235b"

torchrun \
  --nnodes="${NNODES:-8}" \
  --node_rank="${NODE_RANK:-0}" \
  --nproc_per_node="${GPUS_PER_NODE:-8}" \
  --master_addr="${MASTER_ADDR:-127.0.0.1}" \
  --master_port="${MASTER_PORT:-29500}" \
  training/cpt/train_cpt.py \
  --config configs/cpt/qwen3_vl_235b_a22b_cpt.yaml \
  --backend "${CPT_BACKEND:-auto}" \
  --data_dir /mnt/data/cpt_mix_60 \
  --data_root /mnt/data \
  --save_dir "${CKPT_ROOT}/cpt_235b" \
  --artifact_dir "${ARTIFACT_ROOT}/cpt_235b" \
  --max_steps "${MAX_STEPS}" \
  --save_every "${SAVE_EVERY}" \
  --verify_resume_at "${VERIFY_RESUME}" \
  --max_seq_len "${MAX_SEQ_LEN}"
