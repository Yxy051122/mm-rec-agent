#!/usr/bin/env bash
# Stage 3b: 64-GPU Multi-Node FSDP2 Multimodal Interleaved CPT — Qwen3-VL-235B-A22B (Bolt Batch)
set -euo pipefail

# Guard against GCP config_checker_shim crash (`guest_config_checker.cc -> 3`) when config file is absent in EFA container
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
: "${DATA_TASK_ID:?DATA_TASK_ID is required}"

# Safe for processes_per_node=8: flock guarantees only 1 process per node pulls data to /mnt/data
python3 scripts/stage_bolt_data.py --task_id "${DATA_TASK_ID}" --src data_v1 --dst /mnt/data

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

ARTIFACT_ROOT="${IRISCTL_SHARED_ARTIFACT_DIR:-${BOLT_ARTIFACT_DIR:-/mnt/artifacts}}"
CKPT_ROOT="${IRISCTL_CHECKPOINT_DIR:-${BOLT_CHECKPOINT_DIR:-/mnt/checkpoints}}"
mkdir -p "${ARTIFACT_ROOT}/cpt_235b" "${CKPT_ROOT}/cpt_235b"

python3 training/cpt/launch_megatron_moe.py   --config configs/cpt/qwen3_vl_235b_a22b_cpt.yaml   --backend "${CPT_BACKEND:-auto}"   --data_dir /mnt/data/cpt_mix_60   --data_root /mnt/data   --save_dir "${CKPT_ROOT}/cpt_235b"   --artifact_dir "${ARTIFACT_ROOT}/cpt_235b"   --max_steps "${MAX_STEPS}"   --save_every "${SAVE_EVERY}"   --verify_resume_at "${VERIFY_RESUME}"   --max_seq_len "${MAX_SEQ_LEN}"
