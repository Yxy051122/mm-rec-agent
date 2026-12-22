#!/usr/bin/env bash
# Stage 3b: 64-GPU Multi-Node FSDP2 Multimodal Interleaved CPT — Qwen3-VL-235B-A22B (Bolt Batch)
set -euo pipefail

# Keep multi-node RDMA/EFA net plugin active, but disable config-based NCCL tuner if no config path is provided
if [[ -z "${NCCL_TUNER_CONFIG_PATH:-}" ]]; then
  export NCCL_TUNER_PLUGIN="${NCCL_TUNER_PLUGIN:-none}"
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
