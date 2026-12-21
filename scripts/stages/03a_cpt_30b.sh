#!/usr/bin/env bash
# Stage 3a: Multi-GPU FSDP2 Multimodal Interleaved CPT — Qwen3-VL-30B-A3B (8x H200/B200)
set -euo pipefail

PROFILE="${PIPELINE_PROFILE:-full}"
: "${DATA_TASK_ID:?DATA_TASK_ID is required}"

python3 scripts/stage_bolt_data.py --task_id "${DATA_TASK_ID}" --src data_v1 --dst /mnt/data

if [[ "${PROFILE}" == "smoke" ]]; then
  MAX_STEPS="${CPT_30B_STEPS:-10}"
  SAVE_EVERY=5
  VERIFY_RESUME=5
  MAX_SEQ_LEN=2048
else
  MAX_STEPS="${CPT_30B_STEPS:-500}"
  SAVE_EVERY=100
  VERIFY_RESUME=0
  MAX_SEQ_LEN=4096
fi

NGPUS="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"
echo "[03a_cpt_30b] profile=${PROFILE} ngpus=${NGPUS} max_steps=${MAX_STEPS} verify_resume_at=${VERIFY_RESUME}"

torchrun --standalone --nproc_per_node="${NGPUS}"   training/cpt/launch_megatron_moe.py   --config configs/cpt/qwen3_vl_30b_a3b_cpt.yaml   --backend "${CPT_BACKEND:-auto}"   --data_dir /mnt/data/cpt_mix_60   --data_root /mnt/data   --save_dir "${BOLT_CHECKPOINT_DIR}/cpt_30b"   --artifact_dir "${BOLT_ARTIFACT_DIR}/cpt_30b"   --max_steps "${MAX_STEPS}"   --save_every "${SAVE_EVERY}"   --verify_resume_at "${VERIFY_RESUME}"   --max_seq_len "${MAX_SEQ_LEN}"
