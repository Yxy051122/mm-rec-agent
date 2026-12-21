#!/usr/bin/env bash
set -euo pipefail

mkdir -p /mnt/data
python3 -c "import apple_bolt as bolt; bolt.copy_artifacts('${DATA_TASK_ID}', src='data_v1', dst='/mnt/data')"

python3 training/cpt/launch_megatron_moe.py \
  --config configs/cpt/qwen3_vl_30b_a3b_cpt.yaml \
  --data_dir /mnt/data/cpt_mix_60 \
  --save_dir "${BOLT_CHECKPOINT_DIR}/cpt_30b" \
  --artifact_dir "${BOLT_ARTIFACT_DIR}/cpt_30b" \
  --max_steps 500

python3 eval/run_vlm_baseline.py \
  --model "${BOLT_CHECKPOINT_DIR}/cpt_30b/latest_hf" \
  --test_file /mnt/data/rl_test.jsonl \
  --tp 4 \
  --output_dir "${BOLT_ARTIFACT_DIR}/cpt_30b_eval"
