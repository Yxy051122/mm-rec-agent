#!/usr/bin/env bash
# Stage 1: Real Multimodal E-Commerce Data Prep (Marqo/marqo-GS-10M) + Fail-Fast Validation.
# STRICT POLICY: Never silently fall back to synthetic `--mode dry_run` data!

set -euo pipefail

PROFILE="${PIPELINE_PROFILE:-full}"
OUT_DIR="${BOLT_ARTIFACT_DIR}/data_v1"
mkdir -p "${OUT_DIR}"

if [[ "${PROFILE}" == "smoke" ]]; then
  MAX_TRAIN="${MAX_TRAIN_QUERIES:-300}"
  MAX_TEST="${MAX_TEST_QUERIES:-80}"
  MIN_TRAIN="${MIN_TRAIN_QUERIES:-200}"
  MIN_TEST="${MIN_TEST_QUERIES:-50}"
  MIN_CPT="${MIN_CPT_DOCS:-800}"
else
  MAX_TRAIN="${MAX_TRAIN_QUERIES:-20000}"
  MAX_TEST="${MAX_TEST_QUERIES:-2000}"
  MIN_TRAIN="${MIN_TRAIN_QUERIES:-10000}"
  MIN_TEST="${MIN_TEST_QUERIES:-1000}"
  MIN_CPT="${MIN_CPT_DOCS:-40000}"
fi

echo "[01_data_prep] profile=${PROFILE} max_train=${MAX_TRAIN} max_test=${MAX_TEST} out=${OUT_DIR}"

python3 data_pipeline/fetch_and_pack_images.py   --mode hf_marqo   --dataset_name "${HF_DATASET_NAME:-Marqo/marqo-GS-10M}"   --max_train_queries "${MAX_TRAIN}"   --max_test_queries "${MAX_TEST}"   --parquet_image_root "/mnt/data"   --output_dir "${OUT_DIR}"

python3 data_pipeline/build_cpt_interleaved.py   --domain_jsonl "${OUT_DIR}/cpt_interleaved_domain.jsonl"   --output_dir "${OUT_DIR}/cpt_mix_60"   --domain_ratio 0.60   --format_mode interleaved

python3 data_pipeline/validate_dataset.py   --data_dir "${OUT_DIR}"   --min_train_queries "${MIN_TRAIN}"   --min_test_queries "${MIN_TEST}"   --min_cpt_docs "${MIN_CPT}"

echo "[01_data_prep] Real dataset built and strictly validated -> ${OUT_DIR}/dataset_validation_report.json"
