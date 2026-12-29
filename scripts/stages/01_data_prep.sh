#!/usr/bin/env bash
# Stage 1: Real Multimodal E-Commerce Data Prep (Marqo/marqo-GS-10M) + Fail-Fast Validation.
# STRICT POLICY: Never silently fall back to synthetic `--mode dry_run` data!
# Uses /mnt/work local NVMe scratch + packs images into a single images.tar so later
# stages copy a dozen files instead of hundreds of thousands of small JPEGs.

set -euo pipefail

export ARTIFACT_DIR="${ARTIFACT_DIR:-${PWD}/artifacts}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${PWD}/checkpoints}"

PROFILE="${PIPELINE_PROFILE:-full}"
WORK_DIR="/mnt/work/data_v1"
OUT_DIR="${ARTIFACT_DIR}/data_v1"
rm -rf "${WORK_DIR}"
mkdir -p "${WORK_DIR}" "${OUT_DIR}"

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

echo "[01_data_prep] profile=${PROFILE} max_train=${MAX_TRAIN} max_test=${MAX_TEST} work=${WORK_DIR} out=${OUT_DIR}"

python3 data_pipeline/fetch_and_pack_images.py \
  --mode hf_marqo \
  --dataset_name "${HF_DATASET_NAME:-Marqo/marqo-GS-10M}" \
  --max_train_queries "${MAX_TRAIN}" \
  --max_test_queries "${MAX_TEST}" \
  --parquet_image_root "/mnt/data" \
  --output_dir "${WORK_DIR}"

python3 data_pipeline/build_cpt_interleaved.py \
  --domain_jsonl "${WORK_DIR}/cpt_interleaved_domain.jsonl" \
  --output_dir "${WORK_DIR}/cpt_mix_60" \
  --domain_ratio 0.60 \
  --format_mode interleaved

python3 data_pipeline/validate_dataset.py \
  --data_dir "${WORK_DIR}" \
  --min_train_queries "${MIN_TRAIN}" \
  --min_test_queries "${MIN_TEST}" \
  --min_cpt_docs "${MIN_CPT}"

echo "[01_data_prep] Packing images/ -> ${OUT_DIR}/images.tar..."
tar -cf "${OUT_DIR}/images.tar" -C "${WORK_DIR}" images
cp -r "${WORK_DIR}/cpt_mix_60" "${OUT_DIR}/cpt_mix_60"
for f in rl_train.jsonl rl_train.parquet rl_test.jsonl rl_test.parquet cpt_interleaved_domain.jsonl dataset_validation_report.json; do
  if [[ -f "${WORK_DIR}/${f}" ]]; then
    cp "${WORK_DIR}/${f}" "${OUT_DIR}/${f}"
  fi
done
ls -lh "${OUT_DIR}"

echo "[01_data_prep] Real dataset built, validated & tar-packed -> ${OUT_DIR}/dataset_validation_report.json"
