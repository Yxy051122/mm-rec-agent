#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${BOLT_ARTIFACT_DIR}/data_v1"
mkdir -p "${OUT_DIR}"

if ! python3 data_pipeline/fetch_and_pack_images.py \
  --mode hf_marqo \
  --dataset_name Marqo/marqo-GS-10M \
  --max_train_queries 20000 \
  --max_test_queries 2000 \
  --output_dir "${OUT_DIR}"; then
  echo "[warn] HF Marqo fetch failed; falling back to local synthetic multi-res dataset"
  python3 data_pipeline/fetch_and_pack_images.py --mode dry_run --output_dir "${OUT_DIR}"
fi

if [[ -f "${OUT_DIR}/cpt_interleaved_domain.jsonl" ]]; then
  python3 data_pipeline/build_cpt_interleaved.py \
    --domain_jsonl "${OUT_DIR}/cpt_interleaved_domain.jsonl" \
    --output_dir "${OUT_DIR}/cpt_mix_60" \
    --domain_ratio 0.60 \
    --format_mode interleaved
fi
