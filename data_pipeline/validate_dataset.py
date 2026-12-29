"""Fail-fast dataset validator for Stage 1 (`01_data_prep`).

Prevents silent fallback to synthetic dry-run datasets by verifying:
  1. Required JSONL, Parquet, CPT shard, and manifest files exist.
  2. Episode & CPT document counts exceed minimum thresholds for the selected profile (smoke vs full).
  3. Zero synthetic dry-run prefixes (`TR_Q`, `TE_Q`, `amazon_esci_mm` dry-run) when `--forbid_synthetic`.
  4. Episode schema integrity (>=5 candidates, >=2 distinct relevance levels, matching image list).
  5. Sampled image JPEGs exist on disk, decode cleanly, and have non-zero pixel variance (not solid-color mocks).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.path_utils import resolve_image_path  # noqa: E402


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def validate_dataset(
    data_dir: Path,
    min_train_queries: int,
    min_test_queries: int,
    min_cpt_docs: int,
    forbid_synthetic: bool = True,
    require_parquet: bool = True,
    sample_images: int = 50,
) -> Dict[str, Any]:
    errors: List[str] = []

    required_files = [
        data_dir / "rl_train.jsonl",
        data_dir / "rl_test.jsonl",
        data_dir / "cpt_interleaved_domain.jsonl",
        data_dir / "cpt_mix_60" / "cpt_manifest.json",
    ]
    if require_parquet:
        required_files.extend([data_dir / "rl_train.parquet", data_dir / "rl_test.parquet"])

    for req in required_files:
        if not req.exists() or req.stat().st_size == 0:
            errors.append(f"Missing or empty required file: {req}")

    if errors:
        raise RuntimeError("Dataset validation FAILED:\n  - " + "\n  - ".join(errors))

    train_eps = _load_jsonl(data_dir / "rl_train.jsonl")
    test_eps = _load_jsonl(data_dir / "rl_test.jsonl")
    cpt_docs = _load_jsonl(data_dir / "cpt_interleaved_domain.jsonl")

    if len(train_eps) < min_train_queries:
        errors.append(f"rl_train count {len(train_eps)} < required minimum {min_train_queries}")
    if len(test_eps) < min_test_queries:
        errors.append(f"rl_test count {len(test_eps)} < required minimum {min_test_queries}")
    if len(cpt_docs) < min_cpt_docs:
        errors.append(f"cpt_interleaved_domain count {len(cpt_docs)} < required minimum {min_cpt_docs}")

    # Check schema & forbid synthetic dry-run artifacts
    all_img_paths: List[str] = []
    synthetic_hits = 0
    bad_schema_hits = 0
    for split_name, eps in (("train", train_eps), ("test", test_eps)):
        for ep in eps:
            qid = str(ep.get("query_id", ""))
            gt = ep.get("ground_truth") or {}
            cids = gt.get("candidate_ids") or []
            rel_map = gt.get("relevance_map") or {}
            imgs = ep.get("images") or []

            if forbid_synthetic and (qid.startswith("TR_") or qid.startswith("TE_")):
                synthetic_hits += 1
            if len(cids) < 5 or len(imgs) != len(cids) or len(set(rel_map.values())) < 2:
                bad_schema_hits += 1
            all_img_paths.extend(imgs)

    if synthetic_hits > 0:
        errors.append(f"Detected {synthetic_hits} synthetic dry-run episodes (TR_/TE_ prefix) with --forbid_synthetic enabled!")
    if bad_schema_hits > 0:
        errors.append(f"Detected {bad_schema_hits} episodes failing schema check (>=5 cands, matching images, >=2 relevance tiers)")

    # Sample images on disk and verify real JPEG content & pixel variance
    rng = random.Random(42)
    sample_pool = list(dict.fromkeys(all_img_paths))
    chosen = rng.sample(sample_pool, min(sample_images, len(sample_pool))) if sample_pool else []
    missing_imgs = 0
    corrupt_imgs = 0
    flat_imgs = 0
    for img_rel in chosen:
        img_p = resolve_image_path(img_rel, data_dir)
        if not img_p.exists():
            missing_imgs += 1
            continue
        try:
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
                stat = ImageStat.Stat(rgb)
                avg_std = sum(stat.stddev) / max(1, len(stat.stddev))
                if forbid_synthetic and avg_std < 1.0:
                    flat_imgs += 1
        except Exception:
            corrupt_imgs += 1

    if missing_imgs > 0:
        errors.append(f"{missing_imgs}/{len(chosen)} sampled images missing on disk under {data_dir}")
    if corrupt_imgs > 0:
        errors.append(f"{corrupt_imgs}/{len(chosen)} sampled images failed PIL decode")
    if flat_imgs > 0:
        errors.append(f"{flat_imgs}/{len(chosen)} sampled images are flat solid-color synthetic mocks (stddev < 1.0)")

    # Validate CPT docs have non-empty image references
    cpt_with_img = sum(1 for d in cpt_docs if d.get("images"))
    if cpt_with_img < int(0.8 * len(cpt_docs)):
        errors.append(f"Only {cpt_with_img}/{len(cpt_docs)} CPT docs contain image paths (<80%)")

    report = {
        "status": "PASSED" if not errors else "FAILED",
        "data_dir": str(data_dir),
        "train_queries": len(train_eps),
        "test_queries": len(test_eps),
        "cpt_domain_docs": len(cpt_docs),
        "cpt_docs_with_images": cpt_with_img,
        "sampled_images_checked": len(chosen),
        "missing_images": missing_imgs,
        "corrupt_images": corrupt_imgs,
        "flat_synthetic_images": flat_imgs,
        "forbid_synthetic": forbid_synthetic,
        "errors": errors,
    }
    report_path = data_dir / "dataset_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if errors:
        raise RuntimeError("Dataset validation FAILED:\n  - " + "\n  - ".join(errors))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict fail-fast dataset validator.")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--min_train_queries", type=int, default=10000)
    parser.add_argument("--min_test_queries", type=int, default=1000)
    parser.add_argument("--min_cpt_docs", type=int, default=40000)
    parser.add_argument("--allow_synthetic", action="store_true", help="Only for local unit tests.")
    parser.add_argument("--no_require_parquet", action="store_true")
    args = parser.parse_args()

    report = validate_dataset(
        data_dir=Path(args.data_dir),
        min_train_queries=args.min_train_queries,
        min_test_queries=args.min_test_queries,
        min_cpt_docs=args.min_cpt_docs,
        forbid_synthetic=not args.allow_synthetic,
        require_parquet=not args.no_require_parquet,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
