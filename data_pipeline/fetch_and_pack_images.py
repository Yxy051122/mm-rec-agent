"""High-Concurrency Multi-Resolution Image Fetcher & verl Parquet Packer.

Supports three data acquisition modes:
  1. `esci_urls` : Reads ESCI + Amazon 2023 metadata with image URLs, downloads concurrently
                   via aiohttp, resizes into 224px thumbnails + 672px hi-res JPEGs.
  2. `hf_marqo`  : Zero-scrape path pulling embedded images directly from HuggingFace
                   (e.g. Marqo/marqo-GS-10M or TIGER-Lab/M-BEIR), avoiding external URL rate limits.
  3. `dry_run`   : Generates synthetic JPEG thumbnails/hi-res + JSONL/Parquet locally for CI/smoke tests.

Outputs:
  - <output_dir>/images/thumbs/<id>_224.jpg
  - <output_dir>/images/hires/<id>_672.jpg
  - <output_dir>/rl_train.jsonl (+ rl_train.parquet when pyarrow/pandas installed, verl schema)
  - <output_dir>/rl_test.jsonl  (+ rl_test.parquet)
  - <output_dir>/cpt_interleaved_domain.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.build_esci_benchmark import (  # noqa: E402
    build_episode,
    format_interleaved_cpt_doc,
    generate_dry_run_dataset,
)


def usable_cpu_count() -> int:
    """Bolt-safe CPU sizing: respects NUMA pinning & sidecar headroom."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 4)


def resize_and_save_pair(
    img: Image.Image,
    item_id: str,
    thumbs_dir: Path,
    hires_dir: Path,
    thumb_size: int = 224,
    hires_size: int = 672,
) -> Tuple[str, str]:
    """Save 224px thumbnail + 672px high-res RGB JPEG atomically."""
    rgb = img.convert("RGB")
    thumb_path = thumbs_dir / f"{item_id}_{thumb_size}.jpg"
    hires_path = hires_dir / f"{item_id}_{hires_size}.jpg"

    if not thumb_path.exists():
        t_img = rgb.copy()
        t_img.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        tmp = thumb_path.with_suffix(".tmp.jpg")
        t_img.save(tmp, format="JPEG", quality=85)
        os.replace(tmp, thumb_path)

    if not hires_path.exists():
        h_img = rgb.copy()
        h_img.thumbnail((hires_size, hires_size), Image.Resampling.LANCZOS)
        tmp = hires_path.with_suffix(".tmp.jpg")
        h_img.save(tmp, format="JPEG", quality=90)
        os.replace(tmp, hires_path)

    return str(thumb_path), str(hires_path)


async def _fetch_one(
    session: Any,
    sem: asyncio.Semaphore,
    item_id: str,
    url: str,
    thumbs_dir: Path,
    hires_dir: Path,
    timeout_s: float = 15.0,
) -> Tuple[str, Optional[Tuple[str, str]]]:
    async with sem:
        try:
            async with session.get(url, timeout=timeout_s) as resp:
                if resp.status != 200:
                    return item_id, None
                raw = await resp.read()
            img = Image.open(io.BytesIO(raw))
            paths = resize_and_save_pair(img, item_id, thumbs_dir, hires_dir)
            return item_id, paths
        except Exception:
            return item_id, None


async def download_url_batch(
    id_to_url: Dict[str, str],
    output_dir: Path,
    concurrency: int = 64,
) -> Dict[str, Tuple[str, str]]:
    import aiohttp

    thumbs_dir = output_dir / "images" / "thumbs"
    hires_dir = output_dir / "images" / "hires"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    hires_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency, ttl_dns_cache=300)
    results: Dict[str, Tuple[str, str]] = {}

    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            _fetch_one(session, sem, iid, url, thumbs_dir, hires_dir)
            for iid, url in id_to_url.items()
        ]
        for coro in asyncio.as_completed(tasks):
            iid, paths = await coro
            if paths is not None:
                results[iid] = paths
    return results


def to_verl_record(episode: Dict[str, Any]) -> Dict[str, Any]:
    """Convert internal episode dict into `verl` RLHFDataset Parquet row schema."""
    return {
        "data_source": episode["data_source"],
        "prompt": episode["prompt"],
        "images": episode["images"],
        "ability": "multimodal_search_rerank",
        "reward_model": {
            "style": "rule",
            "ground_truth": json.dumps(episode["ground_truth"], ensure_ascii=False),
        },
        "extra_info": {
            "query_id": episode["query_id"],
            "difficulty": episode["difficulty"],
        },
    }


def export_jsonl_and_parquet(episodes: List[Dict[str, Any]], out_prefix: Path) -> None:
    jsonl_path = out_prefix.with_suffix(".jsonl")
    with jsonl_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    try:
        import pandas as pd

        verl_rows = [to_verl_record(ep) for ep in episodes]
        df = pd.DataFrame(verl_rows)
        parquet_path = out_prefix.with_suffix(".parquet")
        df.to_parquet(parquet_path, index=False)
        print(f"[pack] Wrote {len(episodes)} rows -> {jsonl_path.name} + {parquet_path.name}")
    except ImportError:
        print(f"[pack] Wrote {len(episodes)} rows -> {jsonl_path.name} (install pandas/pyarrow for .parquet)")


def run_hf_marqo_mode(
    dataset_name: str,
    output_dir: Path,
    max_train_queries: int,
    max_test_queries: int,
) -> None:
    """Zero-scrape loader for HuggingFace datasets with embedded product PIL images."""
    from datasets import load_dataset

    thumbs_dir = output_dir / "images" / "thumbs"
    hires_dir = output_dir / "images" / "hires"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    hires_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(dataset_name, split="train", streaming=True)
    by_query: Dict[str, List[Dict[str, Any]]] = {}
    target_queries = max_train_queries + max_test_queries

    for idx, row in enumerate(ds):
        q = str(row.get("query") or row.get("text") or "").strip()
        img = row.get("image")
        if not q or img is None:
            continue
        if q not in by_query and len(by_query) >= target_queries:
            if all(len(v) >= 8 for v in by_query.values()):
                break
            continue

        bucket = by_query.setdefault(q, [])
        if len(bucket) >= 10:
            continue

        iid = str(row.get("item_id") or row.get("product_id") or f"MQ{idx:07d}")
        thumb_p, hires_p = resize_and_save_pair(img, iid, thumbs_dir, hires_dir)
        score = float(row.get("score", row.get("relevance", 1.0)))
        esci_label = "E" if score >= 0.85 else ("S" if score >= 0.55 else ("C" if score >= 0.25 else "I"))
        bucket.append(
            {
                "item_id": iid,
                "title": str(row.get("title") or row.get("product_title") or f"Product {iid}")[:200],
                "price": row.get("price"),
                "brand": str(row.get("brand", "")),
                "esci_label": esci_label,
                "attrs": row.get("attrs") or {},
                "reviews": [],
                "ocr_text": "",
                "thumb_path": thumb_p,
                "hires_path": hires_p,
            }
        )

    all_eps = [
        build_episode(f"MQ_{qi:05d}", q, cands, constraints={})
        for qi, (q, cands) in enumerate(by_query.items())
        if len(cands) >= 5
    ]
    test_eps = all_eps[:max_test_queries]
    train_eps = all_eps[max_test_queries : max_test_queries + max_train_queries]

    export_jsonl_and_parquet(train_eps, output_dir / "rl_train")
    export_jsonl_and_parquet(test_eps, output_dir / "rl_test")

    cpt_docs = []
    for ep in train_eps:
        q_text = ep["prompt"][1]["content"].splitlines()[0].replace("User Query: ", "")
        for iid, meta in ep["ground_truth"]["item_metadata"].items():
            cpt_docs.append(format_interleaved_cpt_doc({"item_id": iid, "title": f"Item {iid}", **meta}, queries=[q_text]))
    cpt_path = output_dir / "cpt_interleaved_domain.jsonl"
    with cpt_path.open("w", encoding="utf-8") as f:
        for d in cpt_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[pack] Wrote {len(cpt_docs)} interleaved CPT docs -> {cpt_path.name}")


def run_dry_run_mode(output_dir: Path, n_train: int = 24, n_test: int = 12) -> None:
    """Create real JPEG thumbnails/hi-res + packed JSONL/Parquet locally for zero-GPU verification."""
    generate_dry_run_dataset(output_dir, n_train=n_train, n_test=n_test, seed=42)
    thumbs_dir = output_dir / "images" / "thumbs"
    hires_dir = output_dir / "images" / "hires"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    hires_dir.mkdir(parents=True, exist_ok=True)

    palette = [(45, 75, 130), (220, 210, 195), (35, 120, 85), (40, 40, 40), (190, 95, 70)]
    for split in ("rl_train", "rl_test"):
        eps = [json.loads(line) for line in (output_dir / f"{split}.jsonl").open("r", encoding="utf-8")]
        for ep_idx, ep in enumerate(eps):
            new_images: List[str] = []
            for ci, iid in enumerate(ep["ground_truth"]["candidate_ids"]):
                color = palette[(ep_idx + ci) % len(palette)]
                img = Image.new("RGB", (672, 672), color=color)
                thumb_p, hires_p = resize_and_save_pair(img, iid, thumbs_dir, hires_dir)
                ep["ground_truth"]["item_metadata"][iid]["thumb_path"] = thumb_p
                ep["ground_truth"]["item_metadata"][iid]["hires_path"] = hires_p
                new_images.append(thumb_p)
            ep["images"] = new_images
        export_jsonl_and_parquet(eps, output_dir / split)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch multi-res product images & pack verl Parquet shards.")
    parser.add_argument("--mode", choices=["dry_run", "hf_marqo", "esci_urls"], default="dry_run")
    parser.add_argument("--dataset_name", type=str, default="Marqo/marqo-GS-10M")
    parser.add_argument("--url_manifest", type=str, default="", help="JSONL of {item_id, image_url} for esci_urls mode.")
    parser.add_argument("--output_dir", type=str, default="data/packed")
    parser.add_argument("--max_train_queries", type=int, default=20000)
    parser.add_argument("--max_test_queries", type=int, default=2000)
    parser.add_argument("--concurrency", type=int, default=0, help="0 = auto from usable CPUs.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conc = args.concurrency or min(128, usable_cpu_count() * 8)

    if args.mode == "dry_run":
        run_dry_run_mode(out_dir)
    elif args.mode == "hf_marqo":
        run_hf_marqo_mode(args.dataset_name, out_dir, args.max_train_queries, args.max_test_queries)
    elif args.mode == "esci_urls":
        if not args.url_manifest:
            raise SystemExit("--url_manifest is required for esci_urls mode.")
        id_to_url: Dict[str, str] = {}
        with Path(args.url_manifest).open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("item_id") and row.get("image_url"):
                    id_to_url[str(row["item_id"])] = str(row["image_url"])
        fetched = asyncio.run(download_url_batch(id_to_url, out_dir, concurrency=conc))
        manifest_out = out_dir / "fetched_image_index.json"
        manifest_out.write_text(json.dumps(fetched, indent=2), encoding="utf-8")
        print(f"[esci_urls] Fetched {len(fetched)}/{len(id_to_url)} images -> {manifest_out}")


if __name__ == "__main__":
    main()
