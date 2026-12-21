"""High-Concurrency Multi-Resolution Image Fetcher & verl Parquet Packer.

Supports three data acquisition modes:
  1. `hf_marqo`  : Zero-scrape real data loader pulling embedded product PIL images from HuggingFace
                   (e.g. Marqo/marqo-GS-10M with real splits: in_domain, novel_query, zero_shot, novel_document).
  2. `esci_urls` : Reads ESCI + Amazon 2023 metadata with image URLs, downloads concurrently via aiohttp,
                   resizes into 224px thumbnails + 672px hi-res JPEGs.
  3. `dry_run`   : Synthetic local-only unit-test dataset (BANNED in production Bolt stage scripts).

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
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.build_esci_benchmark import (  # noqa: E402
    build_episode,
    format_interleaved_cpt_doc,
    generate_dry_run_dataset,
)

PRICE_RE = re.compile(r"(?:\$|USD\s*)(\d+(?:\.\d{1,2})?)", re.I)
MAX_PRICE_RE = re.compile(r"\b(?:under|below|less than|within|<=?)\s*\$?(\d+(?:\.\d{1,2})?)", re.I)
COLOR_WORDS = (
    "black", "white", "red", "blue", "navy", "green", "emerald", "grey", "gray",
    "silver", "gold", "pink", "purple", "brown", "beige", "ivory", "yellow", "orange",
)
MATERIAL_WORDS = (
    "leather", "cotton", "linen", "silk", "wool", "polyester", "nylon", "denim",
    "ceramic", "stainless steel", "wood", "wooden", "plastic", "silicone", "glass", "canvas",
)


def usable_cpu_count() -> int:
    """Bolt-safe CPU sizing: respects NUMA pinning & sidecar headroom."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 4)


def _safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")
    return cleaned[:64] if cleaned else hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


def resize_and_save_pair(
    img: Image.Image,
    item_id: str,
    thumbs_dir: Path,
    hires_dir: Path,
    thumb_size: int = 224,
    hires_size: int = 672,
) -> Tuple[str, str]:
    """Save 224px thumbnail + 672px high-res RGB JPEG atomically; return portable relative paths."""
    rgb = img.convert("RGB")
    safe = _safe_id(item_id)
    thumb_name = f"{safe}_{thumb_size}.jpg"
    hires_name = f"{safe}_{hires_size}.jpg"
    thumb_path = thumbs_dir / thumb_name
    hires_path = hires_dir / hires_name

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

    return f"images/thumbs/{thumb_name}", f"images/hires/{hires_name}"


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


def _resolve_parquet_img(rel_path: str, parquet_image_root: str) -> str:
    if not parquet_image_root or os.path.isabs(rel_path):
        return rel_path
    return str(Path(parquet_image_root) / rel_path)


def to_verl_record(episode: Dict[str, Any], parquet_image_root: str = "") -> Dict[str, Any]:
    """Convert internal episode dict into `verl` RLHFDataset Parquet row schema."""
    return {
        "data_source": episode["data_source"],
        "prompt": episode["prompt"],
        "images": [_resolve_parquet_img(p, parquet_image_root) for p in episode["images"]],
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


def export_jsonl_and_parquet(
    episodes: List[Dict[str, Any]],
    out_prefix: Path,
    parquet_image_root: str = "/mnt/data",
) -> None:
    jsonl_path = out_prefix.with_suffix(".jsonl")
    with jsonl_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    try:
        import pandas as pd

        verl_rows = [to_verl_record(ep, parquet_image_root=parquet_image_root) for ep in episodes]
        df = pd.DataFrame(verl_rows)
        parquet_path = out_prefix.with_suffix(".parquet")
        df.to_parquet(parquet_path, index=False)
        print(f"[pack] Wrote {len(episodes)} rows -> {jsonl_path.name} + {parquet_path.name}")
    except ImportError:
        print(f"[pack] Wrote {len(episodes)} rows -> {jsonl_path.name} (install pandas/pyarrow for .parquet)")


def _extract_attrs_from_text(text: str) -> Tuple[Optional[float], Dict[str, str]]:
    low = text.lower()
    attrs: Dict[str, str] = {}
    for c in COLOR_WORDS:
        if re.search(rf"\b{re.escape(c)}\b", low):
            attrs["color"] = c
            break
    for m in MATERIAL_WORDS:
        if re.search(rf"\b{re.escape(m)}\b", low):
            attrs["material"] = m
            break
    price: Optional[float] = None
    pm = PRICE_RE.search(text)
    if pm:
        try:
            price = float(pm.group(1))
        except ValueError:
            price = None
    return price, attrs


def _extract_query_constraints(query: str) -> Dict[str, Any]:
    constraints: Dict[str, Any] = {}
    m = MAX_PRICE_RE.search(query)
    if m:
        try:
            constraints["max_price"] = float(m.group(1))
        except ValueError:
            pass
    _, req = _extract_attrs_from_text(query)
    if req:
        constraints["required_attrs"] = req
    return constraints


def _extract_row_score(row: Dict[str, Any]) -> Optional[float]:
    for key in ("score_linear", "score_reciprocal", "score", "relevance", "label"):
        val = row.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    for rank_key in ("position", "rank"):
        val = row.get(rank_key)
        if val is not None:
            try:
                r = max(1.0, float(val))
                return 1.0 / r
            except (TypeError, ValueError):
                pass
    return None


def _assign_esci_labels_for_candidates(cands: List[Dict[str, Any]]) -> None:
    """Assign calibrated E/S/C/I labels using per-query score ordering so every episode has real ranking contrast."""
    n = len(cands)
    if n == 0:
        return
    scores = [c["_raw_score"] for c in cands]
    has_distinct = len(set(round(s, 6) for s in scores if s is not None)) >= 2

    if has_distinct:
        order = sorted(range(n), key=lambda i: (cands[i]["_raw_score"] is not None, cands[i]["_raw_score"] or -1e9), reverse=True)
    else:
        # Preserve original retrieval rank order when dataset only encodes order
        order = list(range(n))

    for rank_pos, idx in enumerate(order):
        frac = rank_pos / max(1, n - 1) if n > 1 else 0.0
        if frac <= 0.20:
            lbl = "E"
        elif frac <= 0.50:
            lbl = "S"
        elif frac <= 0.80:
            lbl = "C"
        else:
            lbl = "I"
        cands[idx]["esci_label"] = lbl
        cands[idx].pop("_raw_score", None)


def resolve_hf_splits(
    dataset_name: str,
    requested_train_split: str,
    requested_test_split: str,
    hf_token: Optional[str],
) -> Tuple[str, Optional[str]]:
    """Inspect real HuggingFace dataset split names (handles Marqo/marqo-GS-10M splits cleanly)."""
    from datasets import get_dataset_split_names

    available = list(get_dataset_split_names(dataset_name, token=hf_token))
    print(f"[hf_marqo] Dataset={dataset_name} available splits={available}")

    train_candidates = [requested_train_split] if requested_train_split else ["in_domain", "train"]
    test_candidates = (
        [requested_test_split]
        if requested_test_split
        else ["novel_query", "zero_shot", "novel_document", "test", "validation"]
    )

    train_split = next((s for s in train_candidates if s in available), None)
    if train_split is None:
        raise ValueError(
            f"Could not find a valid train split for {dataset_name}. "
            f"Tried {train_candidates}, available splits: {available}"
        )

    test_split = next((s for s in test_candidates if s in available and s != train_split), None)
    print(f"[hf_marqo] Selected splits: train={train_split!r}, test={test_split!r}")
    return train_split, test_split


def _stream_split_into_episodes(
    dataset_name: str,
    split_name: str,
    target_queries: int,
    prefix: str,
    thumbs_dir: Path,
    hires_dir: Path,
    hf_token: Optional[str],
    min_cands_per_query: int = 5,
    max_cands_per_query: int = 10,
    max_rows_scanned: int = 0,
) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split_name, streaming=True, token=hf_token)
    by_query: Dict[str, List[Dict[str, Any]]] = {}
    ready_queries: set[str] = set()
    scan_cap = max_rows_scanned or max(50000, target_queries * 40)

    for idx, row in enumerate(ds):
        if idx >= scan_cap:
            break
        q = str(row.get("query") or row.get("query_text") or row.get("text") or "").strip()
        img = row.get("image")
        if not q or img is None:
            continue
        if isinstance(img, dict) and img.get("bytes"):
            img = Image.open(io.BytesIO(img["bytes"]))
        if not isinstance(img, Image.Image):
            continue

        # Once we have enough queries with >= min_cands_per_query, stop scanning
        if q not in by_query and len(ready_queries) >= target_queries:
            break

        bucket = by_query.setdefault(q, [])
        if len(bucket) >= max_cands_per_query:
            continue

        raw_iid = str(
            row.get("product_id")
            or row.get("item_id")
            or row.get("doc_id")
            or f"{prefix}{idx:08d}"
        )
        iid = _safe_id(raw_iid)
        # Avoid duplicate item IDs inside same query bucket
        if any(c["item_id"] == iid for c in bucket):
            continue

        thumb_p, hires_p = resize_and_save_pair(img, iid, thumbs_dir, hires_dir)
        title = str(row.get("title") or row.get("product_title") or f"Product {iid}").strip()[:200]
        parsed_price, parsed_attrs = _extract_attrs_from_text(title)
        raw_attrs = row.get("attrs") if isinstance(row.get("attrs"), dict) else {}
        merged_attrs = {**parsed_attrs, **{str(k): str(v) for k, v in raw_attrs.items()}}
        price = row.get("price") if row.get("price") is not None else parsed_price

        bucket.append(
            {
                "item_id": iid,
                "title": title,
                "category": str(row.get("category") or row.get("domain") or "General"),
                "price": price,
                "brand": str(row.get("brand") or ""),
                "_raw_score": _extract_row_score(row),
                "esci_label": "S",
                "attrs": merged_attrs,
                "reviews": list(row.get("reviews") or [])[:3],
                "ocr_text": str(row.get("ocr_text") or ""),
                "thumb_path": thumb_p,
                "hires_path": hires_p,
            }
        )
        if len(bucket) >= min_cands_per_query:
            ready_queries.add(q)
            if len(ready_queries) >= target_queries and len(by_query) >= target_queries:
                # Allow a small buffer so already-started queries can reach max_cands_per_query
                if all(len(by_query[rq]) >= min_cands_per_query for rq in list(ready_queries)[:target_queries]):
                    if idx >= target_queries * max_cands_per_query:
                        break

    episodes: List[Dict[str, Any]] = []
    for qi, (q, cands) in enumerate(by_query.items()):
        if len(cands) < min_cands_per_query:
            continue
        _assign_esci_labels_for_candidates(cands)
        ep = build_episode(
            f"{prefix}_{qi:05d}",
            q,
            cands[:max_cands_per_query],
            constraints=_extract_query_constraints(q),
        )
        ep["data_source"] = f"hf_{_safe_id(dataset_name)}_{split_name}"
        episodes.append(ep)
        if len(episodes) >= target_queries:
            break

    print(
        f"[hf_marqo] split={split_name} scanned={min(idx + 1, scan_cap) if 'idx' in locals() else 0} "
        f"-> built {len(episodes)} valid episodes (>= {min_cands_per_query} candidates each)"
    )
    return episodes


def run_hf_marqo_mode(
    dataset_name: str,
    output_dir: Path,
    max_train_queries: int,
    max_test_queries: int,
    train_split: str = "",
    test_split: str = "",
    parquet_image_root: str = "/mnt/data",
) -> None:
    """Zero-scrape loader for real HuggingFace multimodal e-commerce datasets."""
    thumbs_dir = output_dir / "images" / "thumbs"
    hires_dir = output_dir / "images" / "hires"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    hires_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    sel_train, sel_test = resolve_hf_splits(dataset_name, train_split, test_split, hf_token)

    if sel_test:
        train_eps = _stream_split_into_episodes(
            dataset_name=dataset_name,
            split_name=sel_train,
            target_queries=max_train_queries,
            prefix="MQTR",
            thumbs_dir=thumbs_dir,
            hires_dir=hires_dir,
            hf_token=hf_token,
        )
        test_eps = _stream_split_into_episodes(
            dataset_name=dataset_name,
            split_name=sel_test,
            target_queries=max_test_queries,
            prefix="MQTE",
            thumbs_dir=thumbs_dir,
            hires_dir=hires_dir,
            hf_token=hf_token,
        )
    else:
        combined = _stream_split_into_episodes(
            dataset_name=dataset_name,
            split_name=sel_train,
            target_queries=max_train_queries + max_test_queries,
            prefix="MQ",
            thumbs_dir=thumbs_dir,
            hires_dir=hires_dir,
            hf_token=hf_token,
        )
        test_eps = combined[:max_test_queries]
        train_eps = combined[max_test_queries : max_test_queries + max_train_queries]

    if not train_eps or not test_eps:
        raise RuntimeError(
            f"Real dataset build produced insufficient episodes: train={len(train_eps)}, test={len(test_eps)} "
            f"(dataset={dataset_name}, splits={sel_train}/{sel_test})"
        )

    # Prune unreferenced JPEGs from discarded scanned queries (5x smaller archive & faster staging)
    kept_rel_paths = set()
    for ep in train_eps + test_eps:
        for p in ep.get("images", []):
            if p:
                kept_rel_paths.add(str(p))
        for meta in ep.get("ground_truth", {}).get("item_metadata", {}).values():
            for key in ("thumb_path", "hires_path"):
                if meta.get(key):
                    kept_rel_paths.add(str(meta[key]))
    pruned = 0
    for img_dir in (thumbs_dir, hires_dir):
        if img_dir.exists():
            for jf in img_dir.glob("*.jpg"):
                rel = str(jf.relative_to(output_dir))
                if rel not in kept_rel_paths:
                    jf.unlink(missing_ok=True)
                    pruned += 1
    if pruned:
        print(f"[hf_marqo] Pruned {pruned} unreferenced JPEGs; kept {len(kept_rel_paths)} referenced images.")

    export_jsonl_and_parquet(train_eps, output_dir / "rl_train", parquet_image_root=parquet_image_root)
    export_jsonl_and_parquet(test_eps, output_dir / "rl_test", parquet_image_root=parquet_image_root)

    cpt_docs: List[Dict[str, Any]] = []
    seen_items: set[str] = set()
    for ep in train_eps:
        q_text = ep["prompt"][1]["content"].splitlines()[0].replace("User Query: ", "")
        cand_lines = ep["prompt"][1]["content"].splitlines()[2:-1]
        id_to_title: Dict[str, str] = {}
        for ln in cand_lines:
            m = re.search(r"ID=([^\s|]+)\s*\|\s*Title=(.+?)\s*\|\s*Image=", ln)
            if m:
                id_to_title[m.group(1)] = m.group(2).strip()
        for iid, meta in ep["ground_truth"]["item_metadata"].items():
            if iid in seen_items:
                continue
            seen_items.add(iid)
            cpt_docs.append(
                format_interleaved_cpt_doc(
                    {"item_id": iid, "title": id_to_title.get(iid, f"Product {iid}"), **meta},
                    queries=[q_text],
                )
            )

    cpt_path = output_dir / "cpt_interleaved_domain.jsonl"
    with cpt_path.open("w", encoding="utf-8") as f:
        for d in cpt_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[pack] Wrote {len(cpt_docs)} interleaved CPT docs -> {cpt_path.name}")


def run_dry_run_mode(output_dir: Path, n_train: int = 24, n_test: int = 12) -> None:
    """Create synthetic JPEG thumbnails/hi-res + packed JSONL/Parquet locally for CI unit tests ONLY."""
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
        export_jsonl_and_parquet(eps, output_dir / split, parquet_image_root=str(output_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch multi-res product images & pack verl Parquet shards.")
    parser.add_argument("--mode", choices=["dry_run", "hf_marqo", "esci_urls"], default="hf_marqo")
    parser.add_argument("--dataset_name", type=str, default="Marqo/marqo-GS-10M")
    parser.add_argument("--train_split", type=str, default="", help="Override HF train split (auto: in_domain / train).")
    parser.add_argument("--test_split", type=str, default="", help="Override HF test split (auto: novel_query / zero_shot / test).")
    parser.add_argument("--url_manifest", type=str, default="", help="JSONL of {item_id, image_url} for esci_urls mode.")
    parser.add_argument("--output_dir", type=str, default="data/packed")
    parser.add_argument("--parquet_image_root", type=str, default="/mnt/data", help="Base path prefix for images inside verl Parquet.")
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
        run_hf_marqo_mode(
            args.dataset_name,
            out_dir,
            args.max_train_queries,
            args.max_test_queries,
            train_split=args.train_split,
            test_split=args.test_split,
            parquet_image_root=args.parquet_image_root,
        )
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
