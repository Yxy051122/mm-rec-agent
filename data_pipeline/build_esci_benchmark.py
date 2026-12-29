"""Build Multimodal E-Commerce Datasets for:
  1. Stage 1 Interleaved Domain CPT (multi-image + OCR + attrs + reviews + queries)
  2. Stage 2/3 List-wise Reranking & Agentic RL episodes (train/test Parquet/JSONL)

Automatically tags each query into difficulty buckets (`simple` vs `hard_visual_multi_constraint`)
so we can directly measure Qwen3-VL-30B-A3B vs Qwen3-VL-235B-A22B scaling across difficulty.

Supports `--dry-run` to synthesize realistic sanity-check data locally with zero downloads.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

ESCI_GAIN = {"E": 3.0, "S": 2.0, "C": 1.0, "I": 0.0}

HARD_QUERY_PATTERNS = [
    re.compile(r"\b(under|below|less than|within|<=?)\s*\$?\d+", re.I),
    re.compile(r"\b(without|no |not |except|avoid)\b", re.I),
    re.compile(r"\b(striped|floral|matte|glossy|slim|oversized|waterproof|vintage|minimalist)\b", re.I),
]

SYSTEM_PROMPT = """You are a multimodal e-commerce search & ranking agent.
Given a user query and candidate products (with thumbnail images and brief titles),
you may optionally call tools to inspect ambiguous items:
  - <tool_call>{"name": "zoom_in", "arguments": {"item_id": "..."}}</tool_call>
  - <tool_call>{"name": "get_reviews", "arguments": {"item_id": "...", "aspect": "..."}}</tool_call>
  - <tool_call>{"name": "get_attrs", "arguments": {"item_id": "..."}}</tool_call>
  - <tool_call>{"name": "filter_by_attr", "arguments": {"key": "price", "op": "lte", "value": 100}}</tool_call>
When ready, output your reasoning inside <think>...</think> and the final ranked list of ALL candidate item IDs
from most relevant to least relevant inside <rank>["id1", "id2", ...]</rank>."""


def classify_difficulty(query: str, constraints: Dict[str, Any]) -> str:
    hits = sum(1 for pat in HARD_QUERY_PATTERNS if pat.search(query))
    if constraints or hits >= 2 or len(query.split()) >= 9:
        return "hard_visual_multi_constraint"
    return "simple"


def format_interleaved_cpt_doc(item: Dict[str, Any], queries: List[str]) -> Dict[str, Any]:
    """Construct an interleaved multimodal document for Stage 1 Domain CPT."""
    attrs_str = ", ".join(f"{k}: {v}" for k, v in (item.get("attrs") or {}).items())
    reviews_str = " | ".join((item.get("reviews") or [])[:3])
    query_str = " ; ".join(queries[:5])
    text = (
        f"<|category|> {item.get('category', 'General')}\n"
        f"<|image|> Main Product View\n"
        f"<|title|> {item['title']}\n"
        f"<|ocr|> {item.get('ocr_text', '')}\n"
        f"<|attributes|> Brand: {item.get('brand', 'Unknown')}, Price: ${item.get('price', 'N/A')}, {attrs_str}\n"
        f"<|reviews|> {reviews_str}\n"
        f"<|user_queries|> {query_str}"
    )
    return {
        "doc_id": f"cpt_{item['item_id']}",
        "images": [p for p in [item.get("hires_path"), item.get("thumb_path")] if p][:1],
        "text": text,
        "source": "ecommerce_interleaved_domain",
    }


def build_episode(
    query_id: str,
    query: str,
    candidates: List[Dict[str, Any]],
    constraints: Dict[str, Any],
) -> Dict[str, Any]:
    """Build one verifiable list-wise RL / evaluation episode."""
    # Source datasets list products best-first. Shuffle per query (deterministically) so that
    # neither the prompt nor `candidate_ids` reveals the relevance order.
    candidates = list(candidates)
    random.Random(f"{query_id}|{query}").shuffle(candidates)

    cand_lines = []
    images = []
    relevance_map = {}
    item_metadata = {}

    for idx, item in enumerate(candidates, start=1):
        iid = str(item["item_id"])
        cand_lines.append(f"[{idx}] ID={iid} | Title={item['title']} | Image=<image>")
        images.append(item.get("thumb_path", f"thumbs/{iid}.jpg"))
        relevance_map[iid] = ESCI_GAIN.get(item["esci_label"], 0.0)
        item_metadata[iid] = {
            "price": item.get("price"),
            "brand": item.get("brand", ""),
            "attrs": item.get("attrs", {}),
            "ocr_text": item.get("ocr_text", ""),
            "reviews": item.get("reviews", []),
            "hires_path": item.get("hires_path", f"hires/{iid}.jpg"),
            "thumb_path": item.get("thumb_path", f"thumbs/{iid}.jpg"),
        }

    difficulty = classify_difficulty(query, constraints)
    user_prompt = (
        f"User Query: {query}\n"
        f"Candidate Products ({len(candidates)} items):\n" + "\n".join(cand_lines) + "\n"
        "Rank all candidate IDs from best to worst."
    )

    return {
        "data_source": "amazon_esci_mm",
        "query_id": query_id,
        "difficulty": difficulty,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "images": images,
        "ground_truth": {
            "candidate_ids": [str(c["item_id"]) for c in candidates],
            "relevance_map": relevance_map,
            "constraints": constraints,
            "item_metadata": item_metadata,
        },
    }


def generate_dry_run_dataset(output_dir: Path, n_train: int = 32, n_test: int = 16, seed: int = 42) -> None:
    """Create realistic synthetic episodes & CPT docs for zero-GPU end-to-end smoke testing."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    colors = ["navy", "ivory", "emerald", "black", "terracotta"]
    fabrics = ["linen", "cotton", "silk", "polyester"]
    styles = ["floral maxi dress", "minimalist waterproof backpack", "vintage matte ceramic mug", "running shoes"]

    def make_split(n_queries: int, prefix: str) -> List[Dict[str, Any]]:
        episodes = []
        for qi in range(n_queries):
            is_hard = (qi % 2 == 1)
            style = rng.choice(styles)
            target_color = rng.choice(colors)
            target_fabric = rng.choice(fabrics)
            max_price = rng.choice([45, 80, 120])

            if is_hard:
                query = f"{target_color} {target_fabric} {style} under ${max_price} slim breathable"
                constraints = {
                    "max_price": max_price,
                    "required_attrs": {"color": target_color, "material": target_fabric},
                }
            else:
                query = f"{target_color} {style}"
                constraints = {}

            cands = []
            labels = ["E", "E", "S", "S", "C", "C", "I", "I"]
            rng.shuffle(labels)
            for ci, lbl in enumerate(labels):
                iid = f"{prefix}_Q{qi:03d}_I{ci:02d}"
                if lbl == "E":
                    color, fabric, price = target_color, target_fabric, round(max_price * rng.uniform(0.5, 0.95), 2)
                elif lbl == "S":
                    color, fabric, price = target_color, rng.choice(fabrics), round(max_price * rng.uniform(0.8, 1.15), 2)
                elif lbl == "C":
                    color, fabric, price = rng.choice(colors), target_fabric, round(max_price * rng.uniform(0.6, 1.2), 2)
                else:
                    color, fabric, price = rng.choice(colors), rng.choice(fabrics), round(max_price * rng.uniform(1.2, 2.0), 2)

                cands.append(
                    {
                        "item_id": iid,
                        "title": f"{color.title()} {fabric.title()} {style.title()} #{ci}",
                        "category": style,
                        "brand": rng.choice(["NordCraft", "VeloMode", "SunLoom", "UrbanPeak"]),
                        "price": price,
                        "esci_label": lbl,
                        "ocr_text": f"100% {fabric.upper()} | {color.upper()} | ${price}",
                        "attrs": {"color": color, "material": fabric, "fit": "slim" if lbl == "E" else "regular"},
                        "reviews": [
                            f"Great {fabric} texture, true to {color} photo." if lbl in ("E", "S") else "Material feels stiff.",
                            "Fits slim and lightweight for summer travel." if lbl == "E" else "Slightly pricey for the quality.",
                        ],
                        "thumb_path": f"thumbs/{iid}_224.jpg",
                        "hires_path": f"hires/{iid}_672.jpg",
                    }
                )
            episodes.append(build_episode(f"{prefix}_{qi:04d}", query, cands, constraints))
        return episodes

    train_eps = make_split(n_train, "TR")
    test_eps = make_split(n_test, "TE")

    cpt_docs = []
    for ep in train_eps[:10]:
        q_text = ep["prompt"][1]["content"].splitlines()[0].replace("User Query: ", "")
        for iid, meta in ep["ground_truth"]["item_metadata"].items():
            cpt_docs.append(
                format_interleaved_cpt_doc(
                    {"item_id": iid, "title": f"Item {iid}", **meta},
                    queries=[q_text],
                )
            )

    for fname, rows in [
        ("rl_train.jsonl", train_eps),
        ("rl_test.jsonl", test_eps),
        ("cpt_interleaved_domain.jsonl", cpt_docs),
    ]:
        path = output_dir / fname
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[dry-run] Wrote train={len(train_eps)}, test={len(test_eps)}, cpt_docs={len(cpt_docs)} to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ESCI + Amazon 2023 Multimodal CPT & RL datasets.")
    parser.add_argument("--dry-run", action="store_true", help="Generate synthetic data for local smoke testing.")
    parser.add_argument("--esci_path", type=str, default="", help="Path to Amazon ESCI examples parquet.")
    parser.add_argument("--meta_path", type=str, default="", help="Path to merged Amazon 2023 metadata JSONL.")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--max_train_queries", type=int, default=20000)
    parser.add_argument("--max_test_queries", type=int, default=2000)
    args = parser.parse_args()

    out = Path(args.output_dir)
    if args.dry_run:
        generate_dry_run_dataset(out)
        return

    if not args.esci_path or not args.meta_path:
        raise SystemExit("Provide --esci_path and --meta_path, or run with --dry-run for local smoke testing.")

    # Real cluster path: stream ESCI parquet + join Amazon 2023 metadata by ASIN (product_id)
    import pandas as pd

    esci_df = pd.read_parquet(args.esci_path)
    esci_df = esci_df[esci_df["product_locale"] == "us"]

    meta_by_asin: Dict[str, Dict[str, Any]] = {}
    with Path(args.meta_path).open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            asin = row.get("parent_asin") or row.get("asin")
            if asin:
                meta_by_asin[str(asin)] = row

    grouped = esci_df.groupby("query_id")
    train_eps, test_eps = [], []
    for qid, grp in grouped:
        split = str(grp["split"].iloc[0])
        if split == "train" and len(train_eps) >= args.max_train_queries:
            continue
        if split == "test" and len(test_eps) >= args.max_test_queries:
            continue

        cands = []
        for _, row in grp.head(10).iterrows():
            asin = str(row["product_id"])
            meta = meta_by_asin.get(asin)
            if not meta:
                continue
            cands.append(
                {
                    "item_id": asin,
                    "title": str(meta.get("title") or row.get("product_title", ""))[:200],
                    "brand": str(meta.get("store") or row.get("product_brand", "")),
                    "price": meta.get("price"),
                    "esci_label": str(row["esci_label"]),
                    "attrs": meta.get("details") or {},
                    "reviews": meta.get("top_reviews") or [],
                    "ocr_text": meta.get("ocr_text", ""),
                    "thumb_path": f"thumbs/{asin}_224.jpg",
                    "hires_path": f"hires/{asin}_672.jpg",
                }
            )
        if len(cands) < 5:
            continue
        ep = build_episode(str(qid), str(grp["query"].iloc[0]), cands, constraints={})
        if split == "test":
            test_eps.append(ep)
        else:
            train_eps.append(ep)

    out.mkdir(parents=True, exist_ok=True)
    for fname, rows in [("rl_train.jsonl", train_eps), ("rl_test.jsonl", test_eps)]:
        with (out / fname).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[real] Wrote train={len(train_eps)}, test={len(test_eps)} to {out}")


if __name__ == "__main__":
    main()
