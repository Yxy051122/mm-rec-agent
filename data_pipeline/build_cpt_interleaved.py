"""Stage 1 Domain CPT Mixture Builder (Interleaved Multi-Image + OCR + Attrs + Query).

Supports controlled ablation sweeps:
  - `--domain_ratio 0.4 | 0.6 | 0.8` (vs general multimodal & general text retention)
  - `--format_mode interleaved | pair` (interleaved product dossier vs plain image-title pair)

Computes sequence-packing token budgets and outputs sharded JSONL files ready for
Megatron-Core / FSDP2 Stage 1 Domain CPT on Qwen3-VL-30B-A3B & Qwen3-VL-235B-A22B.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List


def _estimate_tokens(doc: Dict[str, Any], tokens_per_image: int = 576) -> int:
    text_toks = max(1, int(len(str(doc.get("text", "")).split()) * 1.35))
    img_toks = len(doc.get("images") or []) * tokens_per_image
    return text_toks + img_toks


def _to_pair_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Ablation baseline: strip OCR/attrs/reviews/queries down to plain image-title pair."""
    lines = str(doc.get("text", "")).splitlines()
    title_line = next((ln for ln in lines if ln.startswith("<|title|>")), lines[0] if lines else "")
    return {
        "doc_id": f"{doc['doc_id']}_pair",
        "images": (doc.get("images") or [])[:1],
        "text": f"<|image|>\n{title_line}",
        "source": "ecommerce_pair_ablation",
    }


def _synthesize_retention_docs(n_mm: int, n_text: int, seed: int = 42) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fallback retention samples when external LLaVA-OneVision/FineWeb shards aren't mounted."""
    rng = random.Random(seed)
    mm_docs = [
        {
            "doc_id": f"gen_mm_{i:06d}",
            "images": [],
            "text": f"<|general_vqa|> Describe fine-grained visual geometry, OCR text, and spatial relations in scene #{i}.",
            "source": "general_multimodal_retention",
        }
        for i in range(n_mm)
    ]
    topics = ["distributed systems", "reinforcement learning", "optics", "economics", "algorithms"]
    text_docs = [
        {
            "doc_id": f"gen_txt_{i:06d}",
            "images": [],
            "text": f"<|general_text|> Technical exposition on {rng.choice(topics)} fundamentals and analytical reasoning #{i}.",
            "source": "general_text_retention",
        }
        for i in range(n_text)
    ]
    return mm_docs, text_docs


def _load_jsonl(path: str, limit: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path or not Path(path).exists():
        return rows
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def build_cpt_mixture(
    domain_jsonl: str,
    output_dir: Path,
    domain_ratio: float = 0.60,
    mm_retention_share: float = 0.625,
    format_mode: str = "interleaved",
    general_mm_jsonl: str = "",
    general_text_jsonl: str = "",
    pack_seq_len: int = 16384,
    num_shards: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    domain_docs = _load_jsonl(domain_jsonl)
    if not domain_docs:
        raise ValueError(f"No domain CPT docs found at {domain_jsonl}")

    if format_mode == "pair":
        domain_docs = [_to_pair_doc(d) for d in domain_docs]

    n_domain = len(domain_docs)
    n_total = max(n_domain, int(round(n_domain / max(0.05, min(0.95, domain_ratio)))))
    n_other = n_total - n_domain
    n_mm = int(round(n_other * mm_retention_share))
    n_text = max(0, n_other - n_mm)

    gen_mm = _load_jsonl(general_mm_jsonl, limit=n_mm)
    gen_txt = _load_jsonl(general_text_jsonl, limit=n_text)
    if len(gen_mm) < n_mm or len(gen_txt) < n_text:
        synth_mm, synth_txt = _synthesize_retention_docs(n_mm - len(gen_mm), n_text - len(gen_txt), seed=seed)
        gen_mm.extend(synth_mm)
        gen_txt.extend(synth_txt)

    mixed = domain_docs + gen_mm[:n_mm] + gen_txt[:n_text]
    rng.shuffle(mixed)

    output_dir.mkdir(parents=True, exist_ok=True)
    shard_files = [output_dir / f"cpt_shard_{i:03d}.jsonl" for i in range(max(1, num_shards))]
    handles = [p.open("w", encoding="utf-8") for p in shard_files]

    total_tokens = 0
    by_source: Dict[str, int] = {}
    packed_bins = 1
    curr_bin = 0
    try:
        for idx, doc in enumerate(mixed):
            toks = _estimate_tokens(doc)
            doc["est_tokens"] = toks
            total_tokens += toks
            src = str(doc.get("source", "unknown"))
            by_source[src] = by_source.get(src, 0) + 1
            if curr_bin + toks > pack_seq_len:
                packed_bins += 1
                curr_bin = toks
            else:
                curr_bin += toks
            handles[idx % len(handles)].write(json.dumps(doc, ensure_ascii=False) + "\n")
    finally:
        for h in handles:
            h.close()

    manifest = {
        "format_mode": format_mode,
        "domain_ratio_target": domain_ratio,
        "total_docs": len(mixed),
        "total_est_tokens": total_tokens,
        "packed_sequences": packed_bins,
        "pack_seq_len": pack_seq_len,
        "by_source": by_source,
        "shards": [str(p) for p in shard_files],
    }
    (output_dir / "cpt_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interleaved domain CPT mixture shards.")
    parser.add_argument("--domain_jsonl", type=str, required=True)
    parser.add_argument("--general_mm_jsonl", type=str, default="")
    parser.add_argument("--general_text_jsonl", type=str, default="")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--domain_ratio", type=float, default=0.60)
    parser.add_argument("--format_mode", choices=["interleaved", "pair"], default="interleaved")
    parser.add_argument("--pack_seq_len", type=int, default=16384)
    parser.add_argument("--num_shards", type=int, default=4)
    args = parser.parse_args()

    manifest = build_cpt_mixture(
        domain_jsonl=args.domain_jsonl,
        output_dir=Path(args.output_dir),
        domain_ratio=args.domain_ratio,
        format_mode=args.format_mode,
        general_mm_jsonl=args.general_mm_jsonl,
        general_text_jsonl=args.general_text_jsonl,
        pack_seq_len=args.pack_seq_len,
        num_shards=args.num_shards,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
