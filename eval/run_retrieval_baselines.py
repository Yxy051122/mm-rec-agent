"""Run Classical & Dual-Encoder Search Baselines (v0.1-baselines):
  1. Lexical BM25-like token overlap (always available sanity floor)
  2. BGE-Reranker-v2-M3 (Text Cross-Encoder baseline, GPU)
  3. SigLIP-SO400M (Multimodal Vision-Language Dual-Encoder baseline, GPU)

Writes prediction JSONLs + unified difficulty-bucketed metrics to `--output_dir`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.path_utils import resolve_image_path  # noqa: E402
from eval.eval_rerank import evaluate_predictions  # noqa: E402


def _extract_query_and_titles(row: Dict[str, Any]) -> Tuple[str, Dict[str, str]]:
    user_text = row["prompt"][1]["content"]
    lines = user_text.splitlines()
    query = lines[0].replace("User Query:", "").strip()
    titles: Dict[str, str] = {}
    for ln in lines[2:]:
        m = re.search(r"ID=(\S+)\s*\|\s*Title=(.*?)\s*\|\s*Image=", ln)
        if m:
            titles[m.group(1)] = m.group(2).strip()
    return query, titles


def run_lexical_baseline(test_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    preds: Dict[str, Dict[str, Any]] = {}
    for row in test_rows:
        query, titles = _extract_query_and_titles(row)
        q_toks = set(re.findall(r"\w+", query.lower()))
        scored = []
        for iid in row["ground_truth"]["candidate_ids"]:
            t_toks = set(re.findall(r"\w+", titles.get(iid, "").lower()))
            overlap = len(q_toks & t_toks) / max(1, len(q_toks))
            scored.append((overlap, iid))
        scored.sort(key=lambda x: x[0], reverse=True)
        ranked = [iid for _, iid in scored]
        preds[row["query_id"]] = {
            "query_id": row["query_id"],
            "solution_str": f"<think>Lexical overlap baseline.</think><rank>{json.dumps(ranked)}</rank>",
            "num_tool_calls": 0,
        }
    return preds


def run_bge_reranker(
    test_rows: List[Dict[str, Any]],
    model_name: str = "BAAI/bge-reranker-v2-m3",
    batch_size: int = 64,
) -> Dict[str, Dict[str, Any]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device).eval()

    preds: Dict[str, Dict[str, Any]] = {}
    with torch.no_grad():
        for row in test_rows:
            query, titles = _extract_query_and_titles(row)
            cids = row["ground_truth"]["candidate_ids"]
            pairs = [[query, titles.get(cid, "")] for cid in cids]
            scores: List[float] = []
            for start in range(0, len(pairs), batch_size):
                enc = tokenizer(
                    pairs[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                logits = model(**enc).logits.view(-1).float().cpu().tolist()
                scores.extend(logits)
            ranked = [cid for _, cid in sorted(zip(scores, cids), key=lambda x: x[0], reverse=True)]
            preds[row["query_id"]] = {
                "query_id": row["query_id"],
                "solution_str": f"<think>{model_name}</think><rank>{json.dumps(ranked)}</rank>",
                "num_tool_calls": 0,
            }
    return preds


def run_siglip_dual_encoder(
    test_rows: List[Dict[str, Any]],
    model_name: str = "google/siglip-so400m-patch14-384",
    data_root: Path | None = None,
) -> Dict[str, Dict[str, Any]]:
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device).eval()

    preds: Dict[str, Dict[str, Any]] = {}
    with torch.no_grad():
        for row in test_rows:
            query, _ = _extract_query_and_titles(row)
            cids = row["ground_truth"]["candidate_ids"]
            meta = row["ground_truth"]["item_metadata"]
            imgs = [Image.open(resolve_image_path(meta[cid]["thumb_path"], data_root)).convert("RGB") for cid in cids]
            inputs = processor(text=[query], images=imgs, padding="max_length", return_tensors="pt").to(device)
            outputs = model(**inputs)
            logits = outputs.logits_per_text[0].float().cpu().tolist()
            ranked = [cid for _, cid in sorted(zip(logits, cids), key=lambda x: x[0], reverse=True)]
            preds[row["query_id"]] = {
                "query_id": row["query_id"],
                "solution_str": f"<think>{model_name}</think><rank>{json.dumps(ranked)}</rank>",
                "num_tool_calls": 0,
            }
    return preds


def _save_result(name: str, summary: Dict[str, Any], preds: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / f"{name}_preds.jsonl").open("w", encoding="utf-8") as f:
        for rec in preds.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{name}] overall={summary['overall']} | hard={summary.get('hard_visual_multi_constraint', {})}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval & text reranker baselines.")
    parser.add_argument("--test_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="results/baselines")
    parser.add_argument("--models", nargs="+", default=["lexical", "bge", "siglip"], choices=["lexical", "bge", "siglip"])
    args = parser.parse_args()

    test_rows = [json.loads(line) for line in Path(args.test_file).open("r", encoding="utf-8") if line.strip()]
    out_dir = Path(args.output_dir)

    if "lexical" in args.models:
        preds = run_lexical_baseline(test_rows)
        _save_result("lexical_overlap", evaluate_predictions(test_rows, preds), preds, out_dir)
    if "bge" in args.models:
        preds = run_bge_reranker(test_rows)
        _save_result("bge_reranker_v2_m3", evaluate_predictions(test_rows, preds), preds, out_dir)
    if "siglip" in args.models:
        preds = run_siglip_dual_encoder(test_rows, data_root=Path(args.test_file).parent)
        _save_result("siglip_so400m", evaluate_predictions(test_rows, preds), preds, out_dir)


if __name__ == "__main__":
    main()
