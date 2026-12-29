"""Unified Difficulty-Bucketed Reranking Evaluator.

Computes:
  - NDCG@5, NDCG@10
  - MRR (first Exact match rank)
  - Top-1 Exact Hit Rate
  - Constraint Pass Rate
  - Avg Tool Calls & Format Valid Rate

Reports metrics overall AND broken down by `difficulty` (`simple` vs `hard_visual_multi_constraint`)
to quantify 30B-A3B vs 235B-A22B scaling gains on hard visual/multi-constraint queries.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.listwise_reward import (  # noqa: E402
    ESCI_GAIN,
    compute_constraint_match,
    compute_ndcg,
    parse_ranked_ids,
)


def compute_mrr_exact(predicted_ids: List[str], relevance_map: Dict[str, float]) -> float:
    for rank, item_id in enumerate(predicted_ids, start=1):
        if relevance_map.get(item_id, 0.0) >= 3.0:
            return 1.0 / rank
    return 0.0


def evaluate_predictions(
    test_rows: List[Dict[str, Any]],
    pred_by_qid: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    buckets: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    for row in test_rows:
        qid = str(row["query_id"])
        diff = str(row.get("difficulty", "overall"))
        gt = row["ground_truth"]
        rel_map = {
            str(k): (ESCI_GAIN[v] if isinstance(v, str) and v in ESCI_GAIN else float(v))
            for k, v in gt["relevance_map"].items()
        }

        pred_entry = pred_by_qid.get(qid, {})
        solution_str = str(pred_entry.get("solution_str", ""))
        num_tools = float(pred_entry.get("num_tool_calls", 0))
        pred_ids, ok = parse_ranked_ids(solution_str)
        pred_ids = pred_ids or []

        top1_exact = 1.0 if (pred_ids and rel_map.get(pred_ids[0], 0.0) >= 3.0) else 0.0
        metrics = {
            "ndcg@5": compute_ndcg(pred_ids, rel_map, k=5),
            "ndcg@10": compute_ndcg(pred_ids, rel_map, k=10),
            "mrr": compute_mrr_exact(pred_ids, rel_map),
            "top1_exact": top1_exact,
            "constraint_pass": compute_constraint_match(
                pred_ids,
                item_metadata=gt.get("item_metadata", {}),
                constraints=gt.get("constraints"),
                top_k=3,
            ),
            "format_valid": 1.0 if ok else 0.0,
            "avg_tools": num_tools,
        }
        buckets["overall"].append(metrics)
        buckets[diff].append(metrics)

    summary: Dict[str, Dict[str, float]] = {}
    for bucket_name, items in buckets.items():
        n = max(1, len(items))
        keys = items[0].keys()
        summary[bucket_name] = {k: round(sum(x[k] for x in items) / n, 4) for k in keys}
        summary[bucket_name]["count"] = len(items)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multimodal list-wise reranking predictions.")
    parser.add_argument("--test_file", type=str, required=True)
    parser.add_argument("--pred_file", type=str, required=True)
    parser.add_argument("--output_json", type=str, default="")
    args = parser.parse_args()

    test_rows = [json.loads(line) for line in Path(args.test_file).open("r", encoding="utf-8") if line.strip()]
    pred_rows = [json.loads(line) for line in Path(args.pred_file).open("r", encoding="utf-8") if line.strip()]
    pred_by_qid = {str(r["query_id"]): r for r in pred_rows}

    summary = evaluate_predictions(test_rows, pred_by_qid)
    print(json.dumps(summary, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
