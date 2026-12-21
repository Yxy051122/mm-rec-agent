"""Cross-Modal Retrieval Evaluator (Stage 2).

Computes Recall@1, Recall@5, Recall@10 and MRR@10 over ESCI Exact matches (rel >= 3)
and hard-negative Substitute/Complement discrimination.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.listwise_reward import ESCI_GAIN, parse_ranked_ids  # noqa: E402


def evaluate_retrieval(
    test_rows: List[Dict[str, Any]],
    pred_by_qid: Dict[str, Dict[str, Any]],
    ks: tuple[int, ...] = (1, 5, 10),
) -> Dict[str, float]:
    totals: Dict[str, float] = {f"recall@{k}": 0.0 for k in ks}
    totals["mrr@10"] = 0.0
    totals["hard_neg_sep"] = 0.0
    n = 0

    for row in test_rows:
        qid = str(row["query_id"])
        gt = row["ground_truth"]
        rel_map = {
            str(k): (ESCI_GAIN[v] if isinstance(v, str) and v in ESCI_GAIN else float(v))
            for k, v in gt["relevance_map"].items()
        }
        positives = {iid for iid, rel in rel_map.items() if rel >= 3.0}
        hard_negs = {iid for iid, rel in rel_map.items() if 1.0 <= rel <= 2.0}
        if not positives:
            continue

        sol = str(pred_by_qid.get(qid, {}).get("solution_str", ""))
        pred_ids, _ = parse_ranked_ids(sol)
        pred_ids = pred_ids or []
        n += 1

        for k in ks:
            hits = len(positives.intersection(pred_ids[:k]))
            totals[f"recall@{k}"] += hits / len(positives)

        rr = 0.0
        for idx, iid in enumerate(pred_ids[:10], start=1):
            if iid in positives:
                rr = 1.0 / idx
                break
        totals["mrr@10"] += rr

        # Pairwise separation: fraction of (Exact, Substitute/Complement) pairs ranked correctly
        if hard_negs:
            rank_pos = {iid: i for i, iid in enumerate(pred_ids)}
            pairs, wins = 0, 0
            for p in positives:
                for hn in hard_negs:
                    pairs += 1
                    if rank_pos.get(p, 999) < rank_pos.get(hn, 999):
                        wins += 1
            totals["hard_neg_sep"] += wins / max(1, pairs)
        else:
            totals["hard_neg_sep"] += 1.0

    denom = max(1, n)
    out = {k: round(v / denom, 4) for k, v in totals.items()}
    out["count"] = n
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cross-modal retrieval metrics.")
    parser.add_argument("--test_file", type=str, required=True)
    parser.add_argument("--pred_file", type=str, required=True)
    parser.add_argument("--output_json", type=str, default="")
    args = parser.parse_args()

    test_rows = [json.loads(line) for line in Path(args.test_file).open("r", encoding="utf-8") if line.strip()]
    pred_rows = [json.loads(line) for line in Path(args.pred_file).open("r", encoding="utf-8") if line.strip()]
    summary = evaluate_retrieval(test_rows, {str(r["query_id"]): r for r in pred_rows})
    print(json.dumps(summary, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
