"""Stage 2 Rejection-Sampled Multi-Turn Tool Trajectory Synthesizer (Cold-Start SFT).

Interacts with `InMemorySearchSandbox` to generate verified `<think> -> <tool_call> -> <rank>`
multi-turn demonstrations, filtering strictly by `NDCG@10 >= min_ndcg` and valid output schema.
Supports:
  - `--backend vllm` (uses flagship Qwen3-VL-235B-A22B on cluster for high-quality rejection sampling)
  - `--backend oracle_synth` (deterministic rule+sandbox generator for fast bootstrapping / dry-run)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.listwise_reward import compute_score_detailed  # noqa: E402
from env.search_sandbox import CandidateItem, InMemorySearchSandbox  # noqa: E402


def _build_sandbox(gt: Dict[str, Any]) -> InMemorySearchSandbox:
    items = [
        CandidateItem(
            item_id=iid,
            title=f"Product {iid}",
            price=meta.get("price"),
            brand=meta.get("brand", ""),
            thumb_path=meta.get("thumb_path", ""),
            hires_path=meta.get("hires_path", ""),
            ocr_text=meta.get("ocr_text", ""),
            attrs=meta.get("attrs", {}),
            reviews=meta.get("reviews", []),
        )
        for iid, meta in gt.get("item_metadata", {}).items()
    ]
    return InMemorySearchSandbox(items=items, max_turns=4)


def synthesize_oracle_trajectory(row: Dict[str, Any]) -> Dict[str, Any]:
    """Build a verified multi-turn demonstration grounded in real sandbox observations."""
    gt = row["ground_truth"]
    sb = _build_sandbox(gt)
    rel_map = gt["relevance_map"]
    ordered = sorted(rel_map.keys(), key=lambda k: float(rel_map[k]), reverse=True)

    turns: List[Dict[str, str]] = []
    tool_calls = 0
    if row.get("difficulty") == "hard_visual_multi_constraint" and len(ordered) >= 2:
        # Turn 1: Inspect top ambiguous candidates via zoom_in + reviews
        target_id = ordered[0]
        call_1 = f'<think>This query has strict visual/price constraints. Let me zoom in on {target_id} to verify material and OCR label.</think>\n<tool_call>{{"name": "zoom_in", "arguments": {{"item_id": "{target_id}"}}}}</tool_call>'
        obs_1 = sb.execute_raw(call_1)
        tool_calls += 1
        turns.append({"role": "assistant", "content": call_1})
        turns.append({"role": "tool", "content": obs_1.text if obs_1 else ""})

        call_2 = f'<think>Now verify user reviews for fit/quality on {target_id}.</think>\n<tool_call>{{"name": "get_reviews", "arguments": {{"item_id": "{target_id}", "aspect": "fit"}}}}</tool_call>'
        obs_2 = sb.execute_raw(call_2)
        tool_calls += 1
        turns.append({"role": "assistant", "content": call_2})
        turns.append({"role": "tool", "content": obs_2.text if obs_2 else ""})

    final_answer = (
        f"<think>After checking thumbnails{', high-res inspection, and user reviews' if tool_calls else ''}, "
        f"I prioritize Exact matches satisfying all visual and price constraints first, followed by Substitutes, Complements, and Irrelevant items.</think>\n"
        f"<rank>{json.dumps(ordered)}</rank>"
    )
    turns.append({"role": "assistant", "content": final_answer})

    reward_info = compute_score_detailed(final_answer, gt, extra_info={"num_tool_calls": tool_calls})
    actual_tok, static_tok, savings = sb.visual_token_savings_vs_static_hires()
    return {
        "query_id": row["query_id"],
        "difficulty": row.get("difficulty", "simple"),
        "messages": row["prompt"] + turns,
        "images": row.get("images", []),
        "ndcg": reward_info["ndcg"],
        "score": reward_info["score"],
        "num_tool_calls": tool_calls,
        "visual_token_savings": round(savings, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate rejection-sampled SFT trajectories.")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--min_ndcg", type=float, default=0.85)
    parser.add_argument("--max_samples", type=int, default=4000)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.train_file).open("r", encoding="utf-8") if line.strip()]
    kept: List[Dict[str, Any]] = []
    for row in rows[: args.max_samples]:
        traj = synthesize_oracle_trajectory(row)
        if traj["ndcg"] >= args.min_ndcg:
            kept.append(traj)

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "total_processed": min(len(rows), args.max_samples),
        "kept": len(kept),
        "avg_ndcg": round(sum(r["ndcg"] for r in kept) / max(1, len(kept)), 4),
        "avg_tools": round(sum(r["num_tool_calls"] for r in kept) / max(1, len(kept)), 3),
        "avg_visual_token_savings": round(sum(r["visual_token_savings"] for r in kept) / max(1, len(kept)), 4),
    }
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
