"""Multi-turn tool rollout against `InMemorySearchSandbox`, scored with `listwise_reward.py`.

  - Tool observations are marked non-trainable, so only model-generated turns would carry loss.
  - `zoom_in` adds the 672px image to the conversation only when the model asks for it.
  - `compute_dapo_group_advantages` drops groups whose rollouts all score the same.

This is a standalone rollout and check. The verl scripts in `configs/rl/` train on single-turn rankings and do not
call this loop yet.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.listwise_reward import compute_score_detailed, parse_ranked_ids  # noqa: E402
from env.search_sandbox import CandidateItem, InMemorySearchSandbox  # noqa: E402


@dataclass
class TurnSegment:
    role: str
    text: str
    trainable: bool
    injected_image: Optional[str] = None


@dataclass
class RolloutTrajectory:
    query_id: str
    segments: List[TurnSegment] = field(default_factory=list)
    final_solution: str = ""
    reward_info: Dict[str, float] = field(default_factory=dict)
    num_tool_calls: int = 0
    visual_tokens_used: int = 0
    static_hires_tokens: int = 0
    visual_token_savings: float = 0.0


def build_sandbox_from_gt(gt: Dict[str, Any], max_turns: int = 6) -> InMemorySearchSandbox:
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
    return InMemorySearchSandbox(items=items, max_turns=max_turns)


def run_multi_turn_episode(
    episode: Dict[str, Any],
    generate_fn: Callable[[List[Dict[str, Any]], List[str]], str],
    max_turns: int = 6,
) -> RolloutTrajectory:
    """Execute one multi-turn VLM rollout against the sub-5ms InMemorySearchSandbox."""
    gt = episode["ground_truth"]
    sb = build_sandbox_from_gt(gt, max_turns=max_turns)
    messages: List[Dict[str, Any]] = [dict(m) for m in episode["prompt"]]
    images: List[str] = list(episode.get("images", []))

    traj = RolloutTrajectory(query_id=str(episode["query_id"]))
    last_text = ""

    for _ in range(max_turns + 1):
        gen = generate_fn(messages, images)
        last_text = gen
        traj.segments.append(TurnSegment(role="assistant", text=gen, trainable=True))
        messages.append({"role": "assistant", "content": gen})

        # Stop if model produced final <rank>...</rank>
        ranked_ids, parsed_ok = parse_ranked_ids(gen)
        if parsed_ok and ranked_ids:
            break

        obs = sb.execute_raw(gen)
        if obs is None:
            # Neither tool call nor final rank -> prompt once to emit final rank
            nudge = "Please output your final ranked list inside <rank>[\"id1\", ...]</rank>."
            traj.segments.append(TurnSegment(role="tool", text=nudge, trainable=False))
            messages.append({"role": "user", "content": nudge})
            continue

        tool_msg = f"<tool_response>{obs.text}</tool_response>"
        if obs.image_path:
            images.append(obs.image_path)
            tool_msg += " <image>"
        traj.segments.append(
            TurnSegment(role="tool", text=tool_msg, trainable=False, injected_image=obs.image_path)
        )
        messages.append({"role": "user", "content": tool_msg})

    actual_tok, static_tok, savings = sb.visual_token_savings_vs_static_hires()
    traj.final_solution = last_text
    traj.num_tool_calls = sb.turn_count
    traj.visual_tokens_used = actual_tok
    traj.static_hires_tokens = static_tok
    traj.visual_token_savings = round(savings, 4)
    traj.reward_info = compute_score_detailed(
        last_text,
        gt,
        extra_info={"num_tool_calls": sb.turn_count},
    )
    return traj


def compute_dapo_group_advantages(
    group_rewards: List[float],
    min_std: float = 1e-4,
) -> tuple[List[float], bool]:
    """DAPO Dynamic Sampling + Group-Relative Advantage Normalization.

    Returns (advantages, keep_group). Groups with ~0 reward variance carry zero gradient
    signal and are filtered out under DAPO Dynamic Sampling.
    """
    if len(group_rewards) < 2:
        return [0.0 for _ in group_rewards], False
    mean_r = statistics.mean(group_rewards)
    std_r = statistics.pstdev(group_rewards)
    if std_r < min_std:
        return [0.0 for _ in group_rewards], False
    return [(r - mean_r) / (std_r + 1e-8) for r in group_rewards], True


def run_rollout_check(
    test_rows: List[Dict[str, Any]],
    output_dir: Path,
    algo: str = "dapo",
    model_tag: str = "qwen3_vl_30b_a3b",
) -> Dict[str, Any]:
    """Zero-GPU check of one scripted multi-turn rollout and the DAPO group filter."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ep0 = test_rows[0]
    gt0 = ep0["ground_truth"]
    oracle_order = sorted(gt0["relevance_map"].keys(), key=lambda k: gt0["relevance_map"][k], reverse=True)

    turn_idx = {"i": 0}

    def mock_generate(messages: List[Dict[str, Any]], images: List[str]) -> str:
        i = turn_idx["i"]
        turn_idx["i"] += 1
        if i == 0:
            return f'<think>Inspecting top candidate {oracle_order[0]}.</think><tool_call>{{"name": "zoom_in", "arguments": {{"item_id": "{oracle_order[0]}"}}}}</tool_call>'
        return f"<think>Verified high-res details.</think><rank>{json.dumps(oracle_order)}</rank>"

    traj = run_multi_turn_episode(ep0, mock_generate, max_turns=4)
    advs, keep = compute_dapo_group_advantages([0.92, 0.85, 0.71, 0.96, 0.64, 0.88, 0.79, 0.91])
    _, keep_flat = compute_dapo_group_advantages([0.8, 0.8, 0.8, 0.8])
    assert keep and not keep_flat, "DAPO dynamic sampling filter sanity check failed"

    summary = {
        "model": model_tag,
        "algo": algo,
        "backend": "dry_run",
        "sample_rollout_ndcg": traj.reward_info["ndcg"],
        "sample_rollout_visual_token_savings": traj.visual_token_savings,
        "sample_trainable_segments": sum(1 for s in traj.segments if s.trainable),
        "sample_masked_tool_segments": sum(1 for s in traj.segments if not s.trainable),
        "dapo_adv_check_len": len(advs),
    }
    (output_dir / f"{model_tag}_{algo}_rollout_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn agentic RL loop & telemetry runner.")
    parser.add_argument("--test_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--algo", choices=["dapo", "grpo"], default="dapo")
    parser.add_argument("--model_tag", type=str, default="qwen3_vl_30b_a3b")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.test_file).open("r", encoding="utf-8") if line.strip()]
    if args.dry_run:
        res = run_rollout_check(rows, Path(args.output_dir), algo=args.algo, model_tag=args.model_tag)
        print(json.dumps({"algo": res["algo"], "sample_ndcg": res["sample_rollout_ndcg"], "savings": res["sample_rollout_visual_token_savings"]}, indent=2))
    else:
        raise SystemExit("Only the --dry-run check is runnable from the command line.")


if __name__ == "__main__":
    main()
