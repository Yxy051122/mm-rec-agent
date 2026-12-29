"""Verifiable List-wise Reranking Reward for Multimodal Search Agents (verl-compatible).

Computes:
    R = alpha * NDCG@K(pred, gt)
        + beta * ConstraintMatch(pred, constraints)
        - gamma * ToolCost(num_tool_calls)
        + delta * FormatReward(solution_str)

Supports 4-level ESCI relevance grades:
    Exact (E) = 3, Substitute (S) = 2, Complement (C) = 1, Irrelevant (I) = 0
"""

import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

ESCI_GAIN = {"E": 3.0, "S": 2.0, "C": 1.0, "I": 0.0}

RANK_TAG_RE = re.compile(r"<rank>\s*(.*?)\s*</rank>", re.DOTALL | re.IGNORECASE)
THINK_TAG_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


class RewardConfig:
    def __init__(
        self,
        alpha_ndcg: float = 0.70,
        beta_constraint: float = 0.20,
        gamma_tool_cost: float = 0.03,
        delta_format: float = 0.10,
        ndcg_k: int = 10,
        max_free_tool_calls: int = 2,
        max_tool_calls: int = 6,
        strict_top_k_constraints: int = 3,
    ) -> None:
        self.alpha_ndcg = alpha_ndcg
        self.beta_constraint = beta_constraint
        self.gamma_tool_cost = gamma_tool_cost
        self.delta_format = delta_format
        self.ndcg_k = ndcg_k
        self.max_free_tool_calls = max_free_tool_calls
        self.max_tool_calls = max_tool_calls
        self.strict_top_k_constraints = strict_top_k_constraints


def parse_ranked_ids(solution_str: str) -> Tuple[Optional[List[str]], bool]:
    """Extract ordered item IDs from `<rank>...</rank>`."""
    matches = RANK_TAG_RE.findall(solution_str)
    if not matches:
        return None, False

    raw = matches[-1].strip()
    # Try JSON array first: ["B001", "B002", ...] or [0, 1, 2]
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            ids = [str(x).strip() for x in parsed if str(x).strip()]
            return ids, len(ids) > 0
    except json.JSONDecodeError:
        pass

    # Fallback: comma / newline separated IDs
    tokens = [tok.strip(" []'\"") for tok in re.split(r"[,\n]+", raw) if tok.strip(" []'\"")]
    if tokens:
        return tokens, True
    return None, False


def compute_ndcg(
    predicted_ids: Sequence[str],
    relevance_map: Dict[str, float],
    k: int = 10,
) -> float:
    """Compute NDCG@K with exponential gain (2^rel - 1) / log2(rank + 1)."""
    if not relevance_map or not predicted_ids:
        return 0.0

    # Deduplicate while preserving order; ignore hallucinated IDs
    seen = set()
    valid_preds: List[str] = []
    for item_id in predicted_ids:
        if item_id in relevance_map and item_id not in seen:
            seen.add(item_id)
            valid_preds.append(item_id)

    def dcg(rels: Sequence[float]) -> float:
        return sum(((2.0 ** rel) - 1.0) / math.log2(idx + 2.0) for idx, rel in enumerate(rels[:k]))

    pred_rels = [float(relevance_map[i]) for i in valid_preds[:k]]
    ideal_rels = sorted((float(v) for v in relevance_map.values()), reverse=True)[:k]

    idcg = dcg(ideal_rels)
    if idcg <= 0.0:
        return 0.0
    return dcg(pred_rels) / idcg


def compute_constraint_match(
    predicted_ids: Sequence[str],
    item_metadata: Dict[str, Dict[str, Any]],
    constraints: Optional[Dict[str, Any]],
    top_k: int = 3,
) -> float:
    """Evaluate whether top-K ranked items satisfy structured hard constraints.

    Supported constraint keys:
      - max_price (float), min_price (float)
      - required_attrs (dict[str, str], case-insensitive substring match)
      - excluded_brands (list[str])
    """
    if not constraints:
        return 1.0
    if not predicted_ids:
        return 0.0

    top_items = [item_metadata[i] for i in predicted_ids[:top_k] if i in item_metadata]
    if not top_items:
        return 0.0

    item_scores: List[float] = []
    for item in top_items:
        checks: List[bool] = []
        price = item.get("price")
        if "max_price" in constraints and price is not None:
            checks.append(float(price) <= float(constraints["max_price"]))
        if "min_price" in constraints and price is not None:
            checks.append(float(price) >= float(constraints["min_price"]))

        attrs = {str(k).lower(): str(v).lower() for k, v in (item.get("attrs") or {}).items()}
        for req_k, req_v in (constraints.get("required_attrs") or {}).items():
            actual = attrs.get(str(req_k).lower(), "")
            checks.append(str(req_v).lower() in actual)

        excluded = {b.lower() for b in (constraints.get("excluded_brands") or [])}
        if excluded:
            brand = str(item.get("brand", "")).lower()
            checks.append(brand not in excluded)

        item_scores.append(sum(checks) / len(checks) if checks else 1.0)

    return sum(item_scores) / len(item_scores)


def compute_format_reward(
    solution_str: str,
    predicted_ids: Optional[List[str]],
    candidate_ids: Sequence[str],
) -> float:
    """Check structured output compliance and candidate set coverage."""
    has_think = bool(THINK_TAG_RE.search(solution_str))
    if not predicted_ids:
        return -0.5

    cand_set = set(candidate_ids)
    valid_unique = [i for i in dict.fromkeys(predicted_ids) if i in cand_set]
    hallucinated = sum(1 for i in predicted_ids if i not in cand_set)
    duplicates = len(predicted_ids) - len(set(predicted_ids))

    coverage = len(valid_unique) / max(1, len(cand_set))
    penalty = 0.25 * hallucinated + 0.15 * duplicates
    score = (0.3 if has_think else 0.0) + 0.7 * coverage - penalty
    return max(-0.5, min(1.0, score))


def compute_tool_cost(
    num_tool_calls: int,
    cfg: RewardConfig,
) -> float:
    """Encourage purposeful visual/review inspection while penalizing spam calls."""
    if num_tool_calls <= cfg.max_free_tool_calls:
        return 0.0
    excess = num_tool_calls - cfg.max_free_tool_calls
    cost = cfg.gamma_tool_cost * excess
    if num_tool_calls > cfg.max_tool_calls:
        cost += 0.20 * (num_tool_calls - cfg.max_tool_calls)
    return cost


def compute_score_detailed(
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Optional[Dict[str, Any]] = None,
    cfg: Optional[RewardConfig] = None,
) -> Dict[str, float]:
    """Compute scalar total reward plus granular diagnostic metrics for logging."""
    cfg = cfg or RewardConfig()
    extra_info = extra_info or {}

    relevance_map: Dict[str, float] = {
        str(k): (ESCI_GAIN[v] if isinstance(v, str) and v in ESCI_GAIN else float(v))
        for k, v in ground_truth["relevance_map"].items()
    }
    candidate_ids = [str(i) for i in ground_truth.get("candidate_ids", list(relevance_map.keys()))]
    item_metadata = ground_truth.get("item_metadata", {})
    constraints = ground_truth.get("constraints")

    predicted_ids, parsed_ok = parse_ranked_ids(solution_str)
    num_tool_calls = int(extra_info.get("num_tool_calls", len(TOOL_CALL_RE.findall(solution_str))))

    ndcg = compute_ndcg(predicted_ids or [], relevance_map, k=cfg.ndcg_k)
    constraint_score = compute_constraint_match(
        predicted_ids or [],
        item_metadata=item_metadata,
        constraints=constraints,
        top_k=cfg.strict_top_k_constraints,
    )
    fmt_score = compute_format_reward(solution_str, predicted_ids, candidate_ids)
    tool_penalty = compute_tool_cost(num_tool_calls, cfg)

    total = (
        cfg.alpha_ndcg * ndcg
        + cfg.beta_constraint * constraint_score
        + cfg.delta_format * fmt_score
        - tool_penalty
    )
    return {
        "score": float(total),
        "ndcg": float(ndcg),
        "constraint_match": float(constraint_score),
        "format_score": float(fmt_score),
        "tool_penalty": float(tool_penalty),
        "num_tool_calls": float(num_tool_calls),
        "parsed_ok": 1.0 if parsed_ok else 0.0,
    }


def compute_score(
    data_source: Any,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> float:
    """Entry point matching `verl` custom_reward_function.name=compute_score."""
    if isinstance(ground_truth, str):
        ground_truth = json.loads(ground_truth)
    result = compute_score_detailed(
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
    )
    return result["score"]
