"""Sub-5ms In-Memory Multimodal Search Tool Sandbox for Agentic RL Rollouts.

Tools exposed to the VLM ranking agent:
  1. zoom_in(item_id)                 -> Returns high-res image reference (672/1024px) + OCR text
  2. get_reviews(item_id, aspect="")  -> Returns aspect-filtered user review snippets
  3. get_attrs(item_id)               -> Returns full structured catalog attributes & price
  4. filter_by_attr(key, op, value)   -> Filters candidate IDs in-memory (price/color/size/etc.)

Tracks dynamic visual token budgets so we can quantitatively compare:
  Static Global Hi-Res  vs.  Thumbnail (224px) + Selective zoom_in (672px/1024px).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

# Approximate Qwen-VL dynamic resolution visual token budgets (28x28 patch merge)
VISUAL_TOKENS_BY_RES = {
    224: 64,
    336: 144,
    672: 576,
    1024: 1369,
}


@dataclass
class CandidateItem:
    item_id: str
    title: str
    price: Optional[float] = None
    brand: str = ""
    thumb_path: str = ""
    hires_path: str = ""
    ocr_text: str = ""
    attrs: Dict[str, Any] = field(default_factory=dict)
    reviews: List[str] = field(default_factory=list)


@dataclass
class ToolObservation:
    ok: bool
    tool_name: str
    text: str
    image_path: Optional[str] = None
    added_visual_tokens: int = 0


class InMemorySearchSandbox:
    """Zero-network, thread-safe episode sandbox for multi-turn VLM rollouts."""

    def __init__(
        self,
        items: List[CandidateItem],
        max_turns: int = 6,
        thumb_res: int = 224,
        hires_res: int = 672,
    ) -> None:
        self.items: Dict[str, CandidateItem] = {it.item_id: it for it in items}
        self.max_turns = max_turns
        self.thumb_res = thumb_res
        self.hires_res = hires_res
        self.turn_count = 0
        self.zoomed_ids: set[str] = set()
        self.total_visual_tokens = len(items) * VISUAL_TOKENS_BY_RES.get(thumb_res, 64)
        self.history: List[Dict[str, Any]] = []

    def execute_raw(self, model_output: str) -> Optional[ToolObservation]:
        """Parse the first `<tool_call>{...}</tool_call>` block and execute it."""
        m = TOOL_CALL_RE.search(model_output)
        if not m:
            return None
        try:
            payload = json.loads(m.group(1))
        except json.JSONDecodeError as exc:
            return ToolObservation(ok=False, tool_name="parse_error", text=f"Invalid tool JSON: {exc}")

        name = str(payload.get("name", "")).strip()
        args = payload.get("arguments") or {}
        if not isinstance(args, dict):
            return ToolObservation(ok=False, tool_name=name, text="arguments must be a JSON object")
        return self.call(name, args)

    def call(self, name: str, args: Dict[str, Any]) -> ToolObservation:
        if self.turn_count >= self.max_turns:
            return ToolObservation(
                ok=False,
                tool_name=name,
                text=f"Max tool turns ({self.max_turns}) reached. Output final <rank>...</rank> now.",
            )

        self.turn_count += 1
        if name == "zoom_in":
            obs = self._zoom_in(str(args.get("item_id", "")))
        elif name == "get_reviews":
            obs = self._get_reviews(str(args.get("item_id", "")), str(args.get("aspect", "")))
        elif name == "get_attrs":
            obs = self._get_attrs(str(args.get("item_id", "")))
        elif name == "filter_by_attr":
            obs = self._filter_by_attr(
                key=str(args.get("key", "")),
                op=str(args.get("op", "eq")),
                value=args.get("value"),
            )
        else:
            obs = ToolObservation(
                ok=False,
                tool_name=name,
                text=f"Unknown tool '{name}'. Available: zoom_in, get_reviews, get_attrs, filter_by_attr.",
            )

        self.total_visual_tokens += obs.added_visual_tokens
        self.history.append({"turn": self.turn_count, "tool": name, "args": args, "ok": obs.ok})
        return obs

    def _zoom_in(self, item_id: str) -> ToolObservation:
        item = self.items.get(item_id)
        if not item:
            return ToolObservation(ok=False, tool_name="zoom_in", text=f"Item '{item_id}' not found.")

        added_tokens = 0 if item_id in self.zoomed_ids else VISUAL_TOKENS_BY_RES.get(self.hires_res, 576)
        self.zoomed_ids.add(item_id)
        ocr_note = f" | OCR: {item.ocr_text}" if item.ocr_text else ""
        return ToolObservation(
            ok=True,
            tool_name="zoom_in",
            text=f"[High-Res {self.hires_res}px loaded for {item_id}]{ocr_note}",
            image_path=item.hires_path or item.thumb_path,
            added_visual_tokens=added_tokens,
        )

    def _get_reviews(self, item_id: str, aspect: str = "") -> ToolObservation:
        item = self.items.get(item_id)
        if not item:
            return ToolObservation(ok=False, tool_name="get_reviews", text=f"Item '{item_id}' not found.")

        aspect_l = aspect.strip().lower()
        if aspect_l:
            matched = [r for r in item.reviews if aspect_l in r.lower()]
            selected = matched[:3] if matched else item.reviews[:2]
        else:
            selected = item.reviews[:3]

        body = " || ".join(selected) if selected else "No user reviews available."
        return ToolObservation(ok=True, tool_name="get_reviews", text=f"Reviews({item_id}): {body}")

    def _get_attrs(self, item_id: str) -> ToolObservation:
        item = self.items.get(item_id)
        if not item:
            return ToolObservation(ok=False, tool_name="get_attrs", text=f"Item '{item_id}' not found.")

        info = {"item_id": item.item_id, "brand": item.brand, "price": item.price, "attrs": item.attrs}
        return ToolObservation(ok=True, tool_name="get_attrs", text=json.dumps(info, ensure_ascii=False))

    def _filter_by_attr(self, key: str, op: str, value: Any) -> ToolObservation:
        matched: List[str] = []
        key_l = key.lower()
        for item_id, item in self.items.items():
            val = item.price if key_l == "price" else item.attrs.get(key) or item.attrs.get(key_l)
            if val is None:
                continue
            try:
                if op == "lte" and float(val) <= float(value):
                    matched.append(item_id)
                elif op == "gte" and float(val) >= float(value):
                    matched.append(item_id)
                elif op == "contains" and str(value).lower() in str(val).lower():
                    matched.append(item_id)
                elif op == "eq" and str(val).lower() == str(value).lower():
                    matched.append(item_id)
            except (TypeError, ValueError):
                continue
        return ToolObservation(
            ok=True,
            tool_name="filter_by_attr",
            text=json.dumps({"matched_ids": matched, "count": len(matched)}),
        )

    def visual_token_savings_vs_static_hires(self) -> Tuple[int, int, float]:
        """Return (actual_tokens, static_hires_tokens, savings_ratio)."""
        static_hires = len(self.items) * VISUAL_TOKENS_BY_RES.get(self.hires_res, 576)
        savings = 1.0 - (self.total_visual_tokens / max(1, static_hires))
        return self.total_visual_tokens, static_hires, savings
