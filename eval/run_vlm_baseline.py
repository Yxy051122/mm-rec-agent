"""Batch Multi-Turn Agentic VLM Evaluator for Qwen3-VL MoE (30B-A3B & 235B-A22B).

Runs either:
  - Offline vLLM multi-GPU engine (`--backend vllm`, tensor parallel TP=4/8 on 8xH100/H200/B200)
    with a real batched multi-turn `InMemorySearchSandbox` tool-execution loop (`get_attrs`,
    `get_reviews`, `filter_by_attr`, `zoom_in` high-res visual inspection).
  - Zero-GPU local mock (`--backend dry_run`) for CI/smoke verification.

Automatically logs summary metrics to Apple Bolt Web UI (`bolt.send_metrics`) when running inside Bolt.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.path_utils import resolve_image_path  # noqa: E402
from env.listwise_reward import parse_ranked_ids  # noqa: E402
from env.search_sandbox import (  # noqa: E402
    TOOL_CALL_RE,
    CandidateItem,
    InMemorySearchSandbox,
)
from eval.eval_rerank import evaluate_predictions  # noqa: E402


def _encode_image_b64(path: str) -> str:
    data = Path(path).read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def build_multimodal_messages(row: Dict[str, Any], data_root: Path | None = None) -> List[Dict[str, Any]]:
    """Build OpenAI/vLLM multi-image message payload replacing `<image>` placeholders."""
    sys_msg = row["prompt"][0]["content"]
    user_text = row["prompt"][1]["content"]
    images = row.get("images", [])

    parts = user_text.split("<image>")
    content: List[Dict[str, Any]] = []
    for idx, text_chunk in enumerate(parts):
        if text_chunk:
            content.append({"type": "text", "text": text_chunk})
        if idx < len(images):
            img_p = resolve_image_path(images[idx], data_root)
            if img_p.exists():
                content.append({"type": "image_url", "image_url": {"url": _encode_image_b64(str(img_p))}})

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": content},
    ]


def build_sandbox_from_row(row: Dict[str, Any], max_tool_budget: int = 24) -> InMemorySearchSandbox:
    """Instantiate an in-memory tool sandbox from an evaluation episode row."""
    gt = row.get("ground_truth", {})
    item_meta = gt.get("item_metadata", {}) or {}
    candidate_ids = [str(c) for c in gt.get("candidate_ids", list(item_meta.keys()))]

    items: List[CandidateItem] = []
    for cid in candidate_ids:
        meta = item_meta.get(cid, {}) or {}
        items.append(
            CandidateItem(
                item_id=cid,
                title=str(meta.get("title", "")),
                price=meta.get("price"),
                brand=str(meta.get("brand", "")),
                thumb_path=str(meta.get("thumb_path", "")),
                hires_path=str(meta.get("hires_path", "")),
                ocr_text=str(meta.get("ocr_text", "")),
                attrs=dict(meta.get("attrs", {}) or {}),
                reviews=list(meta.get("reviews", []) or []),
            )
        )
    return InMemorySearchSandbox(items=items, max_turns=max_tool_budget, thumb_res=336, hires_res=672)


def execute_turn_tool_calls(
    sandbox: InMemorySearchSandbox,
    assistant_text: str,
    data_root: Path | None = None,
    current_images: Optional[List[Any]] = None,
    max_images: int = 16,
    max_calls_per_turn: int = 10,
) -> Tuple[str, int]:
    """Execute all `<tool_call>{...}</tool_call>` blocks in an assistant turn.

    Returns `(formatted_tool_response_text, num_calls_executed)`.
    If `zoom_in` returns an image and `current_images` is provided with room under `max_images`,
    appends the high-res PIL Image to `current_images` and inserts Qwen3-VL vision placeholders.
    """
    matches = TOOL_CALL_RE.findall(assistant_text)
    if not matches:
        return "", 0

    responses: List[str] = []
    executed = 0
    for raw_json in matches[:max_calls_per_turn]:
        executed += 1
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            responses.append(f"[tool_error] Invalid tool JSON: {exc}")
            continue

        name = str(payload.get("name", "")).strip()
        args = payload.get("arguments") or {}
        if not isinstance(args, dict):
            responses.append(f"[tool_error] {name}: arguments must be a JSON object")
            continue

        obs = sandbox.call(name, args)
        obs_text = obs.text[:600]
        img_tag = ""
        if obs.ok and obs.image_path and current_images is not None and len(current_images) < max_images:
            rp = resolve_image_path(obs.image_path, data_root)
            if rp.exists():
                try:
                    from PIL import Image

                    with Image.open(rp) as im:
                        rgb = im.convert("RGB")
                        rgb.thumbnail((672, 672), Image.Resampling.LANCZOS)
                        current_images.append(rgb)
                    img_tag = " <|vision_start|><|image_pad|><|vision_end|>"
                except Exception:
                    pass
        responses.append(f"[{name}] {obs_text}{img_tag}")

    return "<tool_response>\n" + "\n".join(responses) + "\n</tool_response>", executed


def run_vllm_offline(
    model_name: str,
    test_rows: List[Dict[str, Any]],
    tp: int = 4,
    max_model_len: int = 16384,
    max_tokens: int = 1024,
    max_turns: int = 4,
    data_root: Path | None = None,
) -> Tuple[Dict[str, Dict[str, Any]], float]:
    import os
    import shutil
    import torch
    from PIL import Image

    # Single-node vLLM TP runs over intra-host NVLink/SHM; bypass external GCP nccl-shim
    # (config_checker_shim returns error 3 when NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE is unset).
    if not os.environ.get("IRISCTL_ROLE") and not os.environ.get("NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE"):
        os.environ.setdefault("NCCL_NET_PLUGIN", "none")
        os.environ.setdefault("NCCL_TUNER_PLUGIN", "none")
        os.environ.setdefault("NCCL_PROFILER_PLUGIN", "none")
        os.environ.setdefault("NCCL_ENV_PLUGIN", "none")
        os.environ.setdefault("NCCL_IB_DISABLE", "1")

    # Bolt CUDA runtime containers do not ship /usr/local/cuda/bin/nvcc; disable FlashInfer JIT paths
    # (e.g. trtllm_mnnvl_allreduce) so vLLM uses precompiled NCCL/CUDA kernels without ninja+nvcc builds.
    has_nvcc = bool(shutil.which("nvcc") or Path("/usr/local/cuda/bin/nvcc").exists())
    if not has_nvcc:
        os.environ["MM_DISABLE_FLASHINFER_JIT"] = "1"
        site_dir = str(ROOT / "scripts" / "bolt_site")
        cur_pp = os.environ.get("PYTHONPATH", "")
        if site_dir not in cur_pp.split(":"):
            os.environ["PYTHONPATH"] = f"{site_dir}:{cur_pp}" if cur_pp else site_dir
        os.environ.setdefault("VLLM_ALLREDUCE_USE_SYMM_MEM", "0")
        os.environ.setdefault("VLLM_USE_FLASHINFER_ALLREDUCE", "0")
        os.environ.setdefault("VLLM_FLASHINFER_ALLREDUCE_FUSION", "0")
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        os.environ.setdefault("VLLM_USE_FLASHINFER_MOE_FP16", "0")
        os.environ.setdefault("VLLM_USE_FLASHINFER_MOE_BF16", "0")
        os.environ.setdefault("VLLM_USE_FLASHINFER_MOE_FP8", "0")
        os.environ.setdefault("VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8", "0")
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")

    from vllm import LLM, SamplingParams

    max_images_per_prompt = 16
    llm_kwargs: Dict[str, Any] = dict(
        model=model_name,
        tensor_parallel_size=tp,
        max_model_len=max_model_len,
        limit_mm_per_prompt={"image": max_images_per_prompt},
        trust_remote_code=True,
        gpu_memory_utilization=0.88,
        disable_custom_all_reduce=True,
    )
    # Guard 235B BF16 (~470GB / 8 = ~59GB/GPU) against CUDA-graph OOM when placed on 80GB H100 nodes
    if torch.cuda.is_available() and "235b" in model_name.lower():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 100.0:
            llm_kwargs["enforce_eager"] = True
            llm_kwargs["max_model_len"] = min(max_model_len, 8192)
            llm_kwargs["gpu_memory_utilization"] = 0.92
            llm_kwargs["max_num_seqs"] = 16
            print(
                f"[run_vlm_baseline] Detected {vram_gb:.1f} GB/GPU for 235B; "
                f"enabling enforce_eager=True, max_model_len={llm_kwargs['max_model_len']}, max_num_seqs=16",
                flush=True,
            )

    if not has_nvcc:
        try:
            from vllm.engine.arg_utils import EngineArgs

            if "attention_config" in getattr(EngineArgs, "__dataclass_fields__", {}):
                chosen = None
                try:
                    from vllm.v1.attention.backends.registry import AttentionBackendEnum

                    for cand in ("TRITON_ATTN", "TRITON_ATTN_VLLM_V1"):
                        if cand in AttentionBackendEnum.__members__:
                            chosen = AttentionBackendEnum[cand]
                            break
                except Exception:
                    chosen = "TRITON_ATTN"
                if chosen is not None:
                    try:
                        from vllm.config import AttentionConfig

                        llm_kwargs["attention_config"] = AttentionConfig(backend=chosen)
                    except Exception:
                        llm_kwargs["attention_config"] = {"backend": str(chosen.name if hasattr(chosen, "name") else chosen)}
                    print(f"[run_vlm_baseline] Forcing non-JIT attention backend={chosen} (nvcc absent)", flush=True)
        except Exception as exc:
            print(f"[run_vlm_baseline] Note: attention_config probe skipped ({exc})", flush=True)

    llm = LLM(**llm_kwargs)
    sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    # Initialize per-episode multi-turn agent state (336px thumbnails + selective 672px zoom_in)
    states: List[Dict[str, Any]] = []
    for row in test_rows:
        imgs: List[Any] = []
        for raw_p in row.get("images", []):
            rp = resolve_image_path(raw_p, data_root)
            if rp.exists() and len(imgs) < max_images_per_prompt:
                with Image.open(rp) as im:
                    rgb = im.convert("RGB")
                    rgb.thumbnail((336, 336), Image.Resampling.LANCZOS)
                    imgs.append(rgb)
        text_prompt = (
            f"<|im_start|>system\n{row['prompt'][0]['content']}<|im_end|>\n"
            f"<|im_start|>user\n{row['prompt'][1]['content'].replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        states.append(
            {
                "row": row,
                "prompt": text_prompt,
                "images": imgs,
                "sandbox": build_sandbox_from_row(row),
                "transcript_parts": [],
                "total_tool_calls": 0,
                "done": False,
            }
        )

    t0 = time.perf_counter()
    for turn in range(max(1, max_turns)):
        active_indices = [i for i, st in enumerate(states) if not st["done"]]
        if not active_indices:
            break

        batch_inputs = [
            {"prompt": states[i]["prompt"], "multi_modal_data": {"image": states[i]["images"]}}
            for i in active_indices
        ]
        outputs = llm.generate(batch_inputs, sampling)

        finished_this_turn = 0
        tool_continuations = 0
        is_last_turn = turn >= max_turns - 1
        is_penultimate_turn = turn == max_turns - 2

        for idx, out in zip(active_indices, outputs):
            st = states[idx]
            text = out.outputs[0].text if out.outputs else ""
            st["transcript_parts"].append(text)
            st["prompt"] += f"{text}<|im_end|>\n"

            ranked, ok = parse_ranked_ids(text)
            if ok and ranked:
                st["done"] = True
                finished_this_turn += 1
                continue

            if is_last_turn:
                st["done"] = True
                continue

            tool_resp, n_calls = execute_turn_tool_calls(
                sandbox=st["sandbox"],
                assistant_text=text,
                data_root=data_root,
                current_images=st["images"],
                max_images=max_images_per_prompt,
            )
            if n_calls > 0:
                st["total_tool_calls"] += n_calls
                tool_continuations += 1
                follow_up = tool_resp
                if is_penultimate_turn:
                    follow_up += (
                        "\nTool budget reached. Do NOT emit any more <tool_call> blocks. "
                        "Output your final reasoning in <think>...</think> and your complete ordered "
                        "ranking of ALL candidate IDs in <rank>[\"id1\", \"id2\", ...]</rank>."
                    )
                st["prompt"] += f"<|im_start|>user\n{follow_up}<|im_end|>\n<|im_start|>assistant\n"
            else:
                st["prompt"] += (
                    "<|im_start|>user\nPlease now output your complete ordered ranking of ALL candidate IDs "
                    "inside <rank>[\"id1\", \"id2\", ...]</rank> with no further tool calls.<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )

        print(
            f"[run_vlm_baseline] turn={turn + 1}/{max_turns} active={len(active_indices)} "
            f"ranked={finished_this_turn} tool_continuations={tool_continuations}",
            flush=True,
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(test_rows))

    preds: Dict[str, Dict[str, Any]] = {}
    for st in states:
        row = st["row"]
        full_solution = "\n".join(st["transcript_parts"])
        preds[row["query_id"]] = {
            "query_id": row["query_id"],
            "solution_str": full_solution,
            "num_tool_calls": st["total_tool_calls"],
        }
    return preds, elapsed_ms


def run_dry_run(test_rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], float]:
    preds: Dict[str, Dict[str, Any]] = {}
    for row in test_rows:
        cids = list(row["ground_truth"]["candidate_ids"])
        preds[row["query_id"]] = {
            "query_id": row["query_id"],
            "solution_str": f"<think>Dry-run sanity pass.</think><rank>{json.dumps(cids)}</rank>",
            "num_tool_calls": 0,
        }
    return preds, 12.5


def maybe_log_bolt_metrics(tag: str, summary: Dict[str, Any], avg_latency_ms: float) -> None:
    try:
        import apple_bolt as bolt

        bolt.send_metrics(
            {
                f"{tag}/ndcg@5": summary["overall"]["ndcg@5"],
                f"{tag}/ndcg@10": summary["overall"]["ndcg@10"],
                f"{tag}/hard_ndcg@10": summary.get("hard_visual_multi_constraint", {}).get("ndcg@10", 0.0),
                f"{tag}/avg_latency_ms": avg_latency_ms,
            },
            iteration=0,
        )
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-VL MoE zero-shot / RL checkpoints.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--test_file", type=str, required=True)
    parser.add_argument("--backend", choices=["vllm", "dry_run"], default="vllm")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="results/baselines")
    args = parser.parse_args()

    test_rows = [json.loads(line) for line in Path(args.test_file).open("r", encoding="utf-8") if line.strip()]
    if args.backend == "dry_run":
        preds, avg_ms = run_dry_run(test_rows)
    else:
        preds, avg_ms = run_vllm_offline(
            args.model,
            test_rows,
            tp=args.tp,
            max_turns=args.max_turns,
            data_root=Path(args.test_file).parent,
        )

    summary = evaluate_predictions(test_rows, preds)
    summary["avg_latency_ms"] = round(avg_ms, 2)

    tag = args.model.replace("/", "_").lower()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{tag}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / f"{tag}_preds.jsonl").open("w", encoding="utf-8") as f:
        for rec in preds.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    maybe_log_bolt_metrics(tag, summary, avg_ms)
    print(json.dumps({tag: summary}, indent=2))


if __name__ == "__main__":
    main()
