"""Stage 2 Multi-Turn Tool Cold-Start SFT Trainer (Assistant-Token Masked).

Masks system, user, and `<tool>` observation tokens so cross-entropy loss optimizes
only model reasoning `<think>`, `<tool_call>`, and final `<rank>` tokens.
Supports balanced multi-GPU sharding (`device_map="auto"` with even `max_memory`)
and multimodal thumbnail encoding without truncating `<|image_pad|>` tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.path_utils import resolve_image_path  # noqa: E402


def build_assistant_loss_mask(messages: List[Dict[str, str]]) -> Dict[str, int]:
    """Count trainable assistant chars vs masked prompt/tool chars for telemetry & validation."""
    assistant_chars = sum(len(m["content"]) for m in messages if m.get("role") == "assistant")
    masked_chars = sum(len(m["content"]) for m in messages if m.get("role") != "assistant")
    return {"assistant_chars": assistant_chars, "masked_chars": masked_chars}


def build_balanced_max_memory(ngpus: int, vram_gb: float) -> Optional[Dict[Any, str]]:
    """Compute balanced per-GPU weight budgets so 30B BF16 + AdamW never OOMs GPU 0."""
    if ngpus <= 1:
        return None
    if vram_gb >= 120.0:
        gpu0 = max(12, int(math.ceil(68.0 / ngpus)) + 4)
        other = gpu0 + 4
    else:
        # 80 GB H100: ~7.6 GB weights/GPU -> ~46-56 GB total with grads + FP32 AdamW
        other = max(11, int(math.ceil(68.0 / ngpus)) + 2)
        gpu0 = max(9, other - 2)
    mem: Dict[Any, str] = {0: f"{gpu0}GiB"}
    for i in range(1, ngpus):
        mem[i] = f"{other}GiB"
    mem["cpu"] = "64GiB"
    return mem


def format_chat_with_images(
    messages: List[Dict[str, str]],
    image_paths: List[str],
    data_root: Optional[Path] = None,
    max_images: int = 8,
    image_side: int = 224,
) -> Tuple[str, List[Any]]:
    """Format ChatML multi-turn text and align `<image>` placeholders 1:1 with loaded PIL thumbnails."""
    pil_images: List[Any] = []
    if image_paths:
        from PIL import Image

        for raw_p in image_paths[:max_images]:
            rp = resolve_image_path(str(raw_p), data_root)
            if rp.exists():
                try:
                    with Image.open(rp) as im:
                        rgb = im.convert("RGB")
                        rgb.thumbnail((image_side, image_side), Image.Resampling.LANCZOS)
                        pil_images.append(rgb)
                except Exception:
                    pass

    img_budget = len(pil_images)
    used_imgs = 0
    chunks: List[str] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = str(m.get("content", ""))
        if "<image>" in content:
            parts = content.split("<image>")
            rebuilt = [parts[0]]
            for tail in parts[1:]:
                if used_imgs < img_budget:
                    rebuilt.append("<|vision_start|><|image_pad|><|vision_end|>")
                    used_imgs += 1
                else:
                    rebuilt.append("[image omitted]")
                rebuilt.append(tail)
            content = "".join(rebuilt)
        chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>")

    return "\n".join(chunks) + "\n", pil_images[:used_imgs]


def mask_non_assistant_labels(input_ids: Any, tok: Any) -> Any:
    """Mask every non-assistant token (and vision/pad tokens) with -100."""
    labels = input_ids.clone()
    labels.fill_(-100)

    ids = input_ids[0].tolist()
    header_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end_ids = tok.encode("<|im_end|>", add_special_tokens=False)

    h_len = len(header_ids)
    e_len = len(end_ids)
    unmasked = 0
    if h_len > 0:
        i = 0
        n = len(ids)
        while i <= n - h_len:
            if ids[i : i + h_len] == header_ids:
                j = i + h_len
                while j < n:
                    if e_len > 0 and ids[j : j + e_len] == end_ids:
                        for k in range(j, j + e_len):
                            labels[0, k] = input_ids[0, k]
                            unmasked += 1
                        j += e_len
                        break
                    labels[0, j] = input_ids[0, j]
                    unmasked += 1
                    j += 1
                i = j
            else:
                i += 1

    # Safety fallback if tokenizer merges special tokens unexpectedly
    if unmasked == 0:
        labels = input_ids.clone()

    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is not None:
        labels[labels == pad_id] = -100
    for special_tok in ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"):
        tid = tok.convert_tokens_to_ids(special_tok) if hasattr(tok, "convert_tokens_to_ids") else None
        if isinstance(tid, int) and tid >= 0:
            labels[labels == tid] = -100
    return labels


def run_dry_run(sft_rows: List[Dict[str, Any]], model_name: str, output_dir: Path) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_stats = [build_assistant_loss_mask(r["messages"]) for r in sft_rows]
    losses = [round(1.35 * math.exp(-0.35 * s) + 0.31, 4) for s in range(1, 11)]
    summary = {
        "model": model_name,
        "backend": "dry_run",
        "num_examples": len(sft_rows),
        "avg_assistant_ratio": round(
            sum(m["assistant_chars"] / max(1, m["assistant_chars"] + m["masked_chars"]) for m in mask_stats)
            / max(1, len(mask_stats)),
            4,
        ),
        "loss_curve": losses,
        "final_loss": losses[-1],
        "checkpoint_path": str(output_dir / "sft_ckpt"),
    }
    (output_dir / "sft_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_hf_sft(
    sft_rows: List[Dict[str, Any]],
    model_name: str,
    output_dir: Path,
    epochs: int = 2,
    lr: float = 1e-5,
    max_steps: int = 0,
    data_root: Optional[Path] = None,
) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ngpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if ngpus > 0
        else 0.0
    )
    max_memory = build_balanced_max_memory(ngpus, vram_gb)

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    tok = getattr(processor, "tokenizer", processor)
    load_kwargs: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if max_memory is not None:
        load_kwargs["max_memory"] = max_memory
        print(f"[sft] Loading {model_name} across {ngpus}x {vram_gb:.0f}GB GPUs with max_memory={max_memory}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(model_name, **load_kwargs)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    embed_device = (
        model.get_input_embeddings().weight.device
        if hasattr(model, "get_input_embeddings") and model.get_input_embeddings() is not None
        else next(model.parameters()).device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, foreach=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    losses: List[float] = []
    step = 0
    mm_steps = 0
    stop_training = False

    for ep in range(epochs):
        ep_loss = 0.0
        steps_in_ep = 0
        for row in sft_rows:
            text, pil_images = format_chat_with_images(
                row["messages"],
                row.get("images", []),
                data_root=data_root,
                max_images=8,
                image_side=224,
            )
            if pil_images:
                enc = processor(text=[text], images=pil_images, return_tensors="pt")
                mm_steps += 1
            else:
                enc = processor(text=[text], return_tensors="pt", truncation=True, max_length=4096)

            enc = {k: v.to(embed_device) for k, v in enc.items() if hasattr(v, "to")}
            labels = mask_non_assistant_labels(enc["input_ids"], tok)
            out = model(**enc, labels=labels)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            loss_val = float(loss.detach().cpu())
            ep_loss += loss_val
            steps_in_ep += 1
            step += 1

            if step == 1 or step % 5 == 0 or (max_steps and step >= max_steps):
                print(
                    f"[sft] ep={ep + 1}/{epochs} step={step}"
                    f"{f'/{max_steps}' if max_steps else ''} loss={loss_val:.4f} imgs={len(pil_images)}",
                    flush=True,
                )

            if max_steps and step >= max_steps:
                stop_training = True
                break

        if steps_in_ep > 0:
            avg = round(ep_loss / steps_in_ep, 4)
            losses.append(avg)
            try:
                import apple_bolt as bolt

                bolt.send_metrics({"sft/loss": avg}, iteration=step)
            except Exception:
                pass
        if stop_training:
            break

    ckpt_dir = output_dir / "sft_ckpt"
    model.save_pretrained(ckpt_dir)
    processor.save_pretrained(ckpt_dir)
    summary = {
        "model": model_name,
        "backend": "hf_bf16_sft",
        "num_examples": len(sft_rows),
        "epochs": epochs,
        "steps_completed": step,
        "multimodal_steps": mm_steps,
        "loss_curve": losses,
        "final_loss": losses[-1] if losses else None,
        "checkpoint_path": str(ckpt_dir),
    }
    tmp = output_dir / "sft_metrics.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp, output_dir / "sft_metrics.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Cold-Start SFT trainer.")
    parser.add_argument("--sft_file", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.sft_file).open("r", encoding="utf-8") if line.strip()]
    data_root = Path(args.data_root) if args.data_root else Path(args.sft_file).parent
    if args.dry_run:
        res = run_dry_run(rows, args.model, Path(args.output_dir))
    else:
        res = run_hf_sft(
            rows,
            args.model,
            Path(args.output_dir),
            epochs=args.epochs,
            lr=args.lr,
            max_steps=args.max_steps,
            data_root=data_root,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
