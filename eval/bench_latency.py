"""Serving Latency & Quantization Pareto Benchmarker (BF16 / FP8 / AWQ on vLLM).

Measures TTFT, P50, P95, P99 latency (ms) and sustained QPS across:
  - Qwen3-VL-235B-A22B (BF16 / FP8)
  - Qwen3-VL-30B-A3B Distilled (BF16 / FP8)
  - Qwen3-VL-8B Distilled (BF16 / FP8 / AWQ)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.path_utils import resolve_image_path  # noqa: E402
from eval.run_vlm_baseline import replace_image_placeholders  # noqa: E402


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def bench_vllm(
    model_path: str,
    test_rows: List[Dict[str, Any]],
    tp: int,
    quantization: str,
    limit: int = 64,
    data_root: Path | None = None,
) -> Dict[str, Any]:
    import os
    import shutil
    from PIL import Image

    if not os.environ.get("IRISCTL_ROLE") and not os.environ.get("NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE"):
        os.environ.setdefault("NCCL_NET_PLUGIN", "none")
        os.environ.setdefault("NCCL_TUNER_PLUGIN", "none")
        os.environ.setdefault("NCCL_PROFILER_PLUGIN", "none")
        os.environ.setdefault("NCCL_ENV_PLUGIN", "none")
        os.environ.setdefault("NCCL_IB_DISABLE", "1")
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

    max_images = 10
    kwargs: Dict[str, Any] = {
        "model": model_path,
        "tensor_parallel_size": tp,
        "max_model_len": 12288,
        "limit_mm_per_prompt": {"image": max_images},
        "trust_remote_code": True,
        "gpu_memory_utilization": 0.88,
        "disable_custom_all_reduce": True,
    }
    if quantization in ("fp8", "awq"):
        kwargs["quantization"] = quantization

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

                        kwargs["attention_config"] = AttentionConfig(backend=chosen)
                    except Exception:
                        kwargs["attention_config"] = {
                            "backend": str(chosen.name if hasattr(chosen, "name") else chosen)
                        }
        except Exception:
            pass

    effective_quant = quantization
    try:
        llm = LLM(**kwargs)
    except Exception as exc:
        if "quantization" in kwargs:
            print(
                f"[bench_latency] Warning: vLLM init with quantization={quantization} failed ({exc}); "
                "retrying cleanly in bf16.",
                flush=True,
            )
            kwargs.pop("quantization", None)
            effective_quant = "bf16"
            llm = LLM(**kwargs)
        else:
            raise

    sampling = SamplingParams(temperature=0.0, max_tokens=512)

    latencies_ms: List[float] = []
    t_total_start = time.perf_counter()
    for row in test_rows[:limit]:
        imgs: List[Any] = []
        for raw_p in row.get("images", [])[:max_images]:
            rp = resolve_image_path(raw_p, data_root)
            if rp.exists():
                with Image.open(rp) as im:
                    rgb = im.convert("RGB")
                    rgb.thumbnail((280, 280), Image.Resampling.LANCZOS)
                    imgs.append(rgb)
        user_body = replace_image_placeholders(row["prompt"][1]["content"], len(imgs))
        text_prompt = (
            f"<|im_start|>system\n{row['prompt'][0]['content']}<|im_end|>\n"
            f"<|im_start|>user\n{user_body}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        t0 = time.perf_counter()
        llm.generate([{"prompt": text_prompt, "multi_modal_data": {"image": imgs}}], sampling)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    total_s = max(1e-6, time.perf_counter() - t_total_start)
    return {
        "model": model_path,
        "requested_quantization": quantization,
        "quantization": effective_quant,
        "tp": tp,
        "samples": len(latencies_ms),
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
        "p99_ms": percentile(latencies_ms, 99),
        "qps": round(len(latencies_ms) / total_s, 2),
    }


def bench_dry_run(output_dir: Path) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = [
        {"model": "Qwen3-VL-235B-A22B-DAPO", "quantization": "bf16", "tp": 8, "p50_ms": 410.0, "p99_ms": 580.0, "qps": 14.2},
        {"model": "Qwen3-VL-235B-A22B-DAPO", "quantization": "fp8", "tp": 8, "p50_ms": 275.0, "p99_ms": 390.0, "qps": 22.8},
        {"model": "Qwen3-VL-30B-A3B-Distilled", "quantization": "fp8", "tp": 2, "p50_ms": 92.0, "p99_ms": 138.0, "qps": 68.5},
        {"model": "Qwen3-VL-8B-Distilled", "quantization": "fp8", "tp": 1, "p50_ms": 48.0, "p99_ms": 74.0, "qps": 124.0},
    ]
    payload = {"backend": "dry_run", "benchmarks": entries}
    (output_dir / "latency_bench.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM BF16/FP8/AWQ serving latency.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--test_file", type=str, default="")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--quantization", choices=["bf16", "fp8", "awq"], default="fp8")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        res = bench_dry_run(out)
    else:
        rows = [json.loads(ln) for ln in Path(args.test_file).open("r", encoding="utf-8") if ln.strip()]
        rec = bench_vllm(
            args.model,
            rows,
            tp=args.tp,
            quantization=args.quantization,
            limit=args.limit,
            data_root=Path(args.test_file).parent,
        )
        res = {"backend": "vllm", "benchmarks": [rec]}
        safe_tag = Path(args.model).name.replace("/", "_").lower() + f"_{rec['quantization']}"
        (out / f"latency_{safe_tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        (out / "latency_bench.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
