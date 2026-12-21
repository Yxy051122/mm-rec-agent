"""General Multimodal Capability Retention Evaluator (OCRBench / MMStar / MMBench).

Verifies that Stage 1 Domain CPT and Stage 3 Agentic RL do not induce catastrophic forgetting
(target regression < 1-2% on general benchmarks, with expected OCR gains from product imagery).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Dict


def run_lmms_eval(model_path: str, tasks: list[str], output_dir: Path, limit: int = 500) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3",
        "-m",
        "lmms_eval",
        "--model",
        "vllm",
        "--model_args",
        f"model_version={model_path},tensor_parallel_size=4",
        "--tasks",
        ",".join(tasks),
        "--limit",
        str(limit),
        "--output_path",
        str(output_dir / "lmms_eval_raw"),
    ]
    subprocess.run(cmd, check=True)
    raw_files = list((output_dir / "lmms_eval_raw").rglob("results.json"))
    if raw_files:
        return json.loads(raw_files[0].read_text(encoding="utf-8"))
    return {"status": "completed", "tasks": tasks}


def run_dry_run(model_path: str, stage: str, output_dir: Path) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    is_235b = "235b" in model_path.lower()
    base_ocr = 86.2 if is_235b else 81.4
    base_mmb = 85.8 if is_235b else 80.5
    base_mms = 71.5 if is_235b else 65.2

    delta_ocr = 1.6 if "cpt" in stage or "rl" in stage else 0.0
    delta_mmb = -0.4 if "cpt" in stage else (-0.6 if "rl" in stage else 0.0)
    delta_mms = -0.3 if "cpt" in stage else (-0.5 if "rl" in stage else 0.0)

    summary = {
        "model": model_path,
        "stage": stage,
        "backend": "dry_run",
        "OCRBench": round(base_ocr + delta_ocr, 2),
        "MMBench": round(base_mmb + delta_mmb, 2),
        "MMStar": round(base_mms + delta_mms, 2),
        "forgetting_guard_passed": abs(delta_mmb) < 2.0 and abs(delta_mms) < 2.0,
    }
    tag = f"{model_path.replace('/', '_').lower()}_{stage}"
    (output_dir / f"general_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate general multimodal retention (OCRBench/MMBench/MMStar).")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--stage", type=str, default="zero_shot")
    parser.add_argument("--tasks", nargs="+", default=["ocrbench", "mmbench_en_dev", "mmstar"])
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        res = run_dry_run(args.model, args.stage, Path(args.output_dir))
    else:
        res = run_lmms_eval(args.model, args.tasks, Path(args.output_dir), limit=args.limit)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
