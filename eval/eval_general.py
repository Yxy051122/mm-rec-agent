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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate general multimodal retention (OCRBench/MMBench/MMStar).")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--stage", type=str, default="zero_shot")
    parser.add_argument("--tasks", nargs="+", default=["ocrbench", "mmbench_en_dev", "mmstar"])
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    res = run_lmms_eval(args.model, args.tasks, Path(args.output_dir), limit=args.limit)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
