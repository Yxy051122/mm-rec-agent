"""Append scalar training metrics to a JSONL file when `METRICS_LOG` is set."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict


def log_metrics(metrics: Dict[str, float], step: int) -> None:
    target = os.environ.get("METRICS_LOG")
    if not target:
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": step, **metrics}) + "\n")
