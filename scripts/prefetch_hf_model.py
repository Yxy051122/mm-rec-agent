"""Node-local lock-protected HuggingFace model snapshot prefetcher to /mnt/hf-cache NVMe.

Prevents 8 GPU processes per node from racing to download 30B/235B weights simultaneously.
Enables `hf_transfer` when installed and uses `HF_TOKEN` when present.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
import time
from pathlib import Path


def prefetch_model(model_id: str, cache_dir: str = "", max_retries: int = 5) -> str:
    # If already a local checkpoint directory, return immediately
    if Path(model_id).exists():
        return str(Path(model_id).resolve())

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    hf_home = Path(cache_dir or os.environ.get("HF_HOME") or "/mnt/hf-cache")
    hf_home.mkdir(parents=True, exist_ok=True)
    lock_file = hf_home / f".prefetch_{model_id.replace('/', '__')}.lock"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    if not hf_token:
        print("[prefetch] WARNING: HF_TOKEN not set; large 235B downloads may hit anonymous HuggingFace rate limits.", file=sys.stderr, flush=True)

    from huggingface_hub import snapshot_download

    with lock_file.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                local_dir = snapshot_download(
                    repo_id=model_id,
                    token=hf_token,
                    cache_dir=str(hf_home / "hub"),
                    resume_download=True,
                )
                print(f"[prefetch] Ready: {model_id} -> {local_dir}", flush=True)
                return local_dir
            except Exception as exc:
                last_exc = exc
                wait_s = min(60, 5 * (2 ** (attempt - 1)))
                print(f"[prefetch] Attempt {attempt}/{max_retries} failed for {model_id}: {exc}. Retrying in {wait_s}s...", file=sys.stderr, flush=True)
                time.sleep(wait_s)
        raise RuntimeError(f"Failed to prefetch {model_id} after {max_retries} attempts: {last_exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefetch HF model snapshot to /mnt NVMe with flock.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default="")
    args = parser.parse_args()
    path = prefetch_model(args.model, cache_dir=args.cache_dir)
    print(path)


if __name__ == "__main__":
    main()
