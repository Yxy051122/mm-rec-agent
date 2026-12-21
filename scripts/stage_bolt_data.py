"""Node-local flock-protected artifact staging from upstream Bolt task onto /mnt/data."""

from __future__ import annotations

import argparse
import fcntl
import subprocess
from pathlib import Path


def stage_artifact(task_id: str, src: str, dst: str) -> None:
    dst_path = Path(dst)
    dst_path.mkdir(parents=True, exist_ok=True)
    marker = dst_path / f".staged_{task_id}_{src.replace('/', '_')}.ok"
    lock_file = dst_path / ".stage.lock"

    with lock_file.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if marker.exists():
            print(f"[stage_bolt_data] Already staged {task_id}:{src} -> {dst_path}", flush=True)
            return
        import apple_bolt as bolt

        print(f"[stage_bolt_data] Pulling {task_id}:{src} -> {dst_path}...", flush=True)
        try:
            bolt.copy_artifacts(task_id, dest=str(dst_path), src=src)
        except Exception as task_exc:
            print(
                f"[stage_bolt_data] bolt.copy_artifacts failed ({task_exc}); trying bolt.batch.copy_artifacts...",
                flush=True,
            )
            bolt.batch.copy_artifacts(task_id, src=src, dest=str(dst_path))

        # Fast-path unpack single images.tar archive if Stage 1 tar-packed images for fast Blobby sync
        images_tar = dst_path / "images.tar"
        if images_tar.exists():
            print(f"[stage_bolt_data] Extracting {images_tar} onto {dst_path}...", flush=True)
            subprocess.run(["tar", "-xf", str(images_tar), "-C", str(dst_path)], check=True)
            images_tar.unlink(missing_ok=True)

        marker.write_text("ok\n", encoding="utf-8")
        print(f"[stage_bolt_data] Completed staging {task_id}:{src}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Flock-safe node-local Bolt artifact stager.")
    parser.add_argument("--task_id", type=str, required=True)
    parser.add_argument("--src", type=str, default="data_v1")
    parser.add_argument("--dst", type=str, default="/mnt/data")
    args = parser.parse_args()
    stage_artifact(args.task_id, args.src, args.dst)


if __name__ == "__main__":
    main()
