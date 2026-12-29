"""Copy a stage's output directory to node-local storage (one process per node, flock-protected)."""

from __future__ import annotations

import argparse
import fcntl
import shutil
import tarfile
from pathlib import Path


def stage_data(src: Path, dst: Path) -> None:
    if not src.is_dir():
        raise FileNotFoundError(f"Stage input not found: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    marker = dst / f".staged_{src.name}.ok"
    with (dst / ".stage.lock").open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if marker.exists():
            print(f"[stage_data] Already staged {src} -> {dst}", flush=True)
            return
        shutil.copytree(src, dst, dirs_exist_ok=True)
        images_tar = dst / "images.tar"
        if images_tar.exists():
            with tarfile.open(images_tar) as tf:
                tf.extractall(dst, filter="data")
            images_tar.unlink()
        marker.write_text("ok\n", encoding="utf-8")
        print(f"[stage_data] Staged {src} -> {dst}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, default=Path("/mnt/data"))
    args = parser.parse_args()
    stage_data(args.src, args.dst)


if __name__ == "__main__":
    main()
