"""Portable image path resolution across Bolt artifact dirs, /mnt/data, and local workspaces."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def resolve_image_path(path_str: str, base_dir: Optional[Path] = None) -> Path:
    """Resolve an image path stored in JSONL/Parquet relative to data_root when moved across hosts."""
    p = Path(path_str)
    if p.exists():
        return p
    if base_dir is not None:
        # 1. Direct join (e.g. "images/thumbs/foo_224.jpg")
        cand = base_dir / p
        if cand.exists():
            return cand
        # 2. Legacy relative join (e.g. "thumbs/foo_224.jpg" -> base_dir/images/thumbs/foo_224.jpg)
        cand2 = base_dir / "images" / p
        if cand2.exists():
            return cand2
        # 3. Strip old host prefix up to "images/" (e.g. "/mnt/bolt_artifacts/.../data_v1/images/thumbs/x.jpg")
        parts = p.parts
        if "images" in parts:
            idx = parts.index("images")
            cand3 = base_dir.joinpath(*parts[idx:])
            if cand3.exists():
                return cand3
    return p
