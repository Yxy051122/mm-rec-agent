"""Compatibility utilities for loading locally-saved HF checkpoints in vLLM.

`transformers >= 5.x` stores `Qwen3VLMoeTextExperts` 3D weights internally as
`(num_experts, out_features, in_features)` (`down_proj: [E, hidden, moe_inter]`,
`gate_up_proj: [E, 2*moe_inter, hidden]`) and `model.save_pretrained()` writes them
in that orientation. vLLM (`qwen3_moe.py` / `routed_experts.py`) expects the
original HuggingFace Qwen3-VL-MoE checkpoint layout `(num_experts, in_features,
out_features)` (`down_proj: [E, moe_inter, hidden]`, `gate_up_proj: [E, hidden,
2*moe_inter]`), which otherwise fails at weight load time with a shape mismatch
(e.g., `size of tensor a (384) must match size of tensor b (1024)` at TP=2).

`ensure_vllm_compatible_checkpoint()` performs a sub-millisecond safetensors
header check and, only when transposed 3D MoE weights are detected, streams a
vLLM-compatible sharded copy (keeping peak CPU RAM around ~4-5 GB) while leaving
the original `transformers` checkpoint untouched.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _find_safetensors_files(ckpt_dir: Path) -> List[Path]:
    index_file = ckpt_dir / "model.safetensors.index.json"
    if index_file.exists():
        data = json.loads(index_file.read_text(encoding="utf-8"))
        seen: List[str] = []
        for fname in data.get("weight_map", {}).values():
            if fname not in seen:
                seen.append(fname)
        files = [ckpt_dir / fname for fname in seen if (ckpt_dir / fname).exists()]
        if files:
            return files
    return sorted(ckpt_dir.glob("*.safetensors"))


def _needs_qwen3_vl_moe_transpose(
    ckpt_dir: Path,
) -> Tuple[bool, int, int, List[Path]]:
    """Inspect safetensors metadata (zero weight loading) to detect transposed MoE weights."""
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        return False, 0, 0, []

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_type = str(cfg.get("model_type", ""))
    archs = [str(a) for a in cfg.get("architectures", [])]
    if model_type != "qwen3_vl_moe" and "Qwen3VLMoeForConditionalGeneration" not in archs:
        return False, 0, 0, []

    text_cfg = cfg.get("text_config", cfg)
    hidden_size = int(text_cfg.get("hidden_size", 0) or 0)
    moe_inter = int(text_cfg.get("moe_intermediate_size", 0) or 0)
    if hidden_size <= 0 or moe_inter <= 0 or hidden_size == moe_inter:
        return False, 0, 0, []

    st_files = _find_safetensors_files(ckpt_dir)
    if not st_files:
        return False, 0, 0, []

    from safetensors import safe_open

    for st_file in st_files:
        with safe_open(str(st_file), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.endswith(".mlp.experts.down_proj"):
                    shape = tuple(f.get_slice(key).get_shape())
                    if len(shape) == 3:
                        if shape[1] == hidden_size and shape[2] == moe_inter:
                            return True, hidden_size, moe_inter, st_files
                        if shape[1] == moe_inter and shape[2] == hidden_size:
                            return False, hidden_size, moe_inter, st_files
                elif key.endswith(".mlp.experts.gate_up_proj"):
                    shape = tuple(f.get_slice(key).get_shape())
                    if len(shape) == 3:
                        if shape[1] == 2 * moe_inter and shape[2] == hidden_size:
                            return True, hidden_size, moe_inter, st_files
                        if shape[1] == hidden_size and shape[2] == 2 * moe_inter:
                            return False, hidden_size, moe_inter, st_files

    return False, hidden_size, moe_inter, st_files


def ensure_vllm_compatible_checkpoint(
    model_path: str,
    cache_root: Optional[Path] = None,
    max_shard_bytes: int = 4 * 1024 ** 3,
) -> str:
    """Return a vLLM-loadable model path, converting transposed Qwen3-VL-MoE checkpoints if needed."""
    src_dir = Path(model_path)
    if not src_dir.is_dir():
        return model_path

    needs_fix, hidden_size, moe_inter, st_files = _needs_qwen3_vl_moe_transpose(src_dir)
    if not needs_fix:
        return model_path

    if cache_root is None:
        if Path("/mnt").is_dir() and os.access("/mnt", os.W_OK):
            cache_root = Path("/mnt/vllm_compat")
        else:
            cache_root = src_dir.parent
    out_dir = cache_root / f"{src_dir.name}_vllm_compat"
    done_marker = out_dir / ".vllm_compat_done"

    if done_marker.exists() and (out_dir / "config.json").exists():
        print(f"[vllm_compat] Reusing cached vLLM-compatible checkpoint: {out_dir}", flush=True)
        return str(out_dir)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[vllm_compat] Detected transformers 5.x transposed Qwen3-VL-MoE weights in {src_dir} "
        f"(hidden_size={hidden_size}, moe_intermediate_size={moe_inter}). "
        f"Streaming vLLM-compatible copy -> {out_dir}",
        flush=True,
    )

    from safetensors import safe_open
    from safetensors.torch import save_file

    # Copy non-weight metadata / tokenizer / processor files
    for item in src_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
            continue
        dst = out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)

    shard_tensors: Dict[str, "torch.Tensor"] = {}  # type: ignore[name-defined]
    shard_bytes = 0
    shard_idx = 0
    temp_shards: List[Tuple[Path, List[str]]] = []
    total_size = 0
    transposed_down = 0
    transposed_gate_up = 0

    def flush_shard() -> None:
        nonlocal shard_tensors, shard_bytes, shard_idx
        if not shard_tensors:
            return
        shard_idx += 1
        tmp_path = out_dir / f".tmp_shard_{shard_idx:05d}.safetensors"
        keys_in_shard = list(shard_tensors.keys())
        save_file(shard_tensors, str(tmp_path), metadata={"format": "pt"})
        temp_shards.append((tmp_path, keys_in_shard))
        shard_tensors = {}
        shard_bytes = 0
        gc.collect()

    try:
        for st_file in st_files:
            with safe_open(str(st_file), framework="pt", device="cpu") as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    if (
                        key.endswith(".mlp.experts.down_proj")
                        and tensor.ndim == 3
                        and tensor.shape[1] == hidden_size
                        and tensor.shape[2] == moe_inter
                    ):
                        tensor = tensor.transpose(1, 2).contiguous()
                        transposed_down += 1
                    elif (
                        key.endswith(".mlp.experts.gate_up_proj")
                        and tensor.ndim == 3
                        and tensor.shape[1] == 2 * moe_inter
                        and tensor.shape[2] == hidden_size
                    ):
                        tensor = tensor.transpose(1, 2).contiguous()
                        transposed_gate_up += 1

                    nbytes = tensor.numel() * tensor.element_size()
                    if shard_tensors and shard_bytes + nbytes > max_shard_bytes:
                        flush_shard()
                    shard_tensors[key] = tensor
                    shard_bytes += nbytes
                    total_size += nbytes
            gc.collect()

        flush_shard()

        num_shards = len(temp_shards)
        weight_map: Dict[str, str] = {}
        if num_shards == 1:
            final_name = "model.safetensors"
            temp_shards[0][0].rename(out_dir / final_name)
        else:
            for idx, (tmp_path, keys_in_shard) in enumerate(temp_shards, start=1):
                final_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
                tmp_path.rename(out_dir / final_name)
                for k in keys_in_shard:
                    weight_map[k] = final_name
            index_payload = {
                "metadata": {"total_size": total_size},
                "weight_map": weight_map,
            }
            (out_dir / "model.safetensors.index.json").write_text(
                json.dumps(index_payload, indent=2, sort_keys=True),
                encoding="utf-8",
            )

        done_marker.write_text(
            json.dumps(
                {
                    "source": str(src_dir),
                    "num_shards": num_shards,
                    "transposed_down_proj": transposed_down,
                    "transposed_gate_up_proj": transposed_gate_up,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[vllm_compat] Converted {num_shards} shards "
            f"(transposed down_proj={transposed_down}, gate_up_proj={transposed_gate_up}) -> {out_dir}",
            flush=True,
        )
        return str(out_dir)
    except Exception:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
