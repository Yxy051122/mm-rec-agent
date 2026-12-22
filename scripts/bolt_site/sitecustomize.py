"""Runtime sitecustomize for Apple Bolt CUDA runtime containers (no nvcc).

When `MM_DISABLE_FLASHINFER_JIT=1` is set and `nvcc` is absent (e.g., Bolt CUDA
runtime images on Hopper H100/H200 AND Blackwell B200/GB200 `sm_100a`), disables
ALL FlashInfer JIT-compiled paths across vLLM parent + spawned worker subprocesses:
  1. `CudaCommunicator` / `FlashInferAllReduce` (`trtllm_mnnvl_allreduce`) -> falls back to NCCL.
  2. `vllm.utils.flashinfer.has_flashinfer*` -> returns False across attention/MoE/sampler/all2all.
  3. `FlashInferBackend` / `FlashInferMLABackend` / `TRTLLMAttentionBackend` -> marks unsupported
     so vLLM v1 automatically selects precompiled `TRITON_ATTN` / `FLASH_ATTN` with zero `nvcc`.
"""

from __future__ import annotations

import importlib.abc
import os
import shutil
import sys
from pathlib import Path


def _nvcc_present() -> bool:
    if shutil.which("nvcc"):
        return True
    for cand in ("/usr/local/cuda/bin/nvcc",):
        if Path(cand).is_file():
            return True
    return False


def _patch_cuda_communicator(mod) -> None:
    cls = getattr(mod, "CudaCommunicator", None)
    if cls is None or getattr(cls, "_mm_fi_ar_patched", False):
        return
    orig_init = cls.__init__

    def _wrapped_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if getattr(self, "fi_ar_comm", None) is not None:
            self.fi_ar_comm = None

    cls.__init__ = _wrapped_init
    cls._mm_fi_ar_patched = True


def _patch_flashinfer_ar(mod) -> None:
    cls = getattr(mod, "FlashInferAllReduce", None)
    if cls is None or getattr(cls, "_mm_fi_ar_patched", False):
        return
    orig_init = cls.__init__

    def _wrapped_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.disabled = True

    def _disabled_all_reduce(self, input_):
        return None

    cls.__init__ = _wrapped_init
    if hasattr(cls, "all_reduce"):
        cls.all_reduce = _disabled_all_reduce
    if hasattr(cls, "should_all_reduce"):
        cls.should_all_reduce = lambda self, *a, **kw: False
    cls._mm_fi_ar_patched = True


def _patch_vllm_flashinfer_utils(mod) -> None:
    """Force all vllm.utils.flashinfer `has_flashinfer*` probes to False when nvcc is absent."""
    if getattr(mod, "_mm_fi_utils_patched", False):
        return
    for attr in dir(mod):
        if attr.startswith(("has_flashinfer", "can_use_flashinfer", "supports_flashinfer")):
            obj = getattr(mod, attr, None)
            if callable(obj):
                setattr(mod, attr, lambda *a, **kw: False)
    mod._mm_fi_utils_patched = True


def _patch_flashinfer_attn_backend(mod) -> None:
    """Mark FlashInfer / TRT-LLM attention backends unavailable so vLLM falls back to TRITON_ATTN/FLASH_ATTN."""
    if getattr(mod, "_mm_fi_attn_patched", False):
        return
    for attr in dir(mod):
        if not attr.endswith("Backend"):
            continue
        cls = getattr(mod, attr, None)
        if not isinstance(cls, type):
            continue
        low = attr.lower()
        if "flashinfer" not in low and "trtllm" not in low:
            continue
        cls.supports_compute_capability = classmethod(lambda c, *a, **kw: False)
        if hasattr(cls, "is_supported"):
            cls.is_supported = classmethod(lambda c, *a, **kw: False)
        if hasattr(cls, "supports_attn_type"):
            cls.supports_attn_type = classmethod(lambda c, *a, **kw: False)
        if hasattr(cls, "validate_configuration"):
            cls.validate_configuration = classmethod(lambda c, *a, **kw: "FlashInfer JIT disabled (nvcc absent)")
    mod._mm_fi_attn_patched = True


_PATCHERS = {
    "vllm.distributed.device_communicators.cuda_communicator": _patch_cuda_communicator,
    "vllm.distributed.device_communicators.flashinfer_all_reduce": _patch_flashinfer_ar,
    "vllm.utils.flashinfer": _patch_vllm_flashinfer_utils,
    "vllm.v1.attention.backends.flashinfer": _patch_flashinfer_attn_backend,
    "vllm.v1.attention.backends.mla.flashinfer_mla": _patch_flashinfer_attn_backend,
    "vllm.v1.attention.backends.trtllm_attention": _patch_flashinfer_attn_backend,
    "vllm.attention.backends.flashinfer": _patch_flashinfer_attn_backend,
}


class _VllmFlashInferGuardLoader(importlib.abc.Loader):
    def __init__(self, orig_loader, target_name: str):
        self._orig_loader = orig_loader
        self._target_name = target_name

    def create_module(self, spec):
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig_loader.exec_module(module)
        patcher = _PATCHERS.get(self._target_name)
        if patcher is not None:
            patcher(module)


class _VllmFlashInferGuardFinder(importlib.abc.MetaPathFinder):
    TARGETS = set(_PATCHERS.keys())

    def __init__(self):
        self._in_find = False

    def find_spec(self, fullname, path, target=None):
        if self._in_find or fullname not in self.TARGETS:
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _VllmFlashInferGuardLoader(spec.loader, fullname)
                        return spec
        finally:
            self._in_find = False
        return None


if os.environ.get("MM_DISABLE_FLASHINFER_JIT") == "1" and not _nvcc_present():
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    if not any(isinstance(f, _VllmFlashInferGuardFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _VllmFlashInferGuardFinder())
    for mod_name, patcher in _PATCHERS.items():
        if mod_name in sys.modules:
            patcher(sys.modules[mod_name])
