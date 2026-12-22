"""Runtime sitecustomize for Apple Bolt CUDA runtime containers (no nvcc).

When `MM_DISABLE_FLASHINFER_JIT=1` is set and `nvcc` is absent, prevents vLLM's
`CudaCommunicator` from invoking `FlashInferAllReduce` (`trtllm_mnnvl_allreduce`),
which otherwise triggers a Ninja+nvcc JIT build and crashes with `nvcc: not found`.
Standard PyTorch NCCL NVLink all_reduce is used automatically as the fallback.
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
        if self._target_name.endswith(".cuda_communicator"):
            _patch_cuda_communicator(module)
        elif self._target_name.endswith(".flashinfer_all_reduce"):
            _patch_flashinfer_ar(module)


class _VllmFlashInferGuardFinder(importlib.abc.MetaPathFinder):
    TARGETS = {
        "vllm.distributed.device_communicators.cuda_communicator",
        "vllm.distributed.device_communicators.flashinfer_all_reduce",
    }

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
    if not any(isinstance(f, _VllmFlashInferGuardFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _VllmFlashInferGuardFinder())
    for mod_name, patcher in (
        ("vllm.distributed.device_communicators.cuda_communicator", _patch_cuda_communicator),
        ("vllm.distributed.device_communicators.flashinfer_all_reduce", _patch_flashinfer_ar),
    ):
        if mod_name in sys.modules:
            patcher(sys.modules[mod_name])
