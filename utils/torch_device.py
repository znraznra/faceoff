"""Vendor-neutral PyTorch accelerator access (CUDA or Intel XPU).

ONNX inference picks its provider in utils.hardware_backend. This module covers
the PyTorch models (restoration, upscaling). The CUDA profile keeps upstream
behavior; the Intel profile opts in with ``runtime.torch_device: xpu``.
CUDA-only zero-copy video features (NVDEC, GPU frame retention, GPU paste)
still call torch.cuda directly and are disabled in the Intel profile.
"""

from contextlib import nullcontext
from typing import Optional, Tuple

import torch

from utils.config_manager import config
from utils.hardware_backend import uses_cuda

# torch.cuda.OutOfMemoryError is an alias of torch.OutOfMemoryError; XPU raises
# the generic one.
OOM_ERRORS: Tuple[type, ...] = (
    getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError),
)


def _xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def accelerator() -> Optional[str]:
    """'cuda', 'xpu', or None when PyTorch models run on the CPU."""
    if uses_cuda():
        return "cuda" if torch.cuda.is_available() else None
    if config.get("runtime", "torch_device", default="cpu") == "xpu":
        return "xpu" if _xpu_available() else None
    return None


def requested_accelerator() -> Optional[str]:
    """What the active profile asks PyTorch to use, available or not."""
    if uses_cuda():
        return "cuda"
    requested = config.get("runtime", "torch_device", default="cpu")
    return requested if requested == "xpu" else None


def is_available() -> bool:
    return accelerator() is not None


def _module():
    name = accelerator()
    return getattr(torch, name) if name else None


def device(gpu_id: int = 0) -> torch.device:
    name = accelerator()
    return torch.device(f"{name}:{gpu_id}" if name else "cpu")


def device_count() -> int:
    mod = _module()
    return mod.device_count() if mod else 0


def set_device(gpu_id: int) -> None:
    mod = _module()
    if mod:
        mod.set_device(gpu_id)


def synchronize(gpu_id: Optional[int] = None) -> None:
    mod = _module()
    if mod:
        mod.synchronize(gpu_id)


def empty_cache() -> None:
    mod = _module()
    if mod:
        mod.empty_cache()


def device_context(gpu_id):
    """Context manager making ``gpu_id`` current; no-op on CPU."""
    mod = _module()
    return mod.device(gpu_id) if mod else nullcontext()


def mem_get_info(gpu_id) -> Tuple[int, int]:
    """(free_bytes, total_bytes) for the device."""
    mod = _module()
    if mod is None:
        raise RuntimeError("No PyTorch accelerator available")
    if hasattr(mod, "mem_get_info"):
        try:
            return mod.mem_get_info(gpu_id)
        except (RuntimeError, NotImplementedError):
            pass
    total = mod.get_device_properties(gpu_id).total_memory
    return total - mod.memory_reserved(gpu_id), total


def memory_allocated(gpu_id) -> int:
    mod = _module()
    return mod.memory_allocated(gpu_id) if mod else 0


def memory_reserved(gpu_id) -> int:
    mod = _module()
    return mod.memory_reserved(gpu_id) if mod else 0


def total_memory(gpu_id) -> int:
    mod = _module()
    return mod.get_device_properties(gpu_id).total_memory if mod else 0


def device_name(gpu_id: int) -> str:
    mod = _module()
    return mod.get_device_name(gpu_id) if mod else "CPU"
