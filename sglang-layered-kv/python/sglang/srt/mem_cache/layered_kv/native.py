"""Lazy CUDA IPC and TMA bindings for the experimental layer-owned KV pool.

The TMA path always executes bulk asynchronous instructions. It does not fall
back to cudaMemcpy or a load/store copy if the platform is unsupported.
"""

from __future__ import annotations

import os
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

_pending: list[tuple[torch.cuda.Event, tuple[torch.Tensor, ...]]] = []
_pending_lock = threading.Lock()


@lru_cache(maxsize=1)
def _extension() -> Any:
    if not sys.platform.startswith("linux") or not torch.cuda.is_available():
        raise RuntimeError("Layer-owned KV requires Linux and CUDA on GB200")
    if torch.version.cuda is None or tuple(
        int(v) for v in torch.version.cuda.split(".")[:2]
    ) < (12, 8):
        raise RuntimeError("Layer-owned KV requires CUDA 12.8 or newer")

    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    return load_extension_with_recovery(
        name="sglang_layered_kv_sm100",
        sources=[str(Path(__file__).parent / "csrc" / "layered_kv.cu")],
        # SGLang v0.5.23 pins PyTorch 2.14, whose headers require C++20.
        extra_cflags=["-O3", "-std=c++20"],
        # Explicit architecture avoids compiling unrelated visible GPUs and
        # does not modify the caller's TORCH_CUDA_ARCH_LIST environment.
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_100,code=sm_100",
            "-gencode=arch=compute_100,code=compute_100",
        ],
        with_cuda=True,
    )


def _device_index(device: int | str | torch.device) -> int:
    if isinstance(device, int):
        if device < 0:
            raise ValueError("CUDA device index must be nonnegative")
        return device
    parsed = torch.device(device)
    if parsed.type != "cuda":
        raise ValueError("Layer-owned KV requires a CUDA device")
    return torch.cuda.current_device() if parsed.index is None else parsed.index


def _retain_until_complete(*tensors: torch.Tensor) -> None:
    """Protect external allocations and transient indices on async streams."""
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(tensors[-1].device))
    with _pending_lock:
        _pending[:] = [(done, refs) for done, refs in _pending if not done.query()]
        _pending.append((event, tensors))


def drain() -> None:
    """Wait for outstanding copies before an orderly IPC pool shutdown."""
    with _pending_lock:
        for event, _ in _pending:
            event.synchronize()
        _pending.clear()


def allocate(nbytes: int, device: int | str | torch.device) -> torch.Tensor:
    """Return a dedicated cudaMalloc allocation as a one-dimensional uint8 tensor."""
    return _extension().allocate(nbytes, _device_index(device))


def export_handle(tensor: torch.Tensor) -> bytes:
    """Export a whole allocation returned by allocate, never a caching-allocator view."""
    return _extension().export_handle(tensor)


def import_handle(
    handle: bytes, nbytes: int, device: int | str | torch.device
) -> torch.Tensor:
    """Map peer storage and tag the tensor with the importing compute device.

    The exporter must keep its allocation alive until every importer closes it.
    nbytes must be the allocation size supplied by that exporter.
    """
    return _extension().import_handle(handle, nbytes, _device_index(device))


def tma_gather(src: torch.Tensor, dst: torch.Tensor, indices: torch.Tensor) -> None:
    """Copy selected [N,H,D] rows to the SAME slot IDs with real TMA.

    indices must contain unique valid slot IDs. Producer completion and the
    availability of the destination buffer must be ordered on the current CUDA
    stream by the caller before this function is invoked.
    """
    blocks = int(os.environ.get("SGLANG_LAYERED_KV_TMA_BLOCKS", "8"))
    if not 1 <= blocks <= 256:
        raise ValueError("SGLANG_LAYERED_KV_TMA_BLOCKS must be in [1, 256]")
    _extension().tma_gather(src, dst, indices, blocks)
    if indices.numel():
        _retain_until_complete(src, dst, indices)


def copy_rows(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
) -> None:
    """Copy corresponding rows, including writes to IPC-mapped owner memory.

    Destination indices must be unique. Source and destination byte regions
    must not overlap, except for exact identical source/destination rows.
    """
    _extension().copy_rows(src, dst, src_indices, dst_indices)
    if src_indices.numel():
        _retain_until_complete(src, dst, src_indices, dst_indices)
