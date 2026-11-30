"""Paged BF16 grouped-query decode from SM100 local or CUDA IPC-mapped KV."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, device_guard, load_jit, make_cpp_args

_TRANSFER = {"gather4": 0, "gather4_only": 1, "bulk": 2}


@cache_once
def _jit_module(
    transfer: str, stages: int, heads_per_cta: int, precise: bool, device_index: int
):
    if torch.cuda.get_device_capability(device_index) != (10, 0):
        raise ValueError("peer_kv_decode requires SM100")
    if transfer not in _TRANSFER or stages not in (1, 2) or heads_per_cta not in (1, 2):
        raise ValueError(
            "Expected gather4/gather4_only/bulk, 1/2 stages, and 1/2 KV heads per CTA"
        )
    args = make_cpp_args(_TRANSFER[transfer], stages, heads_per_cta, precise)
    return load_jit(
        "peer_kv_decode",
        *args,
        cuda_files=["communication/peer_kv_decode.cuh"],
        cuda_wrappers=[("run", f"PeerKVDecode<{args}>::run")],
    )


def peer_kv_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    sm_scale: float,
    *,
    logits_soft_cap: float = 0.0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    transfer: str = "gather4",
    stages: int = 2,
    heads_per_cta: int | None = None,
    precise: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend from [B,Hq,128] to indexed [slots,Hkv,128] BF16 NHD storage.

    Each active prefix of the int32 slot table gives the request's physical
    slots in sequence order, including its just-published decode token. Both
    request selectors and lengths may be int32 or int64. All tensors must be
    contiguous on the compute device. Imported storage must stay mapped until
    the current stream completes. The caller orders KV publication on that stream.

    The host length hint controls only the split count. The GPU length is
    authoritative. Empty requests produce zero. `gather4` uses a strided 2-D
    TMA box for contiguous runs and SM100 gather4 for arbitrary slots.
    Two adjacent KV heads can share a 512-byte TMA row and independent
    consumer warps. `heads_per_cta=1` selects a single KV head per tile.
    With `precise=True` the PV tensor-core product includes the BF16
    residual of each rounded softmax probability. `gather4_only`, per-row
    `bulk`, and one pipeline stage are transfer/scheduling ablations.
    """
    if out is None:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if heads_per_cta is None:
        heads_per_cta = 2 if k_cache.size(1) % 2 == 0 else 1
    with device_guard(q):
        _jit_module(transfer, stages, heads_per_cta, precise, q.get_device()).run(
            q,
            k_cache,
            v_cache,
            req_to_token,
            req_pool_indices,
            seq_lens,
            out,
            max_seq_len,
            float(sm_scale * k_scale),
            float(logits_soft_cap),
            float(v_scale),
        )
    return out
