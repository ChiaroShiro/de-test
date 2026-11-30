"""Publish a Qwen3 BF16 query and the canonical KV rows in a single CUDA launch."""

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _module(device_counter=False):
    args = make_cpp_args(device_counter)
    return load_jit(
        "owner_qwen_qkv",
        *args,
        cuda_files=["communication/owner_qwen_qkv.cuh"],
        cuda_wrappers=[("run", f"OwnerQwenQKV<{args}>::run")],
    )


def warmup_owner_qwen_qkv(device_counter=False):
    """Compile before CUDA graph capture without publishing a live ticket."""
    _module(device_counter)


def owner_mailbox_qwen_qkv(
    qkv,
    q_weight,
    k_weight,
    cos_sin,
    positions,
    cache_k,
    cache_v,
    locations,
    q_out,
    flags,
    eps,
    publish,
    *,
    device_counter=False,
):
    """Apply native RMSNorm and NeoX RoPE, append K/V and optionally release Q."""
    _module(device_counter).run(
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        positions,
        cache_k,
        cache_v,
        locations,
        q_out,
        flags,
        float(eps),
        publish,
    )
    return q_out
