"""Experimental local L2 prefetch for an upcoming dense decoder layer."""

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _module(bulk):
    args = make_cpp_args(bulk)
    return load_jit(
        "weight_prefetch",
        *args,
        cuda_files=["memory/weight_prefetch.cuh"],
        cuda_wrappers=[("run", f"WeightPrefetch<{args}>::run")],
    )


def prefetch_decode_weights(
    output_weight, gate_up_weight, gate_bytes=0, *, blocks=128, bulk=True
):
    """Prefetch W_o and equal byte ranges of W_gate/W_up; the GPU may ignore any hint."""
    _module(bulk).run(output_weight, gate_up_weight, gate_bytes, blocks)
