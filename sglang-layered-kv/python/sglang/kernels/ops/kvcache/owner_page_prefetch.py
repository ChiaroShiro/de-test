"""Local, read-only hardware L2 hints for already-published owner KV pages."""

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _module(with_value):
    args = make_cpp_args(with_value)
    return load_jit(
        "owner_page_prefetch",
        *args,
        cuda_files=["kvcache/owner_page_prefetch.cuh"],
        cuda_wrappers=[("run", f"OwnerPagePrefetch<{args}>::run")],
    )


def prefetch_owner_pages(
    k,
    v,
    block_table,
    seq_lens,
    page_size,
    budget_bytes,
    *,
    with_value=False,
    blocks=128,
):
    """Issue hints only from the physical owner's own context, with no HBM destination."""
    _module(with_value).run(
        k, v, block_table, seq_lens, page_size, budget_bytes, blocks
    )
