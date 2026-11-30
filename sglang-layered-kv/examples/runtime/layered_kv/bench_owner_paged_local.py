"""Measure a physical paged KV store on its GB200 owner, including append and metadata."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch

from bench_attention import DTYPE, HEAD_DIM, KV_HEADS, QUERY_HEADS, SCALE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--page-size", type=int, choices=(1, 16, 32, 64), required=True)
    p.add_argument("--layout", choices=("NHD", "HND"), default="NHD")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--iterations", type=int, default=8)
    p.add_argument(
        "--backends",
        nargs="+",
        choices=("fa2", "xqa", "trtllm-gen"),
        default=["fa2", "xqa", "trtllm-gen"],
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(a.batch, a.length, a.layers, a.samples, a.iterations) < 1:
        p.error("Positive sizes required")
    if a.page_size == 1 and a.backends != ["fa2"]:
        p.error("Use the ordinary FA2 operator for the page-size-1 control")
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    dev = torch.device("cuda", a.device)
    torch.cuda.set_device(dev)
    gen = torch.Generator(device=dev).manual_seed(32)
    b, n, page = a.batch, a.length, a.page_size
    pages = math.ceil(n / page)
    total_pages = 1 + b * pages
    # The page table permutes physical pages. Each page's positions remain
    # physically adjacent in the selected layout. No token gather or cache
    # transpose/copy is performed to call an attention backend.
    table = (
        (torch.randperm(total_pages - 1, device=dev, generator=gen) + 1)
        .int()
        .view(b, pages)
    )
    lengths = torch.full((b,), n, dtype=torch.int32, device=dev)
    work_table, work_lengths = torch.empty_like(table), torch.empty_like(lengths)
    plane_shape = (
        (total_pages, page, KV_HEADS, HEAD_DIM)
        if a.layout == "NHD"
        else (total_pages, KV_HEADS, page, HEAD_DIM)
    )
    store = torch.randn(
        a.layers, 2, *plane_shape, dtype=DTYPE, generator=gen, device=dev
    )
    q = torch.randn(
        a.layers, b, QUERY_HEADS, HEAD_DIM, dtype=DTYPE, generator=gen, device=dev
    )
    fresh = torch.randn(
        a.layers, 2, b, KV_HEADS, HEAD_DIM, dtype=DTYPE, generator=gen, device=dev
    )
    output = torch.empty_like(q)
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device=dev)
    rows = torch.arange(b, device=dev)
    position = torch.arange(n, device=dev)
    reference = []
    for i in range(a.layers):
        physical = table.long()[:, position // page]
        off = position % page
        if a.layout == "NHD":
            k, v = (buf[physical, off].float() for buf in store[i])
        else:
            k, v = (buf[physical, :, off, :].float() for buf in store[i])
        k[:, -1] = fresh[i, 0]
        v[:, -1] = fresh[i, 1]
        score = torch.einsum(
            "bhgd,bnhd->bhgn",
            q[i].float().reshape(b, KV_HEADS, QUERY_HEADS // KV_HEADS, HEAD_DIM),
            k,
        )
        reference.append(
            torch.einsum("bhgn,bnhd->bhgd", (score * SCALE).softmax(-1), v).reshape_as(
                q[i]
            )
        )
    del k, v
    expected = torch.stack(reference)
    result = {}
    for name in a.backends:
        try:
            # XQA interprets its first 8 MiB as zero-initialized completion
            # semaphores. A previous FA2/TRTLLM run may have written partials
            # to that same memory. Reset outside all timed graphs.
            workspace.zero_()
            if name == "fa2":
                wrapper = BatchDecodeWithPagedKVCacheWrapper(
                    workspace, a.layout, backend="fa2", use_tensor_cores=True
                )
                wrapper.plan(
                    torch.arange(
                        0, (b + 1) * pages, pages, dtype=torch.int32, device=dev
                    ),
                    work_table.view(-1),
                    torch.full((b,), (n - 1) % page + 1, dtype=torch.int32, device=dev),
                    QUERY_HEADS,
                    KV_HEADS,
                    HEAD_DIM,
                    page,
                    q_data_type=DTYPE,
                    kv_data_type=DTYPE,
                    sm_scale=SCALE,
                )

            def run():
                work_table.copy_(table)
                work_lengths.copy_(lengths)
                loc = work_lengths - 1
                page_id = work_table[rows, loc // page].long()
                within = (loc % page).long()
                for i in range(a.layers):
                    k_cache, v_cache = store[i, 0], store[i, 1]
                    for buf, new in ((k_cache, fresh[i, 0]), (v_cache, fresh[i, 1])):
                        if a.layout == "NHD":
                            buf[page_id, within] = new
                        else:
                            buf[page_id, :, within, :] = new
                    if name == "fa2":
                        wrapper.run(q[i], (k_cache, v_cache), out=output[i])
                    else:
                        trtllm_batch_decode_with_kv_cache(
                            q[i],
                            (k_cache, v_cache),
                            workspace,
                            work_table,
                            work_lengths,
                            n,
                            kv_layout=a.layout,
                            backend=name,
                            bmm1_scale=SCALE,
                            bmm2_scale=1.0,
                            out=output[i],
                        )

            run()
            torch.cuda.synchronize()
            torch.testing.assert_close(output.float(), expected, atol=0.012, rtol=0.025)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            graph.replay()
            torch.cuda.synchronize()
            samples = []
            for _ in range(a.samples):
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                for _ in range(a.iterations):
                    graph.replay()
                stop.record()
                stop.synchronize()
                samples.append(
                    1000 * start.elapsed_time(stop) / (a.layers * a.iterations)
                )
            torch.testing.assert_close(output.float(), expected, atol=0.012, rtol=0.025)
            for i in range(a.layers):
                for plane in (0, 1):
                    latest = (
                        store[i, plane][table[:, -1].long(), (n - 1) % page]
                        if a.layout == "NHD"
                        else store[i, plane][table[:, -1].long(), :, (n - 1) % page, :]
                    )
                    torch.testing.assert_close(latest, fresh[i, plane], atol=0, rtol=0)
            result[name] = {
                "layer_median_us": statistics.median(samples),
                "samples_us": samples,
                "max_abs": (output.float() - expected).abs().max().item(),
            }
            del graph
        except (RuntimeError, ValueError, NotImplementedError, AssertionError) as exc:
            result[name] = {"error": str(exc)}
        print(a.page_size, a.layout, name, result[name], flush=True)
    a.output.write_text(
        json.dumps({"args": vars(a), "results": result}, default=str, indent=2) + "\n",
        encoding="utf-8",
    )
    if not any("layer_median_us" in v for v in result.values()):
        raise RuntimeError("No selected backend completed accuracy and replay")


if __name__ == "__main__":
    main()
