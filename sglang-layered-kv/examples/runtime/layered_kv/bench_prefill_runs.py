"""Measure prefill prefix attention over contiguous runs of actual IPC-mapped KV."""

import argparse
import json
import math
import multiprocessing as mp
import statistics
from collections import Counter
from pathlib import Path

import torch

from bench_attention import (
    DTYPE,
    HEAD_DIM,
    KV_HEADS,
    QUERY_HEADS,
    SCALE,
    export_kv,
)
from sglang.srt.mem_cache.layered_kv import native


def time_on_device(operation, iterations, samples, dev):
    # torch.cuda.graph's implicit capture stream is a process-wide cached
    # stream and can belong to the previous GPU in the same-owner control.
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for index in range(iterations):
            operation(index)
    graph.replay()
    torch.cuda.synchronize(dev)
    values = []
    for _ in range(samples):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        begin.record(torch.cuda.current_stream(dev))
        graph.replay()
        end.record(torch.cuda.current_stream(dev))
        end.synchronize()
        values.append(begin.elapsed_time(end) * 1000 / iterations)
    return values


def profile_call(impl, directory, label, device):
    from torch.profiler import ProfilerActivity, profile

    directory.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        impl(0)
        torch.cuda.synchronize(device)
    path = directory / f"{label}.json"
    trace.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    counts = Counter(
        e["name"]
        for e in events
        if e.get("cat") == "kernel" and e.get("args", {}).get("device") == device.index
    )
    if not counts:
        raise RuntimeError(f"CUPTI recorded no kernels on {device}")
    return {"trace": str(path), "kernel_launches": dict(counts), "gpu": device.index}


def reference(q, keys, values, rows):
    # FP32 online softmax on chronological rows. Even the oracle holds at
    # most 256 remote KV rows locally. The model data paths do not copy KV.
    group = QUERY_HEADS // KV_HEADS
    shape = (q.shape[0], KV_HEADS, group)
    max_logit = torch.full(shape, -torch.inf, dtype=torch.float32, device=q.device)
    mass = torch.zeros_like(max_logit)
    accum = torch.zeros((*shape, HEAD_DIM), dtype=torch.float32, device=q.device)
    query = q.reshape(*shape, HEAD_DIM).float()
    for row_tile in rows.split(256):
        keys_tile = keys[row_tile].float()
        values_tile = values[row_tile].float()
        for start in range(0, len(q), 64):
            part = slice(start, start + 64)
            scores = torch.einsum("qhgd,nhd->qhgn", query[part], keys_tile) * SCALE
            maximum = torch.maximum(max_logit[part], scores.amax(-1))
            old_weight = torch.exp(max_logit[part] - maximum)
            weights = torch.exp(scores - maximum[..., None])
            accum[part].mul_(old_weight[..., None]).add_(
                torch.einsum("qhgn,nhd->qhgd", weights, values_tile)
            )
            mass[part].mul_(old_weight).add_(weights.sum(-1))
            max_logit[part].copy_(maximum)
    result = (accum / mass[..., None]).view(-1, QUERY_HEADS, HEAD_DIM)
    lse = ((max_logit + mass.log()) * math.log2(math.e)).view(-1, QUERY_HEADS)
    return result, lse


def run(args, mapping):
    import flashinfer
    from flashinfer import (
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
    )

    dev = torch.device("cuda", args.compute)
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    q = torch.randn(
        args.queries, QUERY_HEADS, HEAD_DIM, dtype=DTYPE, device=dev, generator=gen
    )

    def device_i32(x):
        return torch.tensor(x, device=dev, dtype=torch.int32)

    workspace = torch.empty(128 << 20, device=dev, dtype=torch.uint8)
    cases = []
    for count in args.runs:
        length = args.prefix // count
        # Reverse the order of disjoint physically continuous runs. Prefix
        # attention is noncausal, but rows and K/V pairing still must agree.
        spans = [(i * (length + 16), length) for i in reversed(range(count))]
        rows = torch.cat(
            [torch.arange(start, start + n, device=dev) for start, n in spans]
        )
        paged = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
        paged.plan(
            device_i32([0, args.queries]),
            device_i32([0, args.prefix]),
            rows.int(),
            device_i32([1]),
            QUERY_HEADS,
            KV_HEADS,
            HEAD_DIM,
            1,
            q_data_type=DTYPE,
            kv_data_type=DTYPE,
            causal=False,
            sm_scale=SCALE,
        )
        ragged = BatchPrefillWithRaggedKVCacheWrapper(
            workspace, "NHD", backend="cutlass"
        )
        ragged.plan(
            device_i32([0, args.queries]),
            device_i32([0, length]),
            QUERY_HEADS,
            KV_HEADS,
            HEAD_DIM,
            q_data_type=DTYPE,
            kv_data_type=DTYPE,
            causal=False,
            sm_scale=SCALE,
        )

        def via_paged(index):
            k, v = mapping[0, index], mapping[1, index]
            return paged.run(q, (k, v), return_lse=True)

        def via_runs(index):
            k, v = mapping[0, index], mapping[1, index]
            merged = None
            for start, n in spans:
                part = ragged.run(
                    q, k.narrow(0, start, n), v.narrow(0, start, n), return_lse=True
                )
                merged = (
                    part if merged is None else flashinfer.merge_state(*merged, *part)
                )
            return merged

        expected, lse = reference(q, mapping[0, 0], mapping[1, 0], rows)
        record = {"physical_runs": count, "tokens_per_run": length, "variants": {}}
        for name, impl in (("paged_fa2", via_paged), ("ragged_cutlass_runs", via_runs)):
            result, result_lse = impl(0)
            delta = result.float() - expected
            observed = {
                "max_abs": delta.abs().max().item(),
                "relative_rms": (delta.norm() / expected.norm()).item(),
                "max_lse_error": (result_lse.float() - lse).abs().max().item(),
            }
            if observed["relative_rms"] >= 0.008 or observed["max_lse_error"] >= 0.08:
                raise AssertionError(
                    (
                        name,
                        observed,
                        "LSE/first reference",
                        result_lse.flatten()[:3],
                        lse.flatten()[:3],
                    )
                )
            record["variants"][name] = {"accuracy": observed}
            for layout, nslices in (("hot", 1), ("rotating", args.slices)):
                times = time_on_device(
                    lambda i: impl(i % nslices), args.slices, args.samples, dev
                )
                record["variants"][name][layout] = {
                    "median_us": statistics.median(times),
                    "samples_us": times,
                }
            if args.trace_dir:
                record["variants"][name]["cupti"] = profile_call(
                    impl, args.trace_dir, f"gpu{args.compute}-{name}-{count}runs", dev
                )
        cases.append(record)
        print(json.dumps(record), flush=True)
    return {
        "torch": torch.__version__,
        "flashinfer": flashinfer.__version__,
        "compute_gpu": args.compute,
        "physical_kv_gpu": args.owner,
        "queries": args.queries,
        "prefix_tokens": args.prefix,
        "kv_heads": KV_HEADS,
        "query_heads": QUERY_HEADS,
        "head_dim": HEAD_DIM,
        "dtype": str(DTYPE),
        "rotating_slices": args.slices,
        "effective_kv_bytes_per_layer": 2 * args.prefix * KV_HEADS * HEAD_DIM * 2,
        "cases": cases,
    }


def export_with_local_control(pipe, args, shape):
    # Execute the local comparison on the original CUDA allocation in the
    # exporting context, just as stock uses its own locally allocated cache.
    # The prefix has exactly one allocation throughout the entire experiment.
    with pipe, torch.cuda.device(args.owner):
        torch.set_float32_matmul_precision("highest")
        allocation = native.allocate(math.prod(shape) * DTYPE.itemsize, args.owner)
        local = allocation.view(DTYPE).view(shape)
        local.normal_(
            generator=torch.Generator(device=local.device).manual_seed(args.seed)
        )
        torch.cuda.synchronize(args.owner)
        pipe.send((native.export_handle(allocation), allocation.nbytes))
        if pipe.recv() == "local":
            local_args = argparse.Namespace(**{**vars(args), "compute": args.owner})
            pipe.send(run(local_args, local))
            pipe.recv()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=2048)
    parser.add_argument("--prefix", type=int, default=6144)
    parser.add_argument("--runs", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--slices", type=int, default=8)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--owner", type=int, default=0)
    parser.add_argument("--compute", type=int, default=2)
    parser.add_argument(
        "--same-owner-control",
        action="store_true",
        help="Also execute the same kernels on the physical KV owner, using the same allocation",
    )
    parser.add_argument("--seed", type=int, default=1817)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="Record one CUPTI invocation per variant outside all timing samples",
    )
    args = parser.parse_args()
    if (
        min(args.queries, args.prefix, args.slices, args.samples, *args.runs) < 1
        or any(args.prefix % r for r in args.runs)
        or args.owner == args.compute
    ):
        parser.error(
            "Choose distinct GPUs, positive geometry and equal-length prefix runs"
        )
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    shape = (
        2,
        args.slices,
        args.prefix + 16 * (max(args.runs) - 1),
        KV_HEADS,
        HEAD_DIM,
    )
    proc = (
        ctx.Process(target=export_with_local_control, args=(child, args, shape))
        if args.same_owner_control
        else ctx.Process(target=export_kv, args=(child, args.owner, shape, args.seed))
    )
    proc.start()
    child.close()
    try:
        torch.cuda.set_device(args.compute)
        torch.set_float32_matmul_precision("highest")
        handle, nbytes = parent.recv()
        mapping = (
            native.import_handle(handle, nbytes, args.compute).view(DTYPE).view(shape)
        )
        result = run(args, mapping)
        torch.cuda.synchronize(args.compute)
        del mapping
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        if args.same_owner_control:
            parent.send("local")
            result["same_owner_control"] = parent.recv()
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        try:
            parent.send("done")
        except (BrokenPipeError, EOFError):
            pass
        parent.close()
        proc.join()


if __name__ == "__main__":
    main()
