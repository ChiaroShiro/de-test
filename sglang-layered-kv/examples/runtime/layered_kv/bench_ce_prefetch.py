"""Measure two-slot CUDA copy/compute overlap with IPC KV and Qwen3-4B-shaped GEMMs."""

import argparse
import gzip
import json
import math
import multiprocessing
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from bench_attention import (
    DTYPE,
    HEAD_DIM,
    KV_HEADS,
    QUERY_HEADS,
    SCALE,
    export_kv,
    plan_flashinfer,
)
from sglang.kernels.ops.communication.peer_kv_decode import peer_kv_decode
from sglang.srt.mem_cache.layered_kv import native

HIDDEN = 2560
INTERMEDIATE = 9728
Q_WIDTH = QUERY_HEADS * HEAD_DIM
KV_WIDTH = KV_HEADS * HEAD_DIM


def merged_intervals(events):
    result = []
    for start, stop in sorted((e["ts"], e["ts"] + e["dur"]) for e in events):
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], stop)
        else:
            result.append([start, stop])
    return result


def profile_copies(graph, path, plane_bytes, expected_bytes):
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        graph.replay()
        torch.cuda.synchronize()
    profile.export_chrome_trace(str(path))
    with gzip.open(path, "rt") as handle:
        events = json.load(handle)["traceEvents"]
    # All prefetch copies are at least one complete active K or V plane.
    # Small q/activation copies in the computation do not count as prefetch.
    copies = [
        e
        for e in events
        if e.get("cat") == "gpu_memcpy"
        and e.get("args", {}).get("bytes", 0) >= plane_bytes
    ]
    kernels = merged_intervals(e for e in events if e.get("cat") == "kernel")
    transfers = merged_intervals(copies)
    overlap = sum(
        max(0, min(b, d) - max(a, c)) for a, b in transfers for c, d in kernels
    )
    busy = sum(b - a for a, b in transfers)
    nbytes = sum(e["args"]["bytes"] for e in copies)
    return {
        "trace": str(path),
        "large_memcpy_count": len(copies),
        "large_memcpy_bytes": nbytes,
        "expected_bytes_verified": nbytes == expected_bytes,
        "memcpy_names": sorted({e["name"] for e in copies}),
        "memcpy_streams": sorted({e["args"].get("stream") for e in copies}),
        "large_memcpy_busy_us": busy,
        "overlap_with_compute_us": overlap,
        "overlap_fraction": overlap / busy if busy else None,
    }


def measure_graph(graph, iterations, samples):
    times = []
    for _ in range(samples):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        for _ in range(iterations):
            graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 1000 / iterations)
    return times


@torch.inference_mode()
def pipelines(args, peer):
    device = peer.device
    batch, length, layers = args.batch, args.length, args.layers
    active = batch * length
    gen = torch.Generator(device=device).manual_seed(args.seed)
    ids = (
        torch.randperm(args.capacity, device=device, generator=gen)[:active] + 1
        if args.layout == "fragmented"
        else torch.arange(1, active + 1, device=device)
    )
    table = ids.int().view(batch, length).contiguous()
    rows = torch.arange(batch, device=device, dtype=torch.int32)
    lens = torch.full((batch,), length, dtype=torch.int32, device=device)
    latest = table[:, -1].long().contiguous()
    wrapper = plan_flashinfer(table)
    local = peer.clone()
    stages = [torch.empty_like(peer[0]) for _ in range(2)]
    capture_stream, transfer_stream = torch.cuda.Stream(
        device=device
    ), torch.cuda.Stream(device=device)
    ready = [torch.cuda.Event() for _ in range(layers)]
    consumed = [torch.cuda.Event() for _ in range(layers)]

    def weight(n, k):
        return torch.empty(n, k, device=device, dtype=DTYPE).normal_(
            std=1 / math.sqrt(k), generator=gen
        )

    # Different weights for every layer keep the GEMMs' HBM demands in the
    # timed window. These are dense PyTorch GEMMs with synthetic weights.
    weights = [
        (
            weight(Q_WIDTH + 2 * KV_WIDTH, HIDDEN),
            weight(HIDDEN, Q_WIDTH),
            weight(2 * INTERMEDIATE, HIDDEN),
            weight(HIDDEN, INTERMEDIATE),
        )
        for _ in range(layers)
    ]
    initial = torch.randn(batch, HIDDEN, device=device, dtype=DTYPE, generator=gen)

    def copy_layer(i, full):
        dest, src = stages[i % 2], peer[i]
        if full:
            # Both planes are adjacent in the real per-layer IPC shard.
            dest.copy_(src, non_blocking=True)
        else:
            # The synthetic contiguous workload knows its physical active span
            # before capture. Each plane becomes one copy-engine operation.
            for plane in (0, 1):
                dest[plane, 1 : 1 + active].copy_(
                    src[plane, 1 : 1 + active], non_blocking=True
                )

    def run(mode):
        compute = torch.cuda.current_stream(device)
        staged = mode.startswith("ce-")
        overlap = mode.endswith("-overlap")
        full = mode.startswith("ce-full-")
        if overlap:
            transfer_stream.wait_stream(compute)
            with torch.cuda.stream(transfer_stream):
                for i in range(min(layers, 2)):
                    copy_layer(i, full)
                    ready[i].record()

        state = initial
        outputs = []
        for i, (wqkv, wo, wgate, wdown) in enumerate(weights):
            qkv = F.linear(F.rms_norm(state, (HIDDEN,)), wqkv)
            q, k, v = qkv.split((Q_WIDTH, KV_WIDTH, KV_WIDTH), dim=-1)
            q = q.contiguous().view(batch, QUERY_HEADS, HEAD_DIM)
            k = k.reshape(batch, KV_HEADS, HEAD_DIM)
            v = v.reshape(batch, KV_HEADS, HEAD_DIM)
            canonical = local[i] if mode == "local" else peer[i]
            if overlap:
                compute.wait_event(ready[i])
            elif staged:
                copy_layer(i, full)
            cache = stages[i % 2] if staged else canonical
            # A prefetch can run before this layer generates its latest KV.
            # Publish that token to the owner and replace the same staged
            # rows after the copy has completed on the destination stream.
            for plane, updates in ((0, k), (1, v)):
                canonical[plane].index_copy_(0, latest, updates)
                if staged:
                    cache[plane].index_copy_(0, latest, updates)
            if mode == "fused":
                attn = peer_kv_decode(
                    q, cache[0], cache[1], table, rows, lens, length, SCALE
                )
            else:
                attn = wrapper.run(q, (cache[0], cache[1]))
            outputs.append(attn)
            if overlap and i + 2 < layers:
                consumed[i].record(compute)
                with torch.cuda.stream(transfer_stream):
                    transfer_stream.wait_event(consumed[i])
                    copy_layer(i + 2, full)
                    ready[i + 2].record()
            state = state + F.linear(attn.reshape(batch, Q_WIDTH), wo)
            gate, up = F.linear(F.rms_norm(state, (HIDDEN,)), wgate).chunk(2, dim=-1)
            state = state + F.linear(F.silu(gate) * up, wdown)
        if overlap:
            compute.wait_stream(transfer_stream)
        return outputs, state

    torch.cuda.synchronize(device)
    reference_outputs, reference_state = run("local")
    torch.cuda.synchronize(device)
    result = {}
    for mode in args.modes:
        if args.layout == "fragmented" and mode.startswith("ce-active"):
            continue
        with torch.cuda.stream(capture_stream):
            run(mode)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            outputs, state = run(mode)
        graph.replay()
        torch.cuda.synchronize(device)
        observed = outputs + [state]
        reference = reference_outputs + [reference_state]
        max_err = max(
            (a.float() - b.float()).abs().max().item()
            for a, b in zip(observed, reference, strict=True)
        )
        # CE and direct share FlashInfer and math with local. Fused has a
        # different FP32 summation order across several dependent BF16 layers.
        if mode != "fused":
            for a, b in zip(observed, reference, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            for a, b in zip(observed, reference, strict=True):
                torch.testing.assert_close(a.float(), b.float(), rtol=0.04, atol=0.08)
        samples = measure_graph(graph, args.iterations, args.samples)
        entry = {
            "graph_median_us": statistics.median(samples),
            "per_layer_median_us": statistics.median(samples) / layers,
            "graph_samples_us": samples,
            "max_abs_vs_local": max_err,
        }
        if mode.startswith("ce-"):
            plane_bytes = active * KV_WIDTH * DTYPE.itemsize
            rows_copied = args.capacity + 1 if mode.startswith("ce-full") else active
            expected_bytes = layers * 2 * rows_copied * KV_WIDTH * DTYPE.itemsize
            entry["bytes_per_graph"] = expected_bytes
            if args.trace_dir:
                path = args.trace_dir / f"{args.layout}-{args.capacity}-{mode}.json.gz"
                entry["cupti"] = profile_copies(
                    graph, path, plane_bytes, expected_bytes
                )
        result[mode] = entry
        print(mode, json.dumps(entry), flush=True)
        del graph, outputs, state, observed
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", type=int, default=0)
    parser.add_argument("--compute", type=int, default=2)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--capacity", type=int, default=16384)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--layout", choices=("contiguous", "fragmented"), default="contiguous"
    )
    modes = (
        "local",
        "direct",
        "fused",
        "ce-active-serial",
        "ce-active-overlap",
        "ce-full-serial",
        "ce-full-overlap",
    )
    parser.add_argument("--modes", choices=modes, nargs="+", default=modes)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        min(args.batch, args.length, args.layers, args.iterations, args.samples) < 1
        or args.batch * args.length > args.capacity
    ):
        parser.error(
            "Positive batch/length/layers/samples required, and active slots must fit capacity"
        )
    if args.owner == args.compute or not torch.cuda.can_device_access_peer(
        args.compute, args.owner
    ):
        parser.error("Two distinct CUDA devices with peer access required")
    if args.trace_dir:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    shape = (args.layers, 2, args.capacity + 1, KV_HEADS, HEAD_DIM)
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    owner = context.Process(
        target=export_kv, args=(child, args.owner, shape, args.seed)
    )
    owner.start()
    child.close()
    try:
        if not parent.poll(180):
            raise TimeoutError("CUDA IPC owner did not export its allocation")
        handle, nbytes = parent.recv()
        with torch.cuda.device(args.compute):
            peer = (
                native.import_handle(handle, nbytes, args.compute)
                .view(DTYPE)
                .view(shape)
            )
            try:
                result = pipelines(args, peer)
            finally:
                torch.cuda.synchronize()
                del peer
        parent.send(None)
        owner.join(15)
        if owner.exitcode != 0:
            raise RuntimeError(f"CUDA IPC owner exited with status {owner.exitcode}")
    finally:
        parent.close()
        if owner.is_alive():
            owner.terminate()
        owner.join()
    output = {
        "args": vars(args),
        "model_window": "Qwen3-4B shapes, synthetic BF16 weights, RMSNorm/QKV/self-attention/O/SwiGLU/down, no RoPE",
        "gpu": torch.cuda.get_device_name(args.compute),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "variants": result,
    }
    args.output.write_text(
        json.dumps(output, indent=2, default=str) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
