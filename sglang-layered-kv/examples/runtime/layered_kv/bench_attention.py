"""Measure single-layer decode over local KV and real cross-process CUDA IPC KV."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.layered_kv import native

KV_HEADS = 8
QUERY_HEADS = 32
HEAD_DIM = 128
DTYPE = torch.bfloat16
SCALE = 1.0 / math.sqrt(HEAD_DIM)
FUSED_ABLATIONS = {
    "fused-1-fast": {"heads_per_cta": 1, "precise": False},
    "fused-2-fast": {"heads_per_cta": 2, "precise": False},
    "fused-gather4-only": {"transfer": "gather4_only"},
    "fused-bulk": {"transfer": "bulk"},
    "fused-single-stage": {"stages": 1},
}


def export_kv(pipe, owner: int, shape: tuple[int, ...], seed: int) -> None:
    with pipe, torch.cuda.device(owner):
        nbytes = math.prod(shape) * DTYPE.itemsize
        allocation = native.allocate(nbytes, owner)
        allocation.view(DTYPE).view(shape).normal_(
            generator=torch.Generator(device=torch.device("cuda", owner)).manual_seed(
                seed
            )
        )
        torch.cuda.synchronize(owner)
        pipe.send((native.export_handle(allocation), nbytes))
        pipe.recv()


def time_replay(fn, count: int, samples: int, owner_stream=None) -> list[float]:
    # Record repeated operations in a graph to exclude Python submission gaps.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capture_stream = torch.cuda.current_stream()
        if owner_stream is not None:
            owner_stream.wait_stream(capture_stream)
        for index in range(count):
            fn(index)
        if owner_stream is not None:
            capture_stream.wait_stream(owner_stream)
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / count)
    return times


def plan_flashinfer(table: torch.Tensor):
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper

    from sglang.srt.layers.attention.flashinfer_backend import should_use_tensor_core

    batch, length = table.shape
    device = table.device
    wrapper = BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(512 * (1 << 20), device=device, dtype=torch.uint8),
        "NHD",
        backend="fa2",
        use_tensor_cores=should_use_tensor_core(DTYPE, QUERY_HEADS, KV_HEADS),
    )
    wrapper.plan(
        torch.arange(0, (batch + 1) * length, length, dtype=torch.int32, device=device),
        table.flatten(),
        torch.ones(batch, dtype=torch.int32, device=device),
        QUERY_HEADS,
        KV_HEADS,
        HEAD_DIM,
        1,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        sm_scale=SCALE,
    )
    return wrapper


def run_case(args, batch: int, length: int, handle: bytes, peer: torch.Tensor) -> dict:
    device = torch.device("cuda", args.compute)
    _, slices, capacity, _, _ = peer.shape
    local = torch.empty_like(peer)
    local.copy_(peer)
    random_device = torch.Generator(device=device).manual_seed(args.seed)
    q = torch.randn(
        (batch, QUERY_HEADS, HEAD_DIM),
        dtype=DTYPE,
        device=device,
        generator=random_device,
    )
    slots = (
        torch.randperm(capacity - 1, device=device, generator=random_device)[
            : batch * length
        ]
        + 1
        if args.shuffle
        else torch.arange(1, batch * length + 1, device=device)
    )
    table = slots.to(torch.int32).view(batch, length).contiguous()
    rows = torch.arange(batch, dtype=torch.int32, device=device)
    lens = torch.full((batch,), length, dtype=torch.int32, device=device)
    wrapper = plan_flashinfer(table)
    max_seq_len_hint = args.max_seq_len_hint or length
    fused_table = table
    if max_seq_len_hint > length:
        fused_table = torch.zeros(
            (batch, max_seq_len_hint), dtype=torch.int32, device=device
        )
        fused_table[:, :length].copy_(table)
    fused_options = {"transfer": args.transfer, "stages": args.stages}
    if args.heads_per_cta is not None:
        fused_options["heads_per_cta"] = args.heads_per_cta
    if args.precise is not None:
        fused_options["precise"] = args.precise
    local_slices = list(zip(*[tensor.unbind() for tensor in local], strict=True))
    peer_slices = list(zip(*[tensor.unbind() for tensor in peer], strict=True))
    stages = [tuple(torch.empty_like(t) for t in local_slices[0]) for _ in range(2)]
    sorted_slots = slots.sort().values
    gather_rows = native._extension().tma_gather

    def stock(index):
        return wrapper.run(q, local_slices[index % slices])

    def direct(index):
        return wrapper.run(q, peer_slices[index % slices])

    def staged(index):
        source = peer_slices[index % slices]
        target = stages[index % len(stages)]
        for src, dst in zip(source, target, strict=True):
            gather_rows(src, dst, sorted_slots, args.tma_blocks)
        return wrapper.run(q, target)

    def fused(cache, index, **overrides):
        from sglang.kernels.ops.communication.peer_kv_decode import peer_kv_decode

        return peer_kv_decode(
            q,
            *cache[index % slices],
            fused_table,
            rows,
            lens,
            max_seq_len_hint,
            SCALE,
            **(fused_options | overrides),
        )

    k, v = local_slices[0]
    grouped_q = q.view(batch, KV_HEADS, QUERY_HEADS // KV_HEADS, HEAD_DIM).float()
    kv_slots = slots.view(batch, length)
    scores = torch.einsum("bhgd,bthd->bhgt", grouped_q, k[kv_slots].float())
    weights = (scores * SCALE).softmax(dim=-1)
    expected = torch.einsum("bhgt,bthd->bhgd", weights, v[kv_slots].float()).view_as(q)
    results = {}
    methods = {
        "stock": stock,
        "direct": direct,
        "staged": staged,
        "fused": lambda index: fused(peer_slices, index),
        "fused-local": lambda index: fused(local_slices, index),
    }
    for name, options in FUSED_ABLATIONS.items():
        methods[name] = lambda index, opts=options: fused(peer_slices, index, **opts)
    owner_stream = None
    if "owner" in args.modes or "owner-peer" in args.modes:
        owner_device = torch.device("cuda", args.owner)
        owner_kv = (
            native.import_handle(handle, peer.numel() * peer.element_size(), args.owner)
            .view(DTYPE)
            .view_as(peer)
        )
        owner_slices = list(zip(*[tensor.unbind() for tensor in owner_kv], strict=True))
    if "owner" in args.modes:
        owner_stream = torch.cuda.Stream(device=owner_device)
        with torch.cuda.stream(owner_stream):
            owner_wrapper = plan_flashinfer(table.to(owner_device))
            owner_q = torch.empty_like(q, device=owner_device)
        returned = torch.empty_like(q)

        def run_on_owner(index):
            with torch.cuda.stream(owner_stream):
                owner_q.copy_(q, non_blocking=True)
                output = owner_wrapper.run(owner_q, owner_slices[index % slices])
                returned.copy_(output, non_blocking=True)
            return returned

        methods["owner"] = run_on_owner
    if "owner-peer" in args.modes:
        from sglang.srt.mem_cache.layered_kv.owner_flashinfer import OwnerFlashInfer

        pool = SimpleNamespace(
            start_layer=0,
            layer_num=slices,
            owner_kv_buffers=owner_slices.__getitem__,
        )
        owner_peer = OwnerFlashInfer(pool, wrapper._float_workspace_buffer)
        layers = [
            SimpleNamespace(
                layer_id=index,
                scaling=SCALE,
                logit_cap=0.0,
                k_scale_float=None,
                v_scale_float=None,
            )
            for index in range(slices)
        ]
        methods["owner-peer"] = lambda index: owner_peer.forward(
            q, layers[index % slices], wrapper
        )
    for name in args.modes:
        method = methods[name]
        actual = method(0).float()
        delta = (actual - expected).abs()
        torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.02)
        timings = {}
        for cache, fn, count in (
            ("hot", lambda _: method(0), args.repeats),
            ("rotating", method, slices),
        ):
            times = time_replay(
                fn, count, args.samples, owner_stream if name == "owner" else None
            )
            timings[cache] = {
                "median_us": statistics.median(times),
                "samples_us": times,
            }
        results[name] = {
            "max_abs_error": delta.max().item(),
            "rms_error": delta.square().mean().sqrt().item(),
            "timings": timings,
        }
    return {
        "batch": batch,
        "seq_len": length,
        "rotating_slices": slices,
        "rotating_active_bytes": slices
        * 2
        * batch
        * length
        * KV_HEADS
        * HEAD_DIM
        * DTYPE.itemsize,
        "variants": results,
    }


def measure(args, batch: int, length: int) -> dict:
    active_bytes = 2 * batch * length * KV_HEADS * HEAD_DIM * DTYPE.itemsize
    slices = max(2, math.ceil(args.rotating_mib * (1 << 20) / active_bytes))
    capacity = batch * length * (2 if args.shuffle else 1) + 1
    shape = (2, slices, capacity, KV_HEADS, HEAD_DIM)
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    owner_process = context.Process(
        target=export_kv, args=(child, args.owner, shape, args.seed)
    )
    owner_process.start()
    child.close()
    try:
        if not parent.poll(120):
            raise TimeoutError("CUDA IPC owner did not export its allocation")
        handle, nbytes = parent.recv()
        with torch.cuda.device(args.compute):
            peer = (
                native.import_handle(handle, nbytes, args.compute)
                .view(DTYPE)
                .view(shape)
            )
            try:
                result = run_case(args, batch, length, handle, peer)
            finally:
                torch.cuda.synchronize()
                del peer
        parent.send(None)
        owner_process.join(10)
        if owner_process.exitcode != 0:
            raise RuntimeError(f"CUDA IPC owner exited with {owner_process.exitcode}")
        return result
    finally:
        parent.close()
        if owner_process.is_alive():
            owner_process.terminate()
        owner_process.join()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", type=int, default=0)
    parser.add_argument("--compute", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--rotating-mib", type=int, default=256)
    parser.add_argument("--tma-blocks", type=int, default=8)
    parser.add_argument(
        "--transfer", choices=("gather4", "gather4_only", "bulk"), default="gather4"
    )
    parser.add_argument("--stages", type=int, choices=(1, 2), default=2)
    parser.add_argument("--heads-per-cta", type=int, choices=(1, 2))
    parser.add_argument("--precise", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--max-seq-len-hint",
        type=int,
        help="Pad the fused page table and use this static split-planning length",
    )
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=(
            "stock",
            "staged",
            "direct",
            "fused",
            "fused-local",
            *FUSED_ABLATIONS,
            "owner",
            "owner-peer",
        ),
        default=("stock", "staged", "direct", "fused"),
    )
    parser.add_argument(
        "--shape", action="append", nargs=2, type=int, metavar=("BATCH", "LENGTH")
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    shapes = args.shape or ((1, 128), (4, 512), (8, 2048))
    if min(args.samples, args.repeats, args.rotating_mib) <= 0:
        parser.error("Samples, repeats, and rotating MiB must be positive")
    if any(min(batch, length) <= 0 for batch, length in shapes):
        parser.error("Batch sizes and lengths must be positive")
    if args.max_seq_len_hint is not None and args.max_seq_len_hint < max(
        length for _, length in shapes
    ):
        parser.error("--max-seq-len-hint must cover every sequence length")
    if not 1 <= args.tma_blocks <= 256:
        parser.error("--tma-blocks must be in 1..256")
    if args.owner == args.compute or not torch.cuda.can_device_access_peer(
        args.compute, args.owner
    ):
        parser.error("A distinct CUDA IPC owner with peer access is required")
    import flashinfer

    cases = []
    result = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "flashinfer": flashinfer.__version__,
        "owner": [args.owner, torch.cuda.get_device_name(args.owner)],
        "compute": [args.compute, torch.cuda.get_device_name(args.compute)],
        "seed": args.seed,
        "shuffled": args.shuffle,
        "tma_blocks": args.tma_blocks,
        "fused_transfer": args.transfer,
        "fused_stages": args.stages,
        "fused_heads_per_cta": args.heads_per_cta,
        "fused_precise_requested": args.precise,
        "fused_max_seq_len_hint": args.max_seq_len_hint,
        "fused_ablation_overrides": {
            name: FUSED_ABLATIONS[name]
            for name in args.modes
            if name in FUSED_ABLATIONS
        },
        "cases": cases,
    }
    for batch, length in shapes:
        case = measure(args, batch, length)
        cases.append(case)
        print(json.dumps(case), flush=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
