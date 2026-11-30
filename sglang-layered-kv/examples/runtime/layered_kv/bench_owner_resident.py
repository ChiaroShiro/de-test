"""Four primary contexts, two concurrent D graphs, and IPC owner attention mailboxes."""

import argparse
import gzip
import json
import math
import multiprocessing as mp
import statistics
import time
import traceback
from pathlib import Path

import torch

from bench_attention import (
    DTYPE,
    HEAD_DIM,
    KV_HEADS,
    QUERY_HEADS,
    SCALE,
    plan_flashinfer,
)
from sglang.kernels.ops.communication.owner_mailbox import owner_mailbox_submit
from sglang.kernels.ops.communication.peer_kv_decode import peer_kv_decode
from sglang.srt.mem_cache.layered_kv import native
from sglang.srt.mem_cache.layered_kv.owner_resident import (
    MailboxGeometry,
    OwnerArena,
    ResidentGraph,
)


def worker(rank, conn, barrier, args):
    try:
        worker_main(rank, conn, barrier, args)
    except BaseException:
        conn.send(("error", traceback.format_exc()))
        raise
    finally:
        conn.close()


def make_dynamic_wrapper(batch, context, device):
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper

    return BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(64 << 20, dtype=torch.uint8, device=device),
        "NHD",
        backend="fa2",
        use_tensor_cores=True,
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.empty(batch + 1, dtype=torch.int32, device=device),
        paged_kv_indices_buffer=torch.empty(
            batch * context, dtype=torch.int32, device=device
        ),
        paged_kv_last_page_len_buffer=torch.ones(
            batch, dtype=torch.int32, device=device
        ),
    )


def update_dynamic_plan(wrapper, table, lengths):
    indptr = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    flat = torch.cat([table[i, :n] for i, n in enumerate(lengths)])
    wrapper.plan(
        indptr,
        flat,
        torch.ones(len(lengths), dtype=torch.int32),
        QUERY_HEADS,
        KV_HEADS,
        HEAD_DIM,
        1,
        data_type=DTYPE,
        q_data_type=DTYPE,
        sm_scale=SCALE,
    )
    return tuple(wrapper._plan_info)


def summarize_trace(path):
    with gzip.open(path, "rt") as handle:
        events = json.load(handle)["traceEvents"]
    result = {}
    for e in events:
        if e.get("cat") != "kernel" or not e.get("args", {}).get("graph id"):
            continue
        name = e["name"]
        if "owner_mailbox::" in name:
            category = (
                "owner_wait"
                if "wait<(bool)1>" in name or "wait<true>" in name
                else (
                    "requester_wait"
                    if "::wait<" in name
                    else ("submit" if "::submit" in name else "reply")
                )
            )
        elif (
            "BatchPrefillWithPagedKVCacheKernel" in name
            or "BatchDecodeWithPagedKVCacheKernel" in name
        ):
            category = "flashinfer"
        elif "peer_decode::decode" in name:
            category = "fused"
        elif "merge" in name.lower():
            category = "merge"
        else:
            category = "other"
        row = result.setdefault(category, {"count": 0, "total_us": 0.0})
        row["count"] += 1
        row["total_us"] += e["dur"]
    return result


@torch.inference_mode()
def worker_main(rank, conn, barrier, a):
    # Each process opens exactly its own CUDA primary context for launches.
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    d = rank - 2
    layers, b, length = a.layers, a.batch, a.length
    physical_page = a.page_size
    pages_per_request = (length + physical_page - 1) // physical_page
    cap = (b * pages_per_request + 1) * physical_page
    g = MailboxGeometry(layers, 4, b, length, QUERY_HEADS, q_per_layer=a.prebound_q)
    local_only = len(a.modes) == 1 and a.modes[0].startswith("local-")
    shape = (
        (layers, 2, cap, KV_HEADS, HEAD_DIM)
        if local_only
        else (layers // 4, 2, 2, cap, KV_HEADS, HEAD_DIM)
    )
    kv_nbytes = math.prod(shape) * DTYPE.itemsize
    storage = (
        native.allocate(kv_nbytes, rank) if not local_only or d in a.senders else None
    )
    gen = torch.Generator(device=dev)
    local_planes = storage.view(DTYPE).view(shape) if storage is not None else None
    if local_only and d in a.senders:
        for i in range(layers):
            local_planes[i].normal_(generator=gen.manual_seed(a.seed + 2 * i + d))
    elif not local_only:
        for i in range(rank, layers, 4):
            for sender in range(2):
                local_planes[i // 4, sender].normal_(
                    generator=gen.manual_seed(a.seed + 2 * i + sender)
                )
    gen.manual_seed(a.seed + 10000 + rank)
    own_arena = native.allocate(g.nbytes, rank) if d >= 0 and not local_only else None
    if own_arena is not None:
        own_arena.zero_()
    torch.cuda.synchronize(dev)
    conn.send(
        (
            "handles",
            (
                native.export_handle(storage) if not local_only else None,
                native.export_handle(own_arena) if own_arena is not None else None,
            ),
        )
    )
    handles = conn.recv()
    mappings = [
        (
            (storage if i == rank else native.import_handle(handle[0], kv_nbytes, rank))
            .view(DTYPE)
            .view(shape)
            if d >= 0 or i == rank
            else None
        )
        for i, handle in enumerate(handles)
        if not local_only
    ]
    arenas = [
        OwnerArena(
            (
                own_arena
                if sender == d
                else native.import_handle(handles[sender + 2][1], g.nbytes, rank)
            ),
            g,
            benchmark_memops=a.memops,
        )
        for sender in range(2)
        if not local_only
    ]
    timeout_ns = int(a.wait_timeout * 1e9)

    def table_for(sender, rotation=0):
        if a.shuffle:
            rng = torch.Generator().manual_seed(a.seed + 100 + sender)
            ids = torch.randperm(cap // physical_page - 1, generator=rng) + 1
        else:
            ids = torch.arange(1, cap // physical_page)
        page_ids = ids.view(b, pages_per_request).roll(
            rotation % pages_per_request, dims=1
        )
        tokens = page_ids[:, :, None] * physical_page + torch.arange(physical_page)
        return tokens.reshape(b, -1)[:, :length].contiguous().int().to(dev)

    def remotely_served(owner, sender, mode):
        if owner == sender + 2:
            return False
        if mode.startswith("powners-"):
            return owner < 2
        if mode.startswith("paired-"):
            return owner == sender
        return mode.startswith("resident-")

    def backend(mode):
        if mode.endswith("planlocal"):
            return "planlocal"
        return mode.split("-")[-1]

    tables = [table_for(i) for i in range(2)]
    lens = torch.full((b,), length, device=dev, dtype=torch.int32)
    requests = torch.arange(b, dtype=torch.int32, device=dev)
    dplan = None
    signature = None
    active_lengths = [length] * b
    need_plan = any(backend(m) in ("plan", "planlocal") for m in a.modes)
    if d in a.senders:
        if not local_only:
            arenas[d].publish_table(tables[d], requests, lens)
        if need_plan:
            dplan = make_dynamic_wrapper(b, length, dev)
            signature = update_dynamic_plan(dplan, tables[d], active_lengths)
        q = torch.randn(
            layers, b, QUERY_HEADS, HEAD_DIM, dtype=DTYPE, generator=gen, device=dev
        )
        update = torch.randn(
            layers, 2, b, KV_HEADS, HEAD_DIM, dtype=DTYPE, generator=gen, device=dev
        )
        keys, values = update[:, 0], update[:, 1]
        if a.strided_qkv:
            packed = torch.empty(
                layers, b, QUERY_HEADS + 2 * KV_HEADS, HEAD_DIM, dtype=DTYPE, device=dev
            )
            q_view, k_view, v_view = packed.split(
                (QUERY_HEADS, KV_HEADS, KV_HEADS), dim=2
            )
            q_view.copy_(q)
            k_view.copy_(keys)
            v_view.copy_(values)
            q, keys, values = q_view, k_view, v_view
        if a.prebound_q:
            if local_only or not a.combine_append:
                raise ValueError("Prebound Q needs a resident combined-append graph")
            # Upper bound: the synthetic upstream projection already produced
            # each Q in this explicit IPC activation scratch. There is no
            # PyTorch caching-allocator export and no replica of historical KV.
            arenas[d].q[:, :b].copy_(q)
            q = arenas[d].q[:, :b]
        last = tables[d][:, -1].long()
        plane = [
            local_planes[i] if local_only else mappings[i % 4][i // 4, d]
            for i in range(layers)
        ]
        if a.zero_lane:
            for cache in plane:
                cache[:, 0].zero_()
        snapshots = torch.empty_like(q)
        # Compile D-side submit outside the graph without touching live tickets.
        if not local_only:
            dummy = torch.zeros(64, dtype=torch.int32, device=dev)
            owner_mailbox_submit(
                q[0].contiguous(), torch.empty_like(q[0]).contiguous(), dummy
            )
    conn.send(("signature", signature))
    signatures = conn.recv()
    torch.cuda.synchronize(dev)
    barrier.wait()

    owner_graphs, client_graphs = {}, {}
    for mode in a.modes:
        impl = backend(mode)
        for sender, arena in enumerate(arenas):
            if not remotely_served(rank, sender, mode) or sender not in a.senders:
                continue
            key = (impl, sender)
            if key not in owner_graphs:
                # Both D channels share this owner's primary context but
                # have independent streams, tickets, scratch and graph execs.
                flash = plan_flashinfer(tables[sender]) if impl == "flash" else None
                owned = {
                    i: local_planes[i // 4, sender] for i in range(rank, layers, 4)
                }
                owned = {i: (x[0], x[1]) for i, x in owned.items()}
                if impl == "trt":
                    owner_graphs[key] = ResidentGraph.from_trt_pages(
                        arena,
                        rank,
                        b,
                        owned,
                        torch.zeros(128 << 20, dtype=torch.uint8, device=dev),
                        scale=SCALE,
                        timeout_ns=timeout_ns,
                        page_size=physical_page,
                    )
                    continue
                if impl in ("plan", "planlocal"):
                    owner_graphs[key] = ResidentGraph.from_flash_plan(
                        arena,
                        rank,
                        b,
                        owned,
                        signatures[sender + 2],
                        torch.empty(64 << 20, dtype=torch.uint8, device=dev),
                        scale=SCALE,
                        timeout_ns=timeout_ns,
                        localize_plan=impl == "planlocal",
                    )
                    continue
                owner_graphs[key] = ResidentGraph(
                    arena,
                    rank,
                    b,
                    owned,
                    scale=SCALE,
                    timeout_ns=timeout_ns,
                    flashinfer=flash,
                )
        if d not in a.senders:
            continue
        flash = (
            dplan
            if impl in ("plan", "planlocal")
            else (plan_flashinfer(tables[d]) if impl == "flash" else None)
        )
        if impl == "trt":
            from flashinfer.decode import trtllm_batch_decode_with_kv_cache
            from flashinfer.utils import (
                get_device_sm_count,
                get_trtllm_gen_multi_ctas_kv_counter_bytes,
            )

            trt_ws = torch.zeros(128 << 20, dtype=torch.uint8, device=dev)
            trt_lens = torch.empty_like(lens)
            trt_counter = torch.zeros(
                get_trtllm_gen_multi_ctas_kv_counter_bytes(
                    b, QUERY_HEADS, get_device_sm_count(dev)
                ),
                dtype=torch.uint8,
                device=dev,
            )
            blocks = torch.empty((b, pages_per_request), dtype=torch.int32, device=dev)

            def run_trt(qi, cache):
                return trtllm_batch_decode_with_kv_cache(
                    qi,
                    tuple(c.view(-1, physical_page, KV_HEADS, HEAD_DIM) for c in cache),
                    trt_ws,
                    blocks,
                    trt_lens,
                    length,
                    kv_layout="NHD",
                    backend="trtllm-gen",
                    bmm1_scale=SCALE,
                    bmm2_scale=1.0,
                    multi_ctas_kv_counter_buffer=trt_counter,
                )

            blocks.copy_(tables[d][:, ::physical_page] // physical_page)
            trt_lens.copy_(lens)
            run_trt(q[0].contiguous(), plane[rank])
        graph = torch.cuda.CUDAGraph()
        # A local real launch warms the attention specialization, independent
        # of the later remote request/response graph capture.
        if impl == "trt":
            pass
        elif flash is None:
            peer_kv_decode(
                q[0].contiguous(),
                *plane[rank],
                tables[d],
                requests,
                lens,
                length,
                SCALE,
            )
        else:
            flash.run(q[0].contiguous(), (plane[rank][0], plane[rank][1]))
        if (a.zero_lane or a.native_store) and a.append:
            from sglang.kernels.ops.kvcache.kvcache import store_cache

            store_cache(
                keys[0].view(b, -1),
                values[0].view(b, -1),
                plane[rank][0].view(cap, -1),
                plane[rank][1].view(cap, -1),
                last,
                size_limit=cap,
            )
        with torch.cuda.graph(graph):
            if impl == "trt":
                if a.zero_lane:
                    blocks.copy_(
                        torch.where(
                            lens[:, None] > 0,
                            tables[d][:, ::physical_page] // physical_page,
                            0,
                        )
                    )
                    torch.clamp_min(lens, 1, out=trt_lens)
                else:
                    blocks.copy_(tables[d][:, ::physical_page] // physical_page)
                    trt_lens.copy_(lens)
            if mode.startswith(("resident", "powners", "paired")):
                if impl == "trt":
                    arenas[d].publish_pages(tables[d], requests, lens, physical_page)
                elif impl in ("plan", "planlocal"):
                    arenas[d].publish_plan(dplan, b, b * length)
                elif impl == "fused":
                    arenas[d].publish_table(tables[d], requests, lens)
            for i in range(layers):
                cache = plane[i]
                remote = remotely_served(i % 4, d, mode)
                combined = a.combine_append and a.append and remote
                if a.append and not combined:
                    from sglang.kernels.ops.kvcache.kvcache import store_cache

                    if a.zero_lane or a.native_store:
                        store_cache(
                            keys[i].view(b, -1),
                            values[i].view(b, -1),
                            cache[0].view(cap, -1),
                            cache[1].view(cap, -1),
                            last,
                            size_limit=cap,
                        )
                    else:
                        cache[0].index_copy_(0, last, keys[i])
                        cache[1].index_copy_(0, last, values[i])
                if remote:
                    append = (
                        (keys[i], values[i], cache[0], cache[1], last)
                        if combined
                        else None
                    )
                    result = arenas[d].attend(
                        q[i] if combined else q[i].contiguous(),
                        i,
                        i % 4,
                        timeout_ns,
                        append=append,
                    )
                elif impl == "trt":
                    result = run_trt(q[i].contiguous(), cache)
                elif flash is None:
                    result = peer_kv_decode(
                        q[i].contiguous(),
                        *cache,
                        tables[d],
                        requests,
                        lens,
                        length,
                        SCALE,
                    )
                else:
                    result = flash.run(q[i].contiguous(), (cache[0], cache[1]))
                # Same local snapshot cost in every variant; it also checks
                # that a reused per-owner reply slot is consumed in time.
                snapshots[i].copy_(result)
        # Retain FlashInfer's plan and buffers through every graph replay.
        client_graphs[mode] = (
            graph,
            flash if impl != "trt" else (trt_ws, blocks, trt_counter, trt_lens),
        )
    torch.cuda.synchronize(dev)
    barrier.wait()

    result = {}
    direct_references = {}
    for mode in a.modes:
        times, launches = [], []
        trace_stats = None
        impl = backend(mode)
        active_servers = [
            owner_graphs[impl, s] for s in a.senders if remotely_served(rank, s, mode)
        ]
        profile_step = a.warmup + a.samples
        for step in range(profile_step + int(a.trace_dir is not None)):
            profiling = a.trace_dir is not None and step == profile_step
            profile = None
            if profiling:
                profile = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                )
                profile.start()
            if a.ragged and d in a.senders:
                # Lengths and physical page order both change on consecutive
                # replays without a recapture or a different owner's graph.
                if step % 3 == 0:
                    active_lengths = [length] * b
                elif step % 3 == 1:
                    active_lengths = [1 + (31 * i) % length for i in range(b)]
                else:
                    active_lengths = [max(1, length // (i + 2)) for i in range(b)]
                if a.zero_lane and step == a.warmup + a.samples - 1:
                    active_lengths[-1] = 0
                tables[d].copy_(table_for(d, rotation=step + 1))
                if impl in ("plan", "planlocal"):
                    actual_signature = update_dynamic_plan(
                        dplan, tables[d], active_lengths
                    )
                    if actual_signature != signature:
                        raise RuntimeError(
                            f"FA2 graph signature changed: {signature} -> {actual_signature}"
                        )
                lens.copy_(torch.tensor(active_lengths, dtype=torch.int32, device=dev))
                last.copy_(
                    torch.where(
                        lens > 0,
                        tables[d][
                            requests.long(), (lens.long() - 1).clamp_min(0)
                        ].long(),
                        0,
                    )
                )
            for service in active_servers:
                service.arm()
            # CPU synchronization is once per synthetic model step. No
            # host call or rendezvous is performed between model layers.
            barrier.wait()
            if d in a.senders:
                if d == 1 and a.stagger_us:
                    time.sleep(a.stagger_us * 1e-6)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                launched = time.monotonic_ns()
                client_graphs[mode][0].replay()
                end.record()
                end.synchronize()
                if step >= a.warmup and not profiling:
                    times.append(start.elapsed_time(end) * 1000)
                    launches.append(launched)
            for service in active_servers:
                service.stream.synchronize()
            barrier.wait()
            if profiling:
                profile.stop()
                path = a.trace_dir / f"{mode}-gpu{rank}.json.gz"
                profile.export_chrome_trace(str(path))
                trace_stats = summarize_trace(path)
        if d in a.senders:
            max_abs = 0.0
            for i in sorted({0, 1, 2, 3, layers - 1}):
                if a.append:
                    for side, fresh in enumerate((keys[i], values[i])):
                        valid = last != 0
                        torch.testing.assert_close(
                            plane[i][side][last[valid]], fresh[valid], rtol=0, atol=0
                        )
                        if a.zero_lane and plane[i][side][0].count_nonzero().item():
                            raise RuntimeError(
                                "Reserved graph padding slot was modified"
                            )
                ids = tables[d].long()
                expected_keys = plane[i][0][ids].float()
                expected_values = plane[i][1][ids].float()
                qry = q[i].float().view(b, KV_HEADS, QUERY_HEADS // KV_HEADS, HEAD_DIM)
                score = torch.einsum("bhgd,bnhd->bhgn", qry, expected_keys) * SCALE
                score.masked_fill_(
                    torch.arange(length, device=dev)[None, None, None, :]
                    >= lens[:, None, None, None],
                    -float("inf"),
                )
                probability = torch.nan_to_num(score.softmax(-1), nan=0.0)
                expected = torch.einsum(
                    "bhgn,bnhd->bhgd", probability, expected_values
                ).reshape_as(q[i])
                actual = snapshots[i].float()
                torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.025)
                max_abs = max(max_abs, (actual - expected).abs().max().item())
            result[mode] = dict(
                median_us=statistics.median(times),
                samples_us=times,
                launch_ns=launches,
                max_abs=max_abs,
            )
            if impl in ("plan", "planlocal"):
                result[mode]["fa2_signature"] = signature
                result[mode]["kv_chunk_size"] = (
                    dplan._int_workspace_buffer[signature[9] : signature[9] + 4]
                    .view(torch.int32)
                    .item()
                )
            family = "trt" if impl == "trt" else "plan"
            if mode in ("direct-plan", "direct-trt"):
                direct_references[family] = snapshots.clone()
            elif impl in ("plan", "planlocal", "trt") and family in direct_references:
                # Compare only identical backend families on identical physical inputs.
                ref = direct_references[family]
                result[mode][f"bf16_neq_direct_{family}"] = (
                    (snapshots != ref).count_nonzero().item()
                )
                result[mode][f"max_abs_direct_{family}"] = (
                    (snapshots.float() - ref.float()).abs().max().item()
                )
            print(
                f"D{d} {mode}: {statistics.median(times):.2f} us/{layers} layers, max_abs {max_abs:.6g}",
                flush=True,
            )
        if trace_stats is not None:
            result.setdefault(mode, {})["cupti"] = trace_stats
        barrier.wait()
    torch.cuda.synchronize(dev)
    conn.send(("result", result))
    # Keep exporters alive until every real step and numerical oracle is done.
    barrier.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=2, help="requests per active D")
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--page-size", type=int, default=1, choices=[1, 16, 32, 64])
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--stagger-us", type=int, default=0)
    parser.add_argument("--wait-timeout", type=float, default=8.0)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument(
        "--senders", type=int, nargs="+", choices=(0, 1), default=[0, 1]
    )
    parser.add_argument("--append", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--native-store",
        action="store_true",
        help="Use SGLang's single native K/V append on ordinary direct/local layers",
    )
    parser.add_argument(
        "--combine-append",
        action="store_true",
        help="Store authoritative new K/V and publish Q with one launch",
    )
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument(
        "--strided-qkv",
        action="store_true",
        help="Use views of a packed per-token NHD QKV projection",
    )
    parser.add_argument(
        "--prebound-q",
        action="store_true",
        help="Preproduce Q in fixed IPC activation slots; transport upper bound",
    )
    parser.add_argument(
        "--memops",
        action="store_true",
        help="Isolated supervised graph-memop diagnostic; no device deadline",
    )
    parser.add_argument(
        "--ragged",
        action="store_true",
        help="Change true lengths and physical slot order on every replay",
    )
    parser.add_argument(
        "--zero-lane",
        action="store_true",
        help="Replay one genuinely empty lane and check its zero output",
    )
    modes = [
        f"{p}-{k}"
        for p in ("direct", "resident", "powners", "paired")
        for k in ("fused", "flash", "plan")
    ] + [
        "local-flash",
        "local-plan",
        "resident-planlocal",
        "resident-trt",
        "direct-trt",
        "local-trt",
    ]
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=modes,
        default=["direct-flash", "resident-flash", "resident-fused"],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="Trace one additional, untimed step per mode on each performing worker",
    )
    a = parser.parse_args()
    if a.trace_dir:
        a.trace_dir.mkdir(parents=True, exist_ok=True)
    if (
        a.layers < 4
        or a.layers % 4
        or min(a.batch, a.length, a.samples, a.wait_timeout) <= 0
    ):
        parser.error(
            "Require a positive batch/length/sample count, and a multiple of four layers"
        )
    if len(set(a.senders)) != len(a.senders):
        parser.error("A D rank may be selected only once")
    if any(m.startswith("local-") for m in a.modes) and len(a.modes) != 1:
        parser.error(
            "Measure the all-local stock placement independently; do not duplicate authoritative KV"
        )
    if a.ragged and not all(
        m.endswith(("-plan", "-planlocal", "-trt")) for m in a.modes
    ):
        parser.error("The changing-length test requires real dynamic FlashInfer plans")
    if a.zero_lane and (not a.ragged or a.trace_dir):
        parser.error(
            "The empty-lane oracle checks the final ragged replay; do not append a profiling step"
        )
    if a.memops and a.timeout > 60:
        parser.error("The supervised memop diagnostic requires --timeout <=60 seconds")
    if a.page_size == 1 and any(m.endswith("-trt") for m in a.modes):
        parser.error("TRTLLM-Gen requires real physical pages")
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4, timeout=a.timeout)
    jobs, parents = [], []

    def receive(pipe, kind):
        if not pipe.poll(a.timeout):
            raise TimeoutError(f"Owner worker timeout waiting for {kind}")
        stage, value = pipe.recv()
        if stage != kind:
            raise RuntimeError(f"Expected {kind}, received {stage}: {value}")
        return value

    try:
        for rank in range(4):
            p, c = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(rank, c, barrier, a))
            proc.start()
            c.close()
            jobs.append(proc)
            parents.append(p)
        handles = [receive(p, "handles") for p in parents]
        for p in parents:
            p.send(handles)
        signatures = [receive(p, "signature") for p in parents]
        for p in parents:
            p.send(signatures)
        results = [receive(p, "result") for p in parents]
        for proc in jobs:
            proc.join(20)
            if proc.exitcode != 0:
                raise RuntimeError(f"Worker {proc.pid} exit {proc.exitcode}")
        interaction = {}
        if a.senders == [0, 1] or a.senders == [1, 0]:
            for mode in a.modes:
                d0, d1 = results[2][mode], results[3][mode]
                starts = list(zip(d0["launch_ns"], d1["launch_ns"], strict=True))
                spans = [
                    (max(x + 1000 * tx, y + 1000 * ty) - min(x, y)) / 1000
                    for (x, y), tx, ty in zip(
                        starts, d0["samples_us"], d1["samples_us"], strict=True
                    )
                ]
                interaction[mode] = {
                    "actual_cpu_launch_skew_median_us": statistics.median(
                        abs(x - y) / 1000 for x, y in starts
                    ),
                    "host_anchored_pair_makespan_median_us": statistics.median(spans),
                }
        a.output.write_text(
            json.dumps(
                {"args": vars(a), "workers": results, "pair": interaction},
                default=str,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    finally:
        for proc in jobs:
            if proc.is_alive():
                proc.terminate()
        for proc in jobs:
            proc.join(10)
            if proc.is_alive():
                proc.kill()
                proc.join()
        for p in parents:
            p.close()


if __name__ == "__main__":
    main()
