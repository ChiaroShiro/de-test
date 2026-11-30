"""Exercise layer placement and P→D page handoff on four peer-accessible GB200s.

Run with PYTHONPATH=python python test/manual/kv_transfer/check_layered_pd_handoff.py.
Use --decode-attention to select a remote reader or an owner-side FlashInfer plan.
"""

import argparse
import json
import math
import multiprocessing as mp
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def serve(config_path):
    from cuda.bindings import runtime

    from sglang.srt.mem_cache.layered_kv.config import load_config
    from sglang.srt.mem_cache.layered_kv.service import MemoryService

    class CheckedMemoryService(MemoryService):
        def _allocate(self):
            super()._allocate()
            # cudaPointerGetAttributes on a CUDA IPC import can identify the
            # importing device. Inspect the original cudaMalloc on the broker.
            for allocation, owner in zip(self.allocations, self.response["owners"]):
                device = self.config.devices[owner]
                with torch.cuda.device(device):
                    err, attr = runtime.cudaPointerGetAttributes(allocation.data_ptr())
                assert (
                    err == runtime.cudaError_t.cudaSuccess and attr.device == device
                ), f"Owner GPU {device}: CUDA reported error {err}, device {attr.device}"

    CheckedMemoryService(load_config(config_path)).run()


def samples(prefill_rank, layer_id, device, tokens=7):
    gen = torch.Generator().manual_seed(501 + 10 * prefill_rank + layer_id)
    k, v = torch.randn(2, tokens, 2, 128, generator=gen).to(device, torch.bfloat16)
    q = torch.randn(1, 4, 128, generator=gen).to(device, torch.bfloat16)
    return q, k, v


def check_layout(pool):
    for layer, mapping in enumerate(pool._connection._mappings):
        cursor = mapping.data_ptr()
        if pool._connection.config.prefill_handoff == "direct":
            k, v = pool.role_buffers("decode_all", 0)
            for plane_no, plane in enumerate((k[layer], v[layer])):
                assert plane.data_ptr() == cursor
                for rank in range(2):
                    fragment = pool.role_buffers("decode", rank)[plane_no][layer]
                    assert fragment.data_ptr() == cursor and fragment.is_contiguous()
                    cursor += fragment.nbytes
            assert cursor == mapping.data_ptr() + mapping.nbytes
            continue
        for role in ("prefill", "decode"):
            for rank in range(2):
                for planes in pool.role_buffers(role, rank):
                    view = planes[layer]
                    assert view.device == mapping.device and view.is_contiguous()
                    assert view.data_ptr() == cursor
                    cursor += view.nbytes
        assert cursor == mapping.data_ptr() + mapping.nbytes


def prefill(pool, table, layers, dest_pages):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    device = pool.device
    page_size = pool.page_size
    count = page_size + 2
    slots = torch.cat(
        (
            torch.arange(4 * page_size, 5 * page_size),
            torch.arange(page_size, page_size + 2),
        )
    ).to(device)
    producer, sender = (torch.cuda.Stream(device=device) for _ in range(2))
    table[1, :count] = slots.int()
    producer.wait_stream(torch.cuda.current_stream(device))
    if pool.direct_prefill:
        pool.prefill_leases.register(
            "live", 101, 1 - pool.replica_rank, np.asarray(dest_pages), count
        )
    for start, end, src, dst in (
        (0, page_size, 4, dest_pages[0]),
        (page_size, count, 1, dest_pages[1]),
    ):
        with torch.cuda.stream(producer):
            batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                req_pool_indices=torch.tensor([1], device=device),
                seq_lens_cpu=torch.tensor([end]),
                extend_prefix_lens_cpu=[start],
                extend_seq_lens_cpu=[end - start],
                rids=["live"],
            )
            if pool.direct_prefill:
                prefix_indices = pool.prefill_leases.plan(batch, use_ragged=True)
            for layer in layers:
                _, k, v = samples(pool.replica_rank, layer.layer_id, device, count + 1)
                with pool.layer_scope(layer, batch):
                    if pool.direct_prefill:
                        resident_keys, _ = pool.get_kv_buffer(layer.layer_id)
                        torch.testing.assert_close(
                            resident_keys[prefix_indices.long()],
                            k[:start],
                            rtol=0,
                            atol=0,
                        )
                    pool.set_kv_buffer(
                        layer, slots[start:end], k[start:end], v[start:end]
                    )
        # No producer synchronize: the serving handoff must wait for owner writes.
        with torch.cuda.stream(sender):
            if pool.direct_prefill:
                if end == count:
                    pool.prefill_leases.complete(101)
                    pool.prefill_leases.release("live")
            else:
                pool.copy_pages_to_decode(
                    np.array([src]), np.array([dst]), 1 - pool.replica_rank, end - start
                )
        sender.synchronize()
    if pool.direct_prefill:
        # A late abort racing plan cannot release the old D slots until all
        # layers drain. The next request can reuse exactly the same pages.
        leases = pool.prefill_leases
        leases.register("aborted", 103, pool.replica_rank, np.array([4]), 1)
        batch.rids, batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu = (
            ["aborted"],
            [0],
            [1],
        )
        leases.plan(batch, True)
        leases.cancel(103)
        assert not leases.drained(103)
        for layer in layers:
            with pool.layer_scope(layer, batch):
                assert not leases.drained(103)
                _, k, v = samples(pool.replica_rank, layer.layer_id, device)
                pool.set_kv_buffer(layer, slots[:1], k[:1], v[:1])
        assert leases.drained(103)
        leases.release("aborted")
        leases.register("replacement", 104, pool.replica_rank, np.array([4]), 1)
        batch.rids = ["replacement"]
        leases.plan(batch, True)
        for layer in layers:
            with pool.layer_scope(layer, batch):
                _, k, v = samples(pool.replica_rank, layer.layer_id, device)
                pool.set_kv_buffer(
                    layer, slots[:1], torch.ones_like(k[:1]), torch.ones_like(v[:1])
                )
        leases.complete(104)
        leases.release("replacement")
        assert torch.all(
            pool.role_buffers("decode", pool.replica_rank)[0][0][4 * page_size] == 1
        )
        check_mixed_destinations(pool, layers)


def check_mixed_destinations(pool, layers):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    # Each P worker writes one request to each D replica in a single batch.
    # Use a distinct page per P, separate from the handoff and abort fixtures.
    p = pool.replica_rank
    lease0, lease1 = (f"mixed-{p}-{d}" for d in range(2))
    rooms = (201, 202)
    page = 1 if p == 0 else 5
    leases = pool.prefill_leases
    for d, rid in enumerate((lease0, lease1)):
        leases.register(rid, rooms[d], d, np.array([page]), 1)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        rids=[lease0, lease1],
        extend_prefix_lens_cpu=[0, 0],
        extend_seq_lens_cpu=[1, 1],
    )
    leases.plan(batch, use_ragged=False)
    dummy = torch.zeros(2, dtype=torch.int64, device=pool.device)
    for layer in layers:
        kv = torch.empty(2, 2, 128, dtype=torch.bfloat16, device=pool.device)
        kv[0].fill_(7 + p)
        kv[1].fill_(17 + p)
        with pool.layer_scope(layer, batch):
            pool.set_kv_buffer(layer, dummy, kv, kv)
    for d, rid in enumerate((lease0, lease1)):
        leases.complete(rooms[d])
        for tensor in pool.role_buffers("decode", d)[0]:
            assert (tensor[page * pool.page_size] == 7 + 10 * d + p).all().item()
        leases.release(rid)


def allocate_decode_rows(pool):
    """Obtain reordered pages and append the new token using the real serving allocator."""
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

    size = pool.page_size
    allocator = PagedTokenToKVPoolAllocator(
        pool.size, size, pool.dtype, pool.device, pool, need_sort=True
    )
    allocator.alloc(size)  # Keep page 1 busy.
    second = allocator.alloc(size)

    def extend(prefix, length, last):
        old, new = (torch.tensor([n], dtype=torch.int64) for n in (prefix, length))
        return allocator.alloc_extend(
            old.to(pool.device), old, new.to(pool.device), new, last, length - prefix
        )

    first = extend(0, size, torch.tensor([-1], device=pool.device))
    spare = allocator.alloc(allocator.available_size())
    allocator.free(second)
    tail = extend(size, size + 2, first[-1:])
    allocator.free(spare)
    new_len = torch.tensor([size + 3])
    latest = allocator.alloc_decode(new_len.to(pool.device), new_len, tail[-1:])
    assert (
        first[0].item() == size * 3
        and tail[0].item() == size * 2
        and latest.item() == tail[-1].item() + 1
    )
    return torch.cat([first, tail, latest])


def decode(pool, table, layers, profile_dir, allocated_rows):
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper
    from sglang.srt.layers.attention.flashinfer_backend import (
        DecodeMetadata,
        FlashInferAttnBackend,
    )
    from sglang.srt.mem_cache.layered_kv.owner_flashinfer import OwnerFlashInfer
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    device = pool.device
    # D's page order differs from P's. Publish one whole page and two
    # valid rows of the second; the next decode row is in its unused tail.
    page_size = pool.page_size
    count = page_size + 2
    next_slot = 2 * page_size + 2
    slots = allocated_rows.int()
    table[1, : count + 1] = slots
    lengths = torch.tensor([count + 1], device=device, dtype=torch.int64)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        seq_lens=lengths,
        seq_lens_cpu=lengths.cpu(),
        max_seq_len_host=None,
        req_pool_indices=torch.tensor([1], device=device),
        out_cache_loc=slots[-1:].long(),
        out_cache_loc_is_physical=True,
    )
    workspace = torch.empty(64 << 20, dtype=torch.uint8, device=device)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", backend="fa2", use_tensor_cores=bool(pool.owner_decode_layers)
    )
    wrapper.plan(
        torch.tensor([0, count + 1], device=device, dtype=torch.int32),
        slots,
        torch.ones(1, device=device, dtype=torch.int32),
        4,
        2,
        128,
        1,
        data_type=torch.bfloat16,
        q_data_type=torch.bfloat16,
    )
    # Real backend forward and metadata, model weights and HTTP queues unnecessary here.
    backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
    backend.token_to_kv_pool = pool
    backend.kv_cache_quant_method = pool.get_kv_cache_quant_method()
    backend.decode_uses_dequant_workspace = False
    backend.num_wrappers = 1
    backend.forward_metadata = DecodeMetadata([wrapper])
    backend.fused_peer_layers = pool.fused_decode_layers
    backend.resident_decode = None
    backend._page_layout_probe = None
    backend.owner_decode = (
        OwnerFlashInfer(pool, workspace, layer_ids=pool.owner_decode_layers)
        if pool.owner_decode_layers
        else None
    )
    max_abs = 0.0
    for layer in layers:
        q, k, v = samples(1 - pool.replica_rank, layer.layer_id, device, count + 1)
        for cache, expected in (
            (pool.k_buffer[layer.layer_id], k),
            (pool.v_buffer[layer.layer_id], v),
        ):
            torch.testing.assert_close(
                cache[slots[:-1].long()], expected[:count], rtol=0, atol=0
            )
            assert (cache[next_slot : 3 * page_size] == -77).all().item()
        with pool.layer_scope(layer, batch):
            actual = backend.forward_decode(q, k[-1:], v[-1:], layer, batch)
        keys = k.transpose(0, 1).repeat_interleave(2, 0).float()
        values = v.transpose(0, 1).repeat_interleave(2, 0).float()
        scores = torch.einsum("hd,hnd->hn", q[0].float(), keys) * layer.scaling
        ref = torch.einsum("hn,hnd->hd", scores.softmax(1), values)
        actual = actual.reshape_as(ref).float()
        max_abs = max(max_abs, (actual - ref).abs().max().item())
        torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.01)
        torch.testing.assert_close(
            pool.v_buffer[layer.layer_id][next_slot], v[-1], rtol=0, atol=0
        )
    if pool._connection.config.decode_cuda_graph:
        max_abs = max(
            max_abs, check_graph_replay(pool, table, layers, backend, profile_dir)
        )
    print(
        f"decode DP{pool.replica_rank}: max abs error against FP32 = {max_abs:.6g}",
        flush=True,
    )


def check_graph_replay(pool, table, layers, backend, profile_dir):
    """Replay one B=2 graph with changed request IDs, lengths, slots and padding."""
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper
    from sglang.srt.layers.attention.flashinfer_backend import DecodeMetadata
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    device = pool.device
    generator = torch.Generator(device=device).manual_seed(713 + pool.replica_rank)

    def random(shape):
        return torch.randn(
            shape, dtype=torch.bfloat16, device=device, generator=generator
        )

    context = table.shape[1]
    if pool.page_size == 16:
        pages = (
            torch.randperm(2 * context // 16, generator=generator, device=device) + 1
        )
        table[1:3] = (
            (pages[:, None] * 16 + torch.arange(16, device=device))
            .reshape(2, context)
            .int()
        )
    else:
        table[1:3] = (
            (torch.randperm(2 * context, generator=generator, device=device) + 1)
            .reshape(2, context)
            .int()
        )
    q, k, v = random((4, 2, 4, 128)), random((4, 2, 2, 128)), random((4, 2, 2, 128))
    keys, values = [], []
    for k_cache, v_cache in zip(pool.k_buffer, pool.v_buffer):
        for cache, reference in ((k_cache, keys), (v_cache, values)):
            seed = random(cache.shape)
            seed[0].fill_(-77)
            cache.copy_(seed)
            reference.append(seed)

    # SGLang's graph buffers live at fixed addresses; req/slot 0 are padding.
    def long_buf():
        return torch.zeros(2, device=device, dtype=torch.int64)

    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        seq_lens=long_buf(),
        seq_lens_cpu=torch.ones(2, dtype=torch.int64),
        req_pool_indices=long_buf(),
        out_cache_loc=long_buf(),
        out_cache_loc_is_physical=True,
        max_seq_len_host=None,
    )
    wrapper = None
    if len(pool.fused_decode_layers) != len(layers):

        def indices(n):
            return torch.empty(n, dtype=torch.int32, device=device)

        wrapper = BatchDecodeWithPagedKVCacheWrapper(
            torch.empty(64 << 20, dtype=torch.uint8, device=device),
            "NHD",
            backend="fa2",
            use_cuda_graph=True,
            use_tensor_cores=bool(pool.owner_decode_layers),
            paged_kv_indptr_buffer=indices(3),
            paged_kv_indices_buffer=indices(2 * context),
            paged_kv_last_page_len_buffer=indices(2),
        )
    backend.forward_metadata = DecodeMetadata([wrapper] if wrapper is not None else [])

    def prepare(rows, lengths):
        batch.req_pool_indices.copy_(torch.tensor(rows, device=device))
        batch.seq_lens.copy_(torch.tensor(lengths, device=device))
        batch.out_cache_loc.copy_(table[batch.req_pool_indices, batch.seq_lens - 1])
        if wrapper is not None:
            wrapper.plan(
                torch.tensor(
                    [0, lengths[0], sum(lengths)], dtype=torch.int32, device=device
                ),
                torch.cat([table[row, :n] for row, n in zip(rows, lengths)]),
                torch.ones(2, dtype=torch.int32, device=device),
                4,
                2,
                128,
                1,
                data_type=torch.bfloat16,
                q_data_type=torch.bfloat16,
            )

    def step():
        outputs = []
        for i, layer in enumerate(layers):
            with pool.layer_scope(layer, batch):
                outputs.append(backend.forward_decode(q[i], k[i], v[i], layer, batch))
        return outputs

    prepare((0, 0), (1, 1))
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        step()
        step()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = step()
    max_abs = 0.0
    for rows, lengths in (((1, 0), (193, 1)), ((2, 1), (129, 255)), ((1, 2), (3, 17))):
        prepare(rows, lengths)
        graph.replay()
        for i, output in enumerate(outputs):
            assert (pool.v_buffer[i][0] == -77).all().item()
            for lane, (row, n) in enumerate(zip(rows, lengths)):
                if row == 0:
                    continue
                ids = table[row, :n].long()
                keys[i][ids[-1]] = k[i, lane]
                values[i][ids[-1]] = v[i, lane]
                hist_k, hist_v = (
                    plane[ids].transpose(0, 1).repeat_interleave(2, 0).float()
                    for plane in (keys[i], values[i])
                )
                scores = torch.einsum(
                    "hd,hnd->hn", q[i, lane].float(), hist_k
                ) / math.sqrt(128)
                expected = torch.einsum("hn,hnd->hd", scores.softmax(1), hist_v)
                actual = output[lane].view_as(expected).float()
                max_abs = max(max_abs, (actual - expected).abs().max().item())
                torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.01)
    if profile_dir is not None:
        # Use a ragged batch with both lanes active, and profile a separate
        # replay after all FP32 comparisons and lazy compilation have finished.
        prepare((2, 1), (129, 255))
        check_replay_dispatch(pool, graph, profile_dir)
    return max_abs


def check_replay_dispatch(pool, graph, profile_dir):
    from torch.profiler import ProfilerActivity, profile

    home = torch.device(pool.device).index
    torch.cuda.synchronize(home)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        graph.replay()
        torch.cuda.synchronize(home)
    path = profile_dir / f"decode-dp{pool.replica_rank}.json"
    trace.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    observed = []
    for event in sorted(
        (e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]
    ):
        name = event["name"]
        if "sglang::peer_decode::decode<" in name:
            kernel = "fused"
        elif (
            "flashinfer::BatchDecodeWithPagedKVCacheKernel" in name
            or "flashinfer::BatchPrefillWithPagedKVCacheKernel" in name
        ):
            kernel = "flashinfer"
        else:
            continue
        observed.append((kernel, int(event["args"]["device"])))

    cfg = pool._connection.config
    owners = [cfg.devices[i] for i in cfg.owners(pool.layer_num)]
    expected = []
    for owner in owners:
        mode = cfg.decode_attention
        fused = mode == "fused_all" or (mode == "fused" and owner != home)
        runs_on_owner = mode == "owner" or (
            mode == "owner_paired" and owner == cfg.devices[pool.replica_rank]
        )
        expected.append(
            ("fused" if fused else "flashinfer", owner if runs_on_owner else home)
        )
    assert (
        observed == expected
    ), f"dispatch in {path}: got {observed}, expected {expected}"
    print(
        f"CUPTI DP{pool.replica_rank}: layer owners {owners}, "
        f"observed attention kernel/device {observed}, trace {path}",
        flush=True,
    )


def check_owner_views(pool):
    keys, values = pool.role_buffers("decode")
    for layer in range(pool.layer_num):
        owner = pool._connection.config.devices[pool._connection.owners[layer]]
        k_owner, v_owner = pool.owner_kv_buffers(layer)
        for local, same_plane in ((keys[layer], k_owner), (values[layer], v_owner)):
            assert same_plane.device.index == owner
            # A local-context write and an owner-context write hit the exact
            # same replica slice. Keep the canary outside the live P/D pages.
            local[0].fill_(13)
            torch.cuda.synchronize(local.device)
            assert (same_plane[0] == 13).all().item()
            same_plane[0].fill_(-77)
            torch.cuda.synchronize(same_plane.device)
            assert (local[0] == -77).all().item()


def worker(index, config_path, barrier, destinations, check_owner, profile_dir):
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.layered_kv.config import load_config
    from sglang.srt.mem_cache.layered_kv.pool import LayeredKVPool
    from sglang.srt.mem_cache.common import kv_to_page_indices

    cfg = load_config(config_path)
    device = torch.device("cuda", cfg.devices[index])
    torch.cuda.set_device(device)
    role = "prefill" if index < 2 else "decode"
    table = torch.zeros(
        (3, 256 if cfg.decode_cuda_graph else max(12, cfg.page_size + 3)),
        dtype=torch.int32,
        device=device,
    )
    pool = LayeredKVPool(
        cfg.capacity(role),
        cfg.page_size,
        torch.bfloat16,
        2,
        128,
        4,
        str(device),
        False,
        layered_kv_config=config_path,
        role=role,
        replica_rank=index % 2,
        req_to_token_pool=SimpleNamespace(req_to_token=table),
        model_identity="handoff-test",
    )
    try:
        check_layout(pool)
        layers = [RadixAttention(4, 128, 1 / math.sqrt(128), 2, i) for i in range(4)]
        if role == "decode":
            allocated = allocate_decode_rows(pool)
            destinations[index - 2].put(
                kv_to_page_indices(allocated[:-1], cfg.page_size).tolist()
            )
            for cache in pool.k_buffer + pool.v_buffer:
                cache.fill_(-77)
            torch.cuda.synchronize(device)
            if check_owner:
                check_owner_views(pool)
        barrier.wait()
        if role == "prefill":
            prefill(pool, table, layers, destinations[1 - index].get(timeout=120))
        barrier.wait()
        if role == "decode":
            decode(pool, table, layers, profile_dir, allocated)
        barrier.wait()
    finally:
        pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--decode-attention",
        choices=("direct", "staged", "fused", "fused_all", "owner", "owner_paired"),
        default="direct",
    )
    parser.add_argument("--page-size", type=int, choices=(4, 16), default=4)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--prefill-prefix-only", action="store_true")
    parser.add_argument("--direct-handoff", action="store_true")
    parser.add_argument("--check-owner-views", action="store_true")
    parser.add_argument(
        "--profile-dir",
        type=Path,
        help="Save a CUPTI trace per D replica and check actual per-layer routing",
    )
    args = parser.parse_args()
    if args.profile_dir is not None:
        if not args.cuda_graph:
            parser.error("--profile-dir requires --cuda-graph")
        args.profile_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="sglang-layered-handoff-") as directory:
        config_path = str(Path(directory) / "config.json")
        Path(config_path).write_text(
            json.dumps(
                dict(
                    socket_path=str(Path(directory) / "kv.sock"),
                    prefill_tokens=6 * args.page_size,
                    decode_tokens=(
                        512
                        if args.cuda_graph
                        else ((6 if args.direct_handoff else 4) * args.page_size)
                    ),
                    page_size=args.page_size,
                    decode_attention=args.decode_attention,
                    decode_cuda_graph=args.cuda_graph,
                    prefill_prefix_only=args.prefill_prefix_only,
                    prefill_handoff="direct" if args.direct_handoff else "copy",
                    reserve_bytes=0,
                    connect_timeout=120,
                    layer_owners=[3, 0, 2, 1],
                )
            )
        )
        owner = ctx.Process(target=serve, args=(config_path,))
        owner.start()
        try:
            torch.multiprocessing.spawn(
                worker,
                (
                    config_path,
                    ctx.Barrier(4, timeout=120),
                    [ctx.Queue(), ctx.Queue()],
                    args.check_owner_views,
                    args.profile_dir,
                ),
                nprocs=4,
            )
        finally:
            owner.terminate()
            owner.join(20)
            if owner.is_alive():
                owner.kill()
                owner.join()
    print(
        f"PASS: four physical owners, cross-replica partial page handoff and {args.decode_attention} "
        f"decode (CUDA graph={args.cuda_graph}, prefix-only prefetch={args.prefill_prefix_only}, "
        f"owner-context alias check={args.check_owner_views}, direct handoff={args.direct_handoff}, page size={args.page_size})"
    )


if __name__ == "__main__":
    main()
