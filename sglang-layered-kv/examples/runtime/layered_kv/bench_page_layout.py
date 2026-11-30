"""Replay a serving worker's FA2 plan and physical slots on one GB200."""

import argparse
import json
import multiprocessing
import statistics
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from flashinfer import BatchDecodeWithPagedKVCacheWrapper

from sglang.srt.mem_cache.layered_kv import native


def _export(conn, device, nbytes):
    with conn, torch.cuda.device(device):
        storage = native.allocate(nbytes, device)
        conn.send_bytes(native.export_handle(storage))
        conn.recv_bytes()


@contextmanager
def allocation(device, nbytes, ipc):
    if not ipc:
        yield torch.empty(nbytes, dtype=torch.uint8, device=device)
        return
    ctx = multiprocessing.get_context("spawn")
    client, server = ctx.Pipe()
    proc = ctx.Process(target=_export, args=(server, device, nbytes))
    proc.start()
    server.close()
    try:
        if not client.poll(180):
            raise TimeoutError(
                "Timed out waiting for the same-device CUDA IPC exporter"
            )
        storage = native.import_handle(client.recv_bytes(), nbytes, device)
        yield storage
        torch.cuda.synchronize(device)
        del storage
        client.send_bytes(b"done")
        proc.join(10)
        if proc.exitcode != 0:
            raise RuntimeError(f"IPC exporter exited with {proc.exitcode}")
    finally:
        client.close()
        if proc.is_alive():
            proc.terminate()
        proc.join()


def make_planes(meta, raw, layers, v_phase_rows):
    n, kv_heads, dim = meta["kv_geometry"][0]["k"]["shape"]
    row_bytes = kv_heads * dim * 2
    unit = n * row_bytes
    align = 2 << 20
    planes = []
    for i in range(layers):
        layer = []
        for j, name in enumerate(("k", "v")):
            start = (2 * i + j) * (unit + align)
            residue = meta["kv_geometry"][i][name]["ptr_mod_2m"]
            if name == "v" and v_phase_rows is not None:
                residue = (
                    meta["kv_geometry"][i]["k"]["ptr_mod_2m"] + v_phase_rows * row_bytes
                )
            start += (residue - (raw.data_ptr() + start)) % align
            layer.append(
                raw[start : start + unit].view(torch.bfloat16).view(n, kv_heads, dim)
            )
        planes.append(tuple(layer))
    return planes


def kernel_times(graph):
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        graph.replay()
        torch.cuda.synchronize()
    kernels = {"attention": [], "merge": []}
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        if "BatchPrefillWithPagedKVCacheKernel" in e.name:
            kernels["attention"].append(e.time_range.elapsed_us())
        if "MergeStatesKernel" in e.name:
            kernels["merge"].append(e.time_range.elapsed_us())
    return {
        k: {"count": len(v), "median_us": statistics.median(v)}
        for k, v in kernels.items()
        if v
    }


def measure(path, raw, args):
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as data:
        ids = data["indices"]
        indptr = torch.as_tensor(data["indptr"], device=raw.device)
        lengths = torch.as_tensor(data["last_page_len"], device=raw.device)
        plan = torch.as_tensor(data["int_workspace"], device=raw.device)
        signature = data["plan_info"].tolist()
    b = lengths.numel()
    heads, kv_heads, dim = meta["q_heads"], meta["kv_heads"], 128
    n = meta["kv_geometry"][0]["k"]["shape"][0]
    _, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    logical = np.argsort(np.argsort(first))[inverse]
    rng = np.random.default_rng(args.seed)
    available = np.arange(1, n, dtype=np.int32)
    if np.any(ids < 0) or np.any(ids >= n) or first.size > available.size:
        raise ValueError("Snapshot contains invalid physical rows")
    addresses = {
        "exact": ids[np.sort(first)],
        "compact": available[: first.size],
        "shuffled": rng.permutation(available)[: first.size],
    }
    src_gen = torch.Generator(device=raw.device).manual_seed(args.seed)
    source = torch.randn(
        (2, first.size, kv_heads, dim),
        dtype=torch.bfloat16,
        device=raw.device,
        generator=src_gen,
    )
    q = torch.randn(
        (b, heads, dim), dtype=torch.bfloat16, device=raw.device, generator=src_gen
    )
    index_buffer = torch.empty(ids.size, dtype=torch.int32, device=raw.device)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(128 << 20, dtype=torch.uint8, device=raw.device),
        "NHD",
        backend="fa2",
        use_tensor_cores=True,
        use_cuda_graph=True,
        paged_kv_indices_buffer=index_buffer,
        paged_kv_indptr_buffer=torch.empty_like(indptr),
        paged_kv_last_page_len_buffer=torch.empty_like(lengths),
    )
    wrapper.plan(
        indptr,
        torch.as_tensor(ids, device=raw.device),
        lengths,
        heads,
        kv_heads,
        dim,
        1,
        q_data_type=q.dtype,
        kv_data_type=q.dtype,
    )
    wrapper._plan_info = signature
    wrapper._int_workspace_buffer[: plan.numel()].copy_(plan)
    out = torch.empty_like(q)
    reference = None
    results = {}
    cases = [(mode, loc, None) for mode, loc in addresses.items()]
    if args.v_phase_rows:
        # Keep the same underlying allocation and all K addresses throughout.
        # Rebind V in its reserved padding and scatter the same logical rows.
        cases.extend(
            (f"exact_v_phase_{p}", addresses["exact"], int(p))
            for p in rng.permutation(args.v_phase_rows)
        )
    for mode, loc, phase in cases:
        planes = make_planes(meta, raw, args.layers, phase)
        slots = torch.as_tensor(loc.astype(np.int64), device=raw.device)
        index_buffer.copy_(torch.as_tensor(loc[logical], device=raw.device))
        for k, v in planes:
            k.index_copy_(0, slots, source[0])
            v.index_copy_(0, slots, source[1])
        wrapper.run(q, planes[0], out=out)
        if reference is None:
            reference = out.clone()
        elif not torch.equal(reference, out):
            raise RuntimeError(f"Logical inputs diverged while replaying {path} {mode}")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(args.repeats):
                for kv in planes:
                    wrapper.run(q, kv, out=out)
        graph.replay()
        torch.cuda.synchronize(raw.device)
        times = []
        for _ in range(args.samples * 3):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(begin.elapsed_time(end) * 1000 / (args.repeats * args.layers))
        results[mode] = dict(
            median_us=statistics.median(times),
            round_medians_us=[
                statistics.median(times[i : i + args.samples])
                for i in range(0, len(times), args.samples)
            ],
            samples_us=times,
        )
        if args.profile:
            results[mode]["cupti"] = kernel_times(graph)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshots", type=Path, nargs="+")
    p.add_argument("--compute", type=int, default=2)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--v-phase-rows",
        type=int,
        nargs="+",
        help="Sweep relative V-to-K address phases on the exact service page list (BF16 KV rows)",
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="Record FI and merge kernel times with CUPTI",
    )
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    metas = [json.loads(p.with_suffix(".json").read_text()) for p in args.snapshots]
    if min(args.layers, args.repeats, args.samples) < 1 or any(
        args.layers > len(m["kv_geometry"]) for m in metas
    ):
        p.error("Layer count must fit every snapshot and all counts must be positive")
    if len({(m["q_heads"], m["kv_heads"]) for m in metas}) != 1:
        p.error("Compare snapshots from the same attention geometry")
    nbytes = max(
        2
        * args.layers
        * (int(np.prod(m["kv_geometry"][0]["k"]["shape"])) * 2 + (2 << 20))
        for m in metas
    )
    device = torch.device("cuda", args.compute)
    torch.cuda.set_device(device)
    results = {}
    for storage in ("torch", "ipc"):
        with allocation(device, nbytes, storage == "ipc") as raw:
            results[storage] = {}
            for path in args.snapshots:
                result = measure(path, raw, args)
                results[storage][str(path)] = result
                print(
                    storage,
                    path,
                    {k: round(v["median_us"], 2) for k, v in result.items()},
                    flush=True,
                )
            del raw
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
