"""Isolate the effect of a waiting SM CTA on one model worker's local FA2 decode."""

import argparse
import multiprocessing as mp
import math
import json
import statistics
import threading
from pathlib import Path

import torch

from bench_attention import DTYPE, HEAD_DIM, KV_HEADS, QUERY_HEADS, plan_flashinfer
from sglang.kernels.ops.communication.owner_mailbox import warmup_owner_mailbox
from sglang.srt.mem_cache.layered_kv import native
from sglang.srt.mem_cache.layered_kv.owner_resident import _graph_memops


def clocks_while(index, stop, readings):
    import pynvml as nv

    try:
        nv.nvmlInit()
        handle = nv.nvmlDeviceGetHandleByIndex(index)
        while not stop.is_set():
            readings.append(
                (
                    nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
                    nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM),
                    nv.nvmlDeviceGetPowerUsage(handle) / 1000.0,
                )
            )
            stop.wait(0.002)
    except (nv.NVMLError, OSError) as exc:
        print(f"NVML counter unavailable: {exc}", flush=True)
    finally:
        try:
            nv.nvmlShutdown()
        except nv.NVMLError:
            pass


def export_flags(pipe, role_device, owner, allocation_bytes):
    torch.cuda.set_device(role_device)
    raw = native.allocate(256, role_device)
    raw.zero_()
    torch.cuda.synchronize(role_device)
    storage = native.allocate(allocation_bytes, owner) if allocation_bytes else None
    pipe.send(
        (
            native.export_handle(raw),
            native.export_handle(storage) if storage is not None else None,
        )
    )
    pipe.recv()
    pipe.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compute", type=int, default=2)
    p.add_argument("--peer", type=int, default=3)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument(
        "--storage",
        choices=("torch", "native", "ipc"),
        default="torch",
        help="Same GPU: ATen, local cudaMalloc, or another process's cudaMalloc imported here",
    )
    p.add_argument(
        "--capacity-factor",
        type=int,
        default=1,
        help="Scatter the same active rows across this multiple of physical capacity",
    )
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--iterations", type=int, default=8)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=(
            "none",
            "local-poll",
            "peer-poll",
            "peer-slow",
            "dual-poll",
            "peer-memop",
        ),
        default=[
            "none",
            "local-poll",
            "peer-poll",
            "peer-slow",
            "dual-poll",
            "peer-memop",
        ],
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if (
        a.compute == a.peer
        or min(a.batch, a.length, a.layers, a.samples, a.iterations) < 1
    ):
        p.error("Select distinct devices and positive sizes")
    if a.capacity_factor < 1:
        p.error("Capacity factor must be positive")
    n = a.batch * a.length * a.capacity_factor + 1
    shape = (a.layers, 2, n, KV_HEADS, HEAD_DIM)
    allocation_bytes = math.prod(shape) * DTYPE.itemsize
    ctx = mp.get_context("spawn")
    host, child = ctx.Pipe()
    process = ctx.Process(
        target=export_flags,
        args=(child, a.peer, a.compute, allocation_bytes if a.storage == "ipc" else 0),
    )
    process.start()
    child.close()
    try:
        if not host.poll(90):
            raise TimeoutError("IPC flag exporter did not start")
        handle, kv_handle = host.recv()
        torch.cuda.set_device(a.compute)
        dev = torch.device("cuda", a.compute)
        gap = torch.cuda.Stream(device=dev)
        second = torch.cuda.Stream(device=dev)
        flags = native.import_handle(handle, 256, dev).view(torch.int32)
        local_flags = torch.zeros(64, dtype=torch.int32, device=dev)
        from sglang.kernels.ops.communication.owner_mailbox import _module

        warmup_owner_mailbox()
        wait = _module().wait_delay
        signal = _module().signal
        gen = torch.Generator(device=dev).manual_seed(41)
        if a.storage == "torch":
            kv = torch.empty(shape, dtype=DTYPE, device=dev)
        elif a.storage == "native":
            kv = native.allocate(allocation_bytes, dev).view(DTYPE).view(shape)
        else:
            kv = (
                native.import_handle(kv_handle, allocation_bytes, dev)
                .view(DTYPE)
                .view(shape)
            )
        kv.normal_(generator=gen)
        q = torch.randn(
            a.batch, QUERY_HEADS, HEAD_DIM, device=dev, dtype=DTYPE, generator=gen
        )
        pages = (
            (1 + torch.randperm(n - 1, device=dev, generator=gen)[: a.batch * a.length])
            .int()
            .view(a.batch, a.length)
        )
        wrapper = plan_flashinfer(pages)
        out = torch.empty_like(q)
        for i in range(a.layers):
            wrapper.run(q, (kv[i, 0], kv[i, 1]), out=out)
        torch.cuda.synchronize()
        results = {}
        for mode in a.modes:
            fg = local_flags if mode == "local-poll" else flags
            fg.zero_()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                main_stream = torch.cuda.current_stream()
                if mode != "none":
                    fork = torch.cuda.Event()
                    fork.record(main_stream)
                    gap.wait_event(fork)
                    with torch.cuda.stream(gap):
                        if mode == "peer-memop":
                            _graph_memops(fg, (("wait", 0, 1),))
                        else:
                            wait(
                                fg,
                                True,
                                8_000_000_000,
                                8192 if mode == "peer-slow" else 128,
                            )
                    if mode == "dual-poll":
                        second.wait_stream(main_stream)
                        with torch.cuda.stream(second):
                            wait(local_flags, True, 8_000_000_000, 128)
                for i in range(a.layers):
                    wrapper.run(q, (kv[i, 0], kv[i, 1]), out=out)
                if mode != "none":
                    # This release is independent of the waiting stream. A
                    # subsequent ordinary event join handles completion.
                    signal(fg, 1)
                    main_stream.wait_stream(gap)
                    fg[:1].zero_()
                    if mode == "dual-poll":
                        signal(local_flags, 1)
                        main_stream.wait_stream(second)
                        local_flags[:1].zero_()
            graph.replay()
            torch.cuda.synchronize()
            times = []
            readings = []
            stop = threading.Event()
            poll = threading.Thread(
                target=clocks_while, args=(a.compute, stop, readings), daemon=True
            )
            poll.start()
            for _ in range(a.samples):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                for _ in range(a.iterations):
                    graph.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000 / (a.layers * a.iterations))
            stop.set()
            poll.join(5)
            results[mode] = {
                "per_layer_median_us": statistics.median(times),
                "samples_us": times,
                "nvml_count": len(readings),
                "clock_sm_mhz_clock_mem_mhz_power_w_median": (
                    [statistics.median(z) for z in zip(*readings)] if readings else None
                ),
            }
            print(mode, results[mode], flush=True)
            a.output.write_text(
                json.dumps({"args": vars(a), "results": results}, default=str, indent=2)
                + "\n",
                encoding="utf-8",
            )
        del flags
        torch.cuda.synchronize()
        a.output.write_text(
            json.dumps({"args": vars(a), "results": results}, default=str, indent=2)
            + "\n",
            encoding="utf-8",
        )
        host.send(None)
        process.join(15)
    finally:
        host.close()
        if process.is_alive():
            process.terminate()
        process.join(15)


if __name__ == "__main__":
    main()
