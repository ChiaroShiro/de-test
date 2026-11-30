"""Prefetch local Qwen3 MLP weights during a real owner attention request."""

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
import torch.nn.functional as F

from bench_attention import DTYPE, HEAD_DIM, KV_HEADS, QUERY_HEADS, SCALE
from sglang.kernels.ops.communication.owner_mailbox import owner_mailbox_submit_kv
from sglang.kernels.ops.gemm import dual_gemm_swiglu
from sglang.kernels.ops.memory.weight_prefetch import prefetch_decode_weights
from sglang.srt.mem_cache.layered_kv import native
from sglang.srt.mem_cache.layered_kv.owner_resident import (
    MailboxGeometry,
    NativePagedDecode,
    OwnerArena,
    ResidentGraph,
)


def load_projections(name, layers, dev):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    root = Path(name)
    if not root.is_dir():
        root = Path(snapshot_download(name, local_files_only=True))
    cfg = json.loads((root / "config.json").read_text())
    if cfg.get("architectures") != ["Qwen3ForCausalLM"] or cfg["hidden_size"] != 2560:
        raise ValueError("Expected the Qwen3-4B checkpoint")
    found = {}
    wanted = {
        f"model.layers.{i}.{suffix}.weight"
        for i in range(layers)
        for suffix in (
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    }
    for file in root.glob("*.safetensors"):
        with safe_open(str(file), framework="pt", device="cpu") as src:
            for key in wanted.intersection(src.keys()):
                found[key] = src.get_tensor(key).to(dev, dtype=DTYPE)
    weights = []
    for i in range(layers):
        base = f"model.layers.{i}."
        wo = found.pop(base + "self_attn.o_proj.weight")
        gate = found.pop(base + "mlp.gate_proj.weight")
        up = found.pop(base + "mlp.up_proj.weight")
        down = found.pop(base + "mlp.down_proj.weight")
        weights.append((wo, torch.cat((gate, up), dim=0), down))
    return weights


def worker(rank, pipe, barrier, args):
    try:
        run(rank, pipe, barrier, args)
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
        raise
    finally:
        pipe.close()


def projection_durations(trace):
    """Attribute graph kernel durations to the three ordered GEMMs after attention."""
    with gzip.open(trace, "rt") as f:
        kernels = [
            e
            for e in json.load(f)["traceEvents"]
            if e.get("cat") == "kernel" and e.get("args", {}).get("graph id")
        ]
    streams = {
        e["args"]["stream"]
        for e in kernels
        if ("dual" in e["name"].lower() and "gemm" in e["name"].lower())
        or "nvjet" in e["name"].lower()
        or "gemv" in e["name"].lower()
    }
    if not streams:
        return {}
    stream = max(streams, key=lambda s: sum(e["args"]["stream"] == s for e in kernels))
    kernels = sorted(
        (e for e in kernels if e["args"]["stream"] == stream), key=lambda e: e["ts"]
    )
    points = [
        j
        for j, e in enumerate(kernels)
        if "submit_kv" in e["name"] or "fmhasm100" in e["name"].lower()
    ]
    med = {}
    for j, k in zip(points, points[1:] + [len(kernels)]):
        # One local TRT attention or one remote submit per layer.
        scope = "remote" if "submit_kv" in kernels[j]["name"] else "local"
        block = kernels[j:k]
        gemm = [
            e
            for e in block
            if any(key in e["name"].lower() for key in ("gemm", "gemv", "nvjet"))
        ]
        if len(gemm) != 3:
            continue
        for name, e in zip(("out", "gate_up", "down"), gemm):
            med.setdefault(f"{scope}_{name}", []).append(e["dur"])
        for e in block:
            name = e["name"]
            if "weight_prefetch::issue<" in name:
                med.setdefault(f"{scope}_prefetch", []).append(e["dur"])
            if "wait<false>" in name:
                med.setdefault(f"{scope}_wait", []).append(e["dur"])
    return {
        k: {"n": len(v), "median_us": statistics.median(v), "total_us": sum(v)}
        for k, v in med.items()
    }


def owner_hint_durations(trace):
    with gzip.open(trace, "rt") as data:
        kernels = [
            e
            for e in json.load(data)["traceEvents"]
            if e.get("cat") == "kernel" and e.get("args", {}).get("graph id")
        ]
    groups = {}
    for e in kernels:
        key = e["args"]["stream"], e["args"]["correlation"]
        groups.setdefault(key, []).append(e)
    out = {}
    for events in groups.values():
        events.sort(key=lambda e: e["ts"])
        if not any("wait<true>" in e["name"] for e in events):
            continue
        index = 0
        hint_end = None
        for e in events:
            name = e["name"]
            if "owner_page_hint::issue" in name:
                hint_end = e["ts"] + e["dur"]
                out.setdefault("hint", []).append(e["dur"])
            elif "fmhasm100" in name.lower():
                out.setdefault(
                    "first_attention" if index == 0 else "later_attention", []
                ).append(e["dur"])
                if hint_end is not None:
                    out.setdefault("hint_end_to_attention", []).append(
                        e["ts"] - hint_end
                    )
                    hint_end = None
                index += 1
    return {
        k: {"n": len(z), "median_us": statistics.median(z), "samples_us": z}
        for k, z in out.items()
    }


@torch.inference_mode()
def run(rank, pipe, barrier, a):
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    sender = rank - 2
    b, n, layers, page = a.batch, a.length, a.layers, 16
    pages = math.ceil(n / page)
    slots = (b * pages + 1) * page
    g = MailboxGeometry(layers, 4, b, n, QUERY_HEADS)
    shape = (layers // 4, 2, 2, slots, KV_HEADS, HEAD_DIM)
    storage = native.allocate(math.prod(shape) * 2, rank)
    own = storage.view(DTYPE).view(shape)
    gen = torch.Generator(device=dev).manual_seed(100 + rank)
    own.normal_(generator=gen)
    own[:, :, :, 0].zero_()
    raw = native.allocate(g.nbytes, rank) if sender >= 0 else None
    if raw is not None:
        raw.zero_()
    torch.cuda.synchronize(dev)
    pipe.send(
        (
            "handle",
            (
                native.export_handle(storage),
                native.export_handle(raw) if raw is not None else None,
            ),
        )
    )
    handles = pipe.recv()
    arenas = [
        OwnerArena(
            (
                raw
                if sender == s
                else native.import_handle(handles[s + 2][1], g.nbytes, dev)
            ),
            g,
        )
        for s in range(2)
    ]
    variants = {}
    services = {}
    for s in range(2):
        if rank == s + 2:
            continue
        kv = {i: (own[i // 4, s, 0], own[i // 4, s, 1]) for i in range(rank, layers, 4)}
        workspace = torch.zeros(128 << 20, dtype=torch.uint8, device=dev)
        # Executed serially across modes/epochs, independently for the two D
        # senders. Only the exporter-local authoritative views above may be
        # passed to a KV prefetch; no imported compute-side view is used.
        owner_stream = torch.cuda.Stream(device=dev)
        for mode in a.modes:
            hint = None
            if (
                a.target == "owner-kv"
                and mode != "none"
                and (a.owner_scope == "all" or rank < 2)
            ):
                timing, planes, budget = mode.rsplit("-", 2)
                hint = (timing, planes == "kv", int(budget) << 20, a.blocks, s + 2)
            key = (s, hint)
            if key not in variants:
                variants[key] = ResidentGraph.from_trt_pages(
                    arenas[s],
                    rank,
                    b,
                    kv,
                    workspace,
                    page_size=page,
                    scale=SCALE,
                    timeout_ns=8_000_000_000,
                    stream=owner_stream,
                    benchmark_page_hints=hint,
                )
            services.setdefault(mode, []).append(variants[key])
    graphs = {}
    results = {}
    if sender >= 0:
        planes = [
            (
                storage
                if o == rank
                else native.import_handle(handles[o][0], storage.numel(), dev)
            )
            .view(DTYPE)
            .view(shape)
            for o in range(4)
        ]
        kv = [planes[i % 4][i // 4, sender] for i in range(layers)]
        phys = (
            (1 + torch.randperm(b * pages, device=dev, generator=gen))
            .view(b, pages)
            .int()
        )
        table = (
            (
                phys[:, :, None] * page
                + torch.arange(page, device=dev, dtype=torch.int32)
            )
            .view(b, -1)[:, :n]
            .contiguous()
        )
        lengths = torch.full((b,), n, dtype=torch.int32, device=dev)
        requests = torch.arange(b, dtype=torch.int32, device=dev)
        loc = table[:, -1].long()
        q = torch.randn(
            layers, b, QUERY_HEADS, 128, dtype=DTYPE, device=dev, generator=gen
        )
        fresh = torch.randn(
            layers, 2, b, KV_HEADS, 128, dtype=DTYPE, device=dev, generator=gen
        )
        arena = arenas[sender]
        arena.publish_pages(table, requests, lengths, page)
        engine = NativePagedDecode(
            torch.zeros(128 << 20, dtype=torch.uint8, device=dev),
            b,
            QUERY_HEADS,
            page,
            n,
            scale=SCALE,
        )
        learned = load_projections(a.model, 1 if a.hot else layers, dev)
        weights = [learned[i % len(learned)] for i in range(layers)]
        stats = torch.cuda.get_device_properties(dev)
        if rank == 2:
            print(
                "W_o/packed Wgateup/Wdown bytes:",
                [x.nbytes for x in weights[0]],
                "device L2:",
                (
                    stats.L2_cache_size
                    if hasattr(stats, "L2_cache_size")
                    else getattr(stats, "l2_cache_size", None)
                ),
                flush=True,
            )
        residue = torch.randn(b, 2560, device=dev, dtype=DTYPE, generator=gen)
        # Capture identical work for each variant. Only the presence or
        # issue point of the local L2 hints changes.
        arena.o.zero_()

        def window(attn, state, w):
            wo, gate, down = w
            x = state + F.linear(attn.reshape(b, -1), wo)
            h = F.rms_norm(x, (2560,), eps=1e-6)
            if a.gate_kernel == "dual":
                act = dual_gemm_swiglu(h, gate)
            else:
                parts = F.linear(h, gate).chunk(2, dim=-1)
                act = F.silu(parts[0]) * parts[1]
            return x + F.linear(act, down)

        for _ in range(2):
            attn = engine.run(q[0], tuple(kv[rank]), phys, lengths)
            window(attn, residue, weights[0])
            if a.target == "weights":
                prefetch_decode_weights(
                    *weights[0][:2], 0, blocks=a.blocks, bulk=not a.line_prefetch
                )
        torch.cuda.synchronize()
        for mode in a.modes:
            if a.target == "owner-kv" and graphs:
                # All D model graph nodes are identical in this experiment.
                graphs[mode] = next(iter(graphs.values()))
                continue
            after = a.target == "weights" and mode.startswith("after")
            before = a.target == "weights" and mode.startswith("before")
            mb = int(mode.split("-")[-1]) if mode != "none" else 0
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                arena.publish_pages(table, requests, lengths, page)
                state = residue
                for i in range(layers):
                    owner = i % 4
                    remote = owner != rank
                    ck, cv = kv[i]
                    if remote:
                        owner_mailbox_submit_kv(
                            q[i],
                            arena.q[owner, :b],
                            fresh[i, 0],
                            fresh[i, 1],
                            ck,
                            cv,
                            loc,
                            arena.flags[i],
                        )
                        if before:
                            prefetch_decode_weights(
                                *weights[i][:2],
                                mb << 20,
                                blocks=a.blocks,
                                bulk=not a.line_prefetch,
                            )
                        attn = arena.wait_output(i, owner, b, 8_000_000_000)
                        if after:
                            prefetch_decode_weights(
                                *weights[i][:2],
                                mb << 20,
                                blocks=a.blocks,
                                bulk=not a.line_prefetch,
                            )
                    else:
                        ck.index_copy_(0, loc, fresh[i, 0])
                        cv.index_copy_(0, loc, fresh[i, 1])
                        attn = engine.run(
                            q[i], (ck, cv), arena.pages(b, page), arena.lengths[:b]
                        )
                    state = window(attn, state, weights[i])
            graphs[mode] = (graph, state)
    torch.cuda.synchronize(dev)
    barrier.wait()
    reference = None
    # Interleave the modes by round to avoid giving the last configuration a
    # systematic clock or warmup advantage. Only update modes between graphs.
    samples = {m: [] for m in a.modes}
    starts = {m: [] for m in a.modes}
    for repeat in range(a.warmup + a.samples):
        order = a.modes[repeat % len(a.modes) :] + a.modes[: repeat % len(a.modes)]
        for mode in order:
            for service in services[mode]:
                service.arm()
            barrier.wait()
            if sender >= 0:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                launched = time.monotonic_ns()
                graphs[mode][0].replay()
                end.record()
                end.synchronize()
                if repeat >= a.warmup:
                    samples[mode].append(1000 * start.elapsed_time(end))
                    starts[mode].append(launched)
                value = graphs[mode][1]
                if reference is None:
                    reference = value.clone()
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
            for service in services[mode]:
                service.stream.synchronize()
            barrier.wait()
    if sender >= 0:
        results = {
            m: {
                "graph_median_us": statistics.median(z),
                "samples_us": z,
                "launch_ns": starts[m],
                "output_bit_exact": True,
            }
            for m, z in samples.items()
        }
        print(
            f"D{sender}",
            {m: round(v["graph_median_us"], 2) for m, v in results.items()},
            flush=True,
        )
    if a.trace_dir:
        for mode in a.modes:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as pf:
                for service in services[mode]:
                    service.arm()
                barrier.wait()
                if sender >= 0:
                    graphs[mode][0].replay()
                torch.cuda.synchronize(dev)
                barrier.wait()
            pf.export_chrome_trace(
                str(a.trace_dir / f"weights-{mode}-gpu{rank}.json.gz")
            )
            if a.target == "owner-kv":
                result = results.setdefault(mode, {})
                result["owner_cupti"] = owner_hint_durations(
                    a.trace_dir / f"weights-{mode}-gpu{rank}.json.gz"
                )
            if sender >= 0:
                results[mode]["cupti_projections"] = projection_durations(
                    a.trace_dir / f"weights-{mode}-gpu{rank}.json.gz"
                )
    torch.cuda.synchronize(dev)
    pipe.send(("result", results))
    barrier.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--blocks", type=int, default=128)
    p.add_argument("--line-prefetch", action="store_true")
    p.add_argument(
        "--hot",
        action="store_true",
        help="Reuse one physical set of weights across all layers",
    )
    p.add_argument("--gate-kernel", choices=("dual", "torch"), default="dual")
    p.add_argument(
        "--target",
        choices=("weights", "owner-kv"),
        default="weights",
        help="Choose prefetch on D for local weights or on the physical KV owner for its next layer",
    )
    p.add_argument("--owner-scope", choices=("all", "prefill"), default="all")
    p.add_argument(
        "--modes",
        nargs="+",
        default=None,
    )
    p.add_argument("--trace-dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    weight_modes = [
        "none",
        *[f"{s}-{m}" for s in ("before", "after") for m in (0, 16, 40, 64)],
    ]
    kv_modes = [
        "none",
        *[
            f"{s}-{plane}-{m}"
            for s in ("previous", "one-ahead", "arrival")
            for plane in ("k", "kv")
            for m in (8, 16, 32, 64, 128)
        ],
    ]
    if a.modes is None:
        a.modes = (
            [
                "none",
                "previous-k-32",
                "previous-kv-32",
                "previous-kv-64",
                "one-ahead-k-32",
                "one-ahead-kv-64",
                "arrival-kv-64",
            ]
            if a.target == "owner-kv"
            else ["none", "before-0", "before-16", "before-40", "before-64", "after-40"]
        )
    if any(
        m not in (kv_modes if a.target == "owner-kv" else weight_modes) for m in a.modes
    ):
        p.error("Invalid mode for the selected target")
    if a.target == "owner-kv" and a.layers < 8:
        p.error(
            "At least eight layers are needed for an owner to prefetch its next owned layer"
        )
    if (
        a.layers % 4
        or a.layers < 4
        or a.layers > 36
        or min(a.batch, a.length, a.samples) < 1
    ):
        p.error("Use positive workload dimensions and 4 .. 36 layers divisible by four")
    if "none" not in a.modes or len(set(a.modes)) != len(a.modes):
        p.error("Include exactly one none control")
    if a.trace_dir:
        a.trace_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4, timeout=180)
    jobs = []
    pipes = []

    def recv(pipe, label):
        if not pipe.poll(240):
            raise TimeoutError(f"Timeout waiting for {label}")
        stage, x = pipe.recv()
        if stage != label:
            raise RuntimeError(f"Expected {label}, received {stage}: {x}")
        return x

    try:
        for rank in range(4):
            pp, cc = ctx.Pipe()
            process = ctx.Process(target=worker, args=(rank, cc, barrier, a))
            process.start()
            cc.close()
            jobs.append(process)
            pipes.append(pp)
        handles = [recv(z, "handle") for z in pipes]
        for z in pipes:
            z.send(handles)
        res = [recv(z, "result") for z in pipes]
        for j in jobs:
            j.join(10)
            if j.exitcode != 0:
                raise RuntimeError(f"Worker {j.pid} failed")
        pair = {}
        for m in a.modes:
            x, y = res[2][m], res[3][m]
            duration = [
                (max(ta + 1000 * da, tb + 1000 * db) - min(ta, tb)) / 1000
                for ta, tb, da, db in zip(
                    x["launch_ns"],
                    y["launch_ns"],
                    x["samples_us"],
                    y["samples_us"],
                    strict=True,
                )
            ]
            pair[m] = {
                "host_anchored_pair_median_us": statistics.median(duration),
                "samples_us": duration,
            }
        hardware = {str(i): torch.cuda.get_device_name(i) for i in range(4)}
        properties = torch.cuda.get_device_properties(2)
        cache_capacity = getattr(
            properties, "L2_cache_size", getattr(properties, "l2_cache_size", None)
        )
        footprint = {}
        if a.target == "owner-kv":
            page_bytes = 16 * KV_HEADS * HEAD_DIM * 2
            eligible = a.batch * ((a.length - 1) // 16)
            layers_per_owner = a.layers // 4
            for mode in a.modes:
                if mode == "none":
                    footprint[mode] = {
                        "hint_bytes_per_layer": 0,
                        "hint_bytes_per_sender_step": 0,
                    }
                    continue
                point, planes, budget = mode.rsplit("-", 2)
                components = 1 if planes == "k" else 2
                hinted = (
                    min(int(budget) * (1 << 20) // (components * page_bytes), eligible)
                    * components
                    * page_bytes
                )
                effective_layers = (2 if a.owner_scope == "prefill" else 3) * (
                    layers_per_owner if point == "arrival" else layers_per_owner - 1
                )
                footprint[mode] = {
                    "hint_bytes_per_layer": hinted,
                    "effective_remote_layers": effective_layers,
                    "hint_bytes_per_sender_step": hinted * effective_layers,
                }
        a.output.write_text(
            json.dumps(
                {
                    "args": vars(a),
                    "workers": res,
                    "pair": pair,
                    "gpu": hardware,
                    "L2_bytes": cache_capacity,
                    "hint_footprint": footprint,
                    "torch": str(torch.__version__),
                    "cuda": torch.version.cuda,
                },
                default=str,
                indent=2,
            )
            + "\n"
        )
    finally:
        for j in jobs:
            if j.is_alive():
                j.terminate()
        for j in jobs:
            j.join(5)
            if j.is_alive():
                j.kill()
                j.join()
        for z in pipes:
            z.close()


if __name__ == "__main__":
    main()
