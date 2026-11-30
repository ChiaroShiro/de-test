"""Compare Q versus normalized hidden handoff to resident Qwen3 attention owners."""

import argparse
import gzip
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import statistics
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

from bench_attention import DTYPE, HEAD_DIM, KV_HEADS, QUERY_HEADS, SCALE
from sglang.kernels.ops.communication.owner_mailbox import (
    owner_mailbox_reply,
    owner_mailbox_submit,
    owner_mailbox_wait,
    warmup_owner_mailbox,
)
from sglang.kernels.ops.communication.owner_qwen_qkv import (
    owner_mailbox_qwen_qkv,
    warmup_owner_qwen_qkv,
)
from sglang.kernels.ops.gemm import dual_gemm_swiglu
from sglang.srt.mem_cache.layered_kv import native
from sglang.srt.mem_cache.layered_kv.owner_resident import (
    MailboxGeometry,
    OwnerArena,
    ResidentGraph,
    NativePagedDecode,
)

HIDDEN = 2560
TIMEOUT = 8_000_000_000


def progress(rank, text):
    print(f"GPU{rank} {time.monotonic():.3f} {text}", flush=True)


def projections(rank, model, layers):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    root = Path(model)
    if not root.is_dir():
        root = Path(snapshot_download(model, local_files_only=True))
    cfg = json.loads((root / "config.json").read_text())
    if cfg.get("architectures") != ["Qwen3ForCausalLM"] or (
        cfg.get("head_dim"),
        cfg.get("hidden_size"),
        cfg.get("num_attention_heads"),
        cfg.get("num_key_value_heads"),
    ) != (128, 2560, 32, 8):
        raise ValueError("Expected the BF16 Qwen3-4B checkpoint")
    want = {}
    for i in range(layers):
        if rank < 2 and i % 4 != rank:
            continue
        parts = [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ]
        if rank >= 2:
            parts += [
                "input_layernorm",
                "post_attention_layernorm",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ]
        want.update(
            {f"model.layers.{i}.{x}.weight": (i, x.split(".")[-1]) for x in parts}
        )
    weights = {}
    for shard in root.glob("*.safetensors"):
        progress(rank, f"opening shard {shard.name}")
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for name in set(want) & set(f.keys()):
                i, k = want[name]
                weights.setdefault(i, {})[k] = f.get_tensor(name).to(
                    device=torch.device("cuda", rank), dtype=DTYPE
                )
        progress(rank, f"loaded matched tensors from {shard.name}")
    for w in weights.values():
        w["qkv"] = torch.cat([w.pop(k) for k in ("q_proj", "k_proj", "v_proj")])
        if rank >= 2:
            w["gate_up"] = torch.cat([w.pop("gate_proj"), w.pop("up_proj")])
    return cfg, weights


def stats(path):
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    result = {}
    select = {
        "ownerqwen": "owner_qwen::qkv",
        "owner_wait": "wait<true>",
        "requester_wait": "wait<false>",
        "reply": "owner_mailbox::reply",
        "state_submit": "owner_mailbox::submit(",
        "trt": "fmhaSm100",
        "gate_up": "DualGemm",
    }
    for e in events:
        if e.get("cat") != "kernel" or not e.get("args", {}).get("graph id"):
            continue
        name = e["name"]
        kind = next((k for k, s in select.items() if s in name), None)
        if kind is None and any(s in name.lower() for s in ("nvjet", "gemm", "gemv")):
            kind = "other_gemm"
        if kind:
            key = f'{e["args"]["stream"]}/{kind}'
            result.setdefault(key, []).append(e["dur"])
    return {
        k: {"n": len(z), "median_us": statistics.median(z), "total_us": sum(z)}
        for k, z in result.items()
    }


def worker(rank, pipe, barrier, a):
    try:
        run(rank, pipe, barrier, a)
    except BaseException:
        # Wake peer host barriers and notify the supervisor immediately.
        # Keep the traceback's CUDA allocations alive until the supervisor
        # has ordered the remaining workers to stop using their mappings.
        message = f"GPU {rank}: {traceback.format_exc()}"
        try:
            pipe.send(("error", message))
            barrier.abort()
            pipe.poll(a.timeout)
        except (BrokenPipeError, EOFError, OSError):
            pass
        raise
    finally:
        pipe.close()


@torch.inference_mode()
def run(rank, pipe, barrier, a):
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    sender = rank - 2
    b, n, layers = a.batch, a.length, a.layers
    page = 16
    pages = math.ceil((n + 1) / page)
    slots = (b * pages + 1) * page
    shape = (layers // 4, 2, 2, slots, KV_HEADS, HEAD_DIM)
    g = MailboxGeometry(layers, 4, b, n + 1, QUERY_HEADS)
    # Scalar outcome changes each real step via freshly generated Q/K/V. Only
    # latest rows are overwritten. Each layer has exactly one physical owner.
    store = native.allocate(math.prod(shape) * 2, dev)
    own = store.view(DTYPE).view(shape)
    gen = torch.Generator(device=dev).manual_seed(a.seed + rank)
    own.normal_(std=0.3, generator=gen)
    own[:, :, :, 0].zero_()
    raw = native.allocate(g.nbytes, dev) if sender >= 0 else None
    if raw is not None:
        raw.zero_()
    torch.cuda.synchronize(dev)
    pipe.send(
        (
            "handle",
            (
                native.export_handle(store),
                native.export_handle(raw) if raw is not None else None,
            ),
        )
    )
    handles = pipe.recv()
    progress(rank, "received canonical allocation handles")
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
    cfg, w = projections(rank, a.model, layers)
    progress(rank, "resident weight loading complete")
    eps = cfg["rms_norm_eps"]
    inv_freq = 1.0 / (
        cfg["rope_theta"]
        ** (torch.arange(0, HEAD_DIM, 2, device=dev, dtype=torch.float32) / HEAD_DIM)
    )
    rotation = torch.outer(
        torch.arange(cfg["max_position_embeddings"], device=dev, dtype=torch.float32),
        inv_freq,
    )
    trig = torch.cat((rotation.cos(), rotation.sin()), -1)
    warmup_owner_qwen_qkv()
    warmup_owner_mailbox()
    progress(rank, "mailbox and Qwen JIT warm")

    def hidden_slot(arena, owner):
        return arena.q[owner].view(-1)[: b * HIDDEN].view(b, HIDDEN // 128, 128)

    def projected_return(arena, owner):
        return arena.o[owner].view(-1)[: b * HIDDEN].view(b, HIDDEN)

    def remote_engine(owner, s, mode):
        if owner == s + 2:
            return False
        return mode != "q-only" and (a.scope == "all" or owner < 2)

    def prep(normed, weights, pos, loc, kv, target, flags, publish):
        packed = F.linear(normed, weights["qkv"]).view(
            b, QUERY_HEADS + 2 * KV_HEADS, 128
        )
        owner_mailbox_qwen_qkv(
            packed,
            weights["q_norm"],
            weights["k_norm"],
            trig,
            pos,
            kv[0],
            kv[1],
            loc,
            target,
            flags,
            eps,
            publish,
        )
        return target

    servers = {}
    for s, arena in enumerate(arenas):
        if rank == s + 2:
            continue
        service_stream = torch.cuda.Stream(device=dev)
        sws = torch.zeros(128 << 20, device=dev, dtype=torch.uint8)
        engine = NativePagedDecode(sws, b, QUERY_HEADS, page, n + 1, scale=SCALE)
        blocks = torch.zeros_like(arena.pages(b, page))
        lens = torch.ones(b, dtype=torch.int32, device=dev)
        row = torch.arange(b, device=dev)
        local_q = torch.zeros((b, QUERY_HEADS, HEAD_DIM), dtype=DTYPE, device=dev)
        local_attn = torch.empty_like(local_q)
        # Warm BLAS/graph kernels without signaling any live request.
        first = rank
        example = own[first // 4, s]
        tmp_input = torch.zeros(b, HIDDEN, device=dev, dtype=DTYPE)
        prep(
            tmp_input,
            w[first],
            lens.long() - 1,
            torch.zeros_like(lens),
            example,
            local_q,
            arena.flags[first],
            False,
        )
        engine.run(local_q, tuple(example), blocks, lens, out=local_attn)
        F.linear(local_attn.reshape(b, -1), w[first]["o_proj"])
        # Warm the exact out= GEMM used in the projected-return variant,
        # including its striding, pointer placement and cuBLAS entry point.
        if any(remote_engine(rank, s, m) and m == "hidden-qkvo" for m in a.modes):
            torch.mm(
                local_attn.reshape(b, -1),
                w[first]["o_proj"].T,
                out=projected_return(arena, rank),
            )
        torch.cuda.synchronize(dev)
        progress(rank, f"owner warmup for D{s} complete")
        for mode in a.modes:
            if not remote_engine(rank, s, mode):
                # The control uses the actual serving graph (already covered
                # by the real-plan/bitwise tests). Do not introduce additional
                # metadata or owner projection kernels in this control.
                server = ResidentGraph.from_trt_pages(
                    arena,
                    rank,
                    b,
                    {
                        i: (own[i // 4, s, 0], own[i // 4, s, 1])
                        for i in range(rank, layers, 4)
                    },
                    sws,
                    page_size=page,
                    scale=SCALE,
                    timeout_ns=TIMEOUT,
                    stream=service_stream,
                )
                servers[s, mode] = server.graph, server.stream, server
                progress(rank, f"prepared serving control for D{s} {mode}")
                continue
            graph = torch.cuda.CUDAGraph()
            progress(rank, f"begin owner capture D{s} {mode}")
            with torch.cuda.graph(graph, stream=service_stream):
                for i in range(rank, layers, 4):
                    owner_mailbox_wait(arena.flags[i], True, TIMEOUT)
                    if i == rank:
                        blocks.copy_(arena.pages(b, page), non_blocking=True)
                        lens.copy_(arena.lengths[:b], non_blocking=True)
                        pos = (lens - 1).long()
                        # Unquantized dense model positions are contiguous with
                        # no prefix eviction or custom position offsets here.
                        loc = blocks[row, pos // page].long() * page + pos % page
                    kv = own[i // 4, s]
                    projected = remote_engine(rank, s, mode)
                    if projected:
                        normed = hidden_slot(arena, rank).view(b, HIDDEN)
                        prep(normed, w[i], pos, loc, kv, local_q, arena.flags[i], False)
                        qi = local_q
                    else:
                        qi = arena.q[rank, :b]
                    out = (
                        local_attn
                        if projected and mode == "hidden-qkvo"
                        else arena.o[rank, :b]
                    )
                    engine.run(qi, (kv[0], kv[1]), blocks, lens, out=out)
                    if projected and mode == "hidden-qkvo":
                        # Write O projection directly into D's activation slot.
                        torch.mm(
                            out.reshape(b, -1),
                            w[i]["o_proj"].T,
                            out=projected_return(arena, rank),
                        )
                    owner_mailbox_reply(arena.flags[i])
            servers[s, mode] = (
                graph,
                service_stream,
                (blocks, lens, local_q, local_attn, sws, engine),
            )
            progress(rank, f"end owner capture D{s} {mode}")
    graphs = {}
    result = {}
    if sender >= 0:
        mapped = [
            (
                store
                if o == rank
                else native.import_handle(handles[o][0], store.numel(), dev)
            )
            .view(DTYPE)
            .view(shape)
            for o in range(4)
        ]
        kv = [mapped[i % 4][i // 4, sender] for i in range(layers)]
        arena = arenas[sender]
        block_ids = (
            (torch.randperm(b * pages, device=dev, generator=gen) + 1)
            .int()
            .view(b, pages)
        )
        table = (
            (
                block_ids[:, :, None] * page
                + torch.arange(page, device=dev, dtype=torch.int32)
            )
            .reshape(b, -1)[:, : n + 1]
            .contiguous()
        )
        lengths = torch.full((b,), n, device=dev, dtype=torch.int32)
        req = torch.arange(b, device=dev, dtype=torch.int32)
        src = torch.randn(b, HIDDEN, dtype=DTYPE, device=dev, generator=gen)
        engine = NativePagedDecode(
            torch.zeros(128 << 20, device=dev, dtype=torch.uint8),
            b,
            QUERY_HEADS,
            page,
            n + 1,
            scale=SCALE,
        )
        local_q = torch.empty(b, QUERY_HEADS, 128, device=dev, dtype=DTYPE)
        pos = lengths.long() - 1
        loc = table[req.long(), pos].long()

        def mlp(state, wx):
            x = F.rms_norm(
                state, (HIDDEN,), weight=wx["post_attention_layernorm"], eps=eps
            )
            return state + F.linear(dual_gemm_swiglu(x, wx["gate_up"]), wx["down_proj"])

        h = F.rms_norm(src, (HIDDEN,), weight=w[rank]["input_layernorm"], eps=eps)
        prep(h, w[rank], pos, loc, kv[rank], local_q, arena.flags[rank], False)
        engine.run(local_q, tuple(kv[rank]), block_ids, lengths)
        mlp(src, w[rank])
        torch.cuda.synchronize(dev)
        progress(rank, "D attention/MLP warmup complete")
        for mode in a.modes:
            progress(rank, f"begin D capture {mode}")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                arena.publish_pages(table, req, lengths, page)
                state = src
                for i in range(layers):
                    wx = w[i]
                    o = i % 4
                    h = F.rms_norm(
                        state, (HIDDEN,), weight=wx["input_layernorm"], eps=eps
                    )
                    projected = remote_engine(o, sender, mode)
                    if projected:
                        owner_mailbox_submit(
                            h.view(b, HIDDEN // 128, 128),
                            hidden_slot(arena, o),
                            arena.flags[i],
                        )
                    else:
                        prep(
                            h,
                            wx,
                            pos,
                            loc,
                            kv[i],
                            arena.q[o, :b] if o != rank else local_q,
                            arena.flags[i],
                            o != rank,
                        )
                    if o != rank:
                        attn = arena.wait_output(i, o, b, TIMEOUT)
                    else:
                        attn = engine.run(
                            local_q, (kv[i][0], kv[i][1]), arena.pages(b, page), lengths
                        )
                    x = (
                        projected_return(arena, o)
                        if projected and mode == "hidden-qkvo"
                        else F.linear(attn.reshape(b, -1), wx["o_proj"])
                    )
                    state = mlp(state + x, wx)
            graphs[mode] = graph, state
            progress(rank, f"end D capture {mode}")
    torch.cuda.synchronize()
    progress(rank, "all graphs locally ready")
    barrier.wait()
    baseline = None
    kv_reference = {}
    samples = {m: [] for m in a.modes}
    errors = {}
    for repeat in range(a.warmup + a.samples):
        for mode in a.modes[repeat % len(a.modes) :] + a.modes[: repeat % len(a.modes)]:
            if repeat == 0:
                progress(rank, f"arming initial {mode}")
            for s in range(2):
                if (s, mode) in servers:
                    graph, stream, _ = servers[s, mode]
                    with torch.cuda.stream(stream):
                        graph.replay()
            barrier.wait()
            if sender >= 0:
                if repeat == 0:
                    progress(rank, f"starting D graph {mode}")
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                graphs[mode][0].replay()
                end.record()
                end.synchronize()
                if repeat == 0:
                    progress(rank, f"completed D graph {mode}")
                if repeat >= a.warmup:
                    samples[mode].append(start.elapsed_time(end) * 1000)
                final = graphs[mode][1]
                if repeat == 0:
                    if baseline is None:
                        assert mode == "q-only"
                        baseline = final.clone()
                        kv_reference = {
                            i: (kv[i][0][loc].clone(), kv[i][1][loc].clone())
                            for i in range(layers)
                        }
                    delta = (final.float() - baseline.float()).abs()
                    largest = delta.max().item()
                    denom = baseline.float().square().mean().sqrt().item()
                    rms = delta.square().mean().sqrt().item() / denom
                    kmax = max(
                        (kv[i][j][loc].float() - kv_reference[i][j].float())
                        .abs()
                        .max()
                        .item()
                        for i in range(layers)
                        for j in range(2)
                    )
                    errors[mode] = {
                        "hidden_max_abs": largest,
                        "hidden_relative_rms": rms,
                        "max_abs_latest_kv": kmax,
                    }
                    torch.testing.assert_close(final, baseline, rtol=0.025, atol=0.02)
                    if not math.isfinite(kmax) or kmax > 0.04:
                        raise AssertionError(f"KV differs: {kmax}")
            for s in range(2):
                if (s, mode) in servers:
                    servers[s, mode][1].synchronize()
            barrier.wait()
    if sender >= 0:
        result = {
            m: dict(median_us=statistics.median(v), samples_us=v, **errors[m])
            for m, v in samples.items()
        }
        print(
            f"rank {rank}",
            {
                m: (
                    round(x["median_us"], 1),
                    x["hidden_max_abs"],
                    x["max_abs_latest_kv"],
                )
                for m, x in result.items()
            },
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
                for s in range(2):
                    if (s, mode) in servers:
                        gr, st, _ = servers[s, mode]
                        with torch.cuda.stream(st):
                            gr.replay()
                barrier.wait()
                if sender >= 0:
                    graphs[mode][0].replay()
                torch.cuda.synchronize()
                barrier.wait()
            dest = a.trace_dir / f"project-{mode}-gpu{rank}.json.gz"
            pf.export_chrome_trace(str(dest))
            result.setdefault(mode, {})["cupti"] = stats(dest)
    pipe.send(("result", result))
    barrier.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--scope", choices=("all", "prefill"), default="all")
    p.add_argument("--seed", type=int, default=19)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=("q-only", "hidden-qkv", "hidden-qkvo"),
        default=["q-only", "hidden-qkv", "hidden-qkvo"],
    )
    p.add_argument("--trace-dir", type=Path)
    p.add_argument(
        "--timeout",
        type=int,
        default=240,
        help="Whole phase timeout, with immediate cross-worker error detection",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if (
        min(a.batch, a.length, a.layers, a.samples, a.warmup) < 1
        or a.layers % 4
        or a.layers > 36
        or a.modes[0] != "q-only"
    ):
        p.error(
            "Require positive sizes, layers divisible by four <=36, and q-only as the first control"
        )
    if a.trace_dir:
        a.trace_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4, timeout=a.timeout)
    jobs = []
    pipes = []

    def collect(label):
        pending = {channel: i for i, channel in enumerate(pipes)}
        result = [None] * len(pipes)
        deadline = time.monotonic() + a.timeout
        while pending:
            ready = wait(pending, timeout=max(0, deadline - time.monotonic()))
            if not ready:
                raise TimeoutError(
                    f"Waiting for {label} from GPU(s) {sorted(pending.values())}"
                )
            for channel in ready:
                rank = pending.pop(channel)
                kind, res = channel.recv()
                if kind != label:
                    raise RuntimeError(
                        f"GPU {rank} expected {label}, received {kind}: {res}"
                    )
                result[rank] = res
        return result

    try:
        for r in range(4):
            p, c = ctx.Pipe()
            j = ctx.Process(target=worker, args=(r, c, barrier, a))
            j.start()
            c.close()
            jobs.append(j)
            pipes.append(p)
        handles = collect("handle")
        for p in pipes:
            p.send(handles)
        rs = collect("result")
        for j in jobs:
            j.join(10)
            if j.exitcode != 0:
                raise RuntimeError(f"CUDA worker failed process status {j.exitcode}")
        a.output.write_text(
            json.dumps({"args": vars(a), "workers": rs}, default=str, indent=2) + "\n"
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
        for p in pipes:
            p.close()


if __name__ == "__main__":
    main()
