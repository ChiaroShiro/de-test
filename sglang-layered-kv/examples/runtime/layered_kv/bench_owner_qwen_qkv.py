"""Compare BF16 decode Q/K RMSNorm+RoPE+store+publish against stock GPU operations."""

import argparse
import json
import math
import multiprocessing as mp
import statistics
from pathlib import Path

import torch

from sglang.kernels.ops.attention.rope import apply_rope_with_cos_sin_cache_inplace
from sglang.kernels.ops.communication.owner_mailbox import (
    owner_mailbox_submit_kv,
    owner_mailbox_wait,
    owner_mailbox_reply,
    warmup_owner_mailbox,
)
from sglang.kernels.ops.communication.owner_qwen_qkv import owner_mailbox_qwen_qkv
from sglang.kernels.ops.layernorm.norm import fused_inplace_qknorm
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.srt.mem_cache.layered_kv import native


def export_planes(pipe, owner, nbytes, nq, nk, capacity):
    torch.cuda.set_device(owner)
    raw = native.allocate(nbytes, owner)
    raw.zero_()
    torch.cuda.synchronize(owner)
    pipe.send(native.export_handle(raw))
    scratch = None
    while True:
        packet = pipe.recv()
        if packet is None:
            break
        if packet[0] == "map":
            _, handle, max_b = packet
            scratch = native.import_handle(handle, 256 + max_b * nq * 128 * 2, owner)
            flags = scratch[:256].view(torch.int32)
            qout = scratch[256:].view(torch.bfloat16).view(max_b, nq, 128)
            kv = raw.view(torch.bfloat16).view(2, capacity, nk, 128)
            warmup_owner_mailbox()
            pipe.send("mapped")
        elif packet[0] == "observe":
            _, b, loc = packet
            indices = torch.tensor(loc, device=torch.device("cuda", owner))
            owner_mailbox_wait(flags, True, 8_000_000_000)
            # Snapshots are made by the physical owner *after* the acquire.
            # The requester cannot recycle its Q or canonical slots until it
            # receives the matching reply.
            qs = qout[:b].clone()
            ks = kv[0][indices]
            vs = kv[1][indices]
            owner_mailbox_reply(flags)
            pipe.send(
                tuple(
                    x.view(torch.uint16).cpu().numpy().tobytes() for x in (qs, ks, vs)
                )
            )
        else:
            raise ValueError("Unexpected probe message")
    del scratch
    pipe.close()


def fixture(config, layer, device):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    path = Path(config)
    if not path.is_dir():
        path = Path(snapshot_download(config, local_files_only=True))
    cfg = json.loads((path / "config.json").read_text())
    if (
        cfg.get("architectures") != ["Qwen3ForCausalLM"]
        or cfg.get("head_dim") != 128
        or cfg.get("rope_scaling")
    ):
        raise ValueError("Expected ordinary Qwen3 full-rotary BF16")
    names = [
        f"model.layers.{layer}.self_attn.{part}.weight"
        for part in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm")
    ]
    tensors = {}
    for name in path.glob("*.safetensors"):
        with safe_open(str(name), framework="pt", device="cpu") as f:
            for key in set(names) & set(f.keys()):
                tensors[key] = f.get_tensor(key).to(device=device, dtype=torch.bfloat16)
    proj, qw, kw = (
        torch.cat([tensors[k] for k in names[:3]]),
        tensors[names[3]],
        tensors[names[4]],
    )
    return cfg, proj, qw, kw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner", type=int, default=0)
    p.add_argument("--compute", type=int, default=2)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--layer", type=int, default=13)
    p.add_argument(
        "--local",
        action="store_true",
        help="Use same-device authoritative KV and no request ticket",
    )
    p.add_argument("--batch", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--samples", type=int, default=9)
    p.add_argument(
        "--compare-count-scope",
        action="store_true",
        help="Compare GPU- vs system-scope RMW with the same final system release",
    )
    p.add_argument("--iterations", type=int, default=64)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(a.batch) < 1 or a.compute == a.owner:
        p.error("Use a real owner peer and positive batch sizes")
    dev = torch.device("cuda", a.compute)
    torch.cuda.set_device(dev)
    cfg, proj, qw, kw = fixture(a.model, a.layer, dev)
    nq, nk, dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], 128
    max_pos = cfg["max_position_embeddings"]
    rot = torch.arange(0, dim, 2, device=dev, dtype=torch.float32) / dim
    f = torch.outer(
        torch.arange(max_pos, device=dev, dtype=torch.float32),
        1.0 / (cfg["rope_theta"] ** rot),
    )
    table = torch.cat((f.cos(), f.sin()), dim=1)
    capacity = 1 + 3 * max(a.batch)
    size = 2 * capacity * nk * dim * 2
    ctx = mp.get_context("spawn")
    host, child = ctx.Pipe()
    process = ctx.Process(
        target=export_planes,
        args=(child, a.compute if a.local else a.owner, size, nq, nk, capacity),
    )
    process.start()
    child.close()
    results = {}
    try:
        if not host.poll(90):
            raise TimeoutError("KV owner did not export its allocation")
        raw = native.import_handle(host.recv(), size, dev)
        canonical = raw.view(torch.bfloat16).view(2, capacity, nk, dim)
        shared = None
        if a.compare_count_scope:
            if a.local:
                raise ValueError("Counter scope comparison requires a remote publisher")
            shared = native.allocate(256 + max(a.batch) * nq * dim * 2, dev)
            shared.zero_()
            torch.cuda.synchronize()
            host.send(("map", native.export_handle(shared), max(a.batch)))
            if host.recv() != "mapped":
                raise RuntimeError("Owner did not map the probe activations")
        gen = torch.Generator(device=dev).manual_seed(1947)
        for b in a.batch:
            hidden = torch.randn(
                b, cfg["hidden_size"], device=dev, dtype=torch.bfloat16, generator=gen
            )
            packed = torch.nn.functional.linear(hidden, proj).view(b, nq + 2 * nk, dim)
            qout = (
                shared[256:].view(torch.bfloat16).view(-1, nq, dim)[:b]
                if shared is not None
                else torch.empty((b, nq, dim), device=dev, dtype=torch.bfloat16)
            )
            pos = torch.tensor(
                [max_pos - 1, 0, 8191, 127] * math.ceil(b / 4), device=dev
            )[:b].contiguous()
            loc = (2 + 3 * torch.arange(b, device=dev)).long()
            flags = (
                shared[:256].view(torch.int32)
                if shared is not None
                else torch.zeros(64, dtype=torch.int32, device=dev)
            )
            flags.zero_()
            # Real native communication oracle on the same mapped K/V rows.
            base = packed.clone()
            qs, ks, vs = base.split((nq, nk, nk), dim=1)
            fused_inplace_qknorm(qs, ks, qw, kw, cfg["rms_norm_eps"], head_dim=dim)
            apply_rope_with_cos_sin_cache_inplace(qs, ks, table, pos, is_neox=True)
            reference = (qs.clone(), ks.clone(), vs.clone())

            def fused(scope=False):
                owner_mailbox_qwen_qkv(
                    packed,
                    qw,
                    kw,
                    table,
                    pos,
                    canonical[0],
                    canonical[1],
                    loc,
                    qout,
                    flags,
                    cfg["rms_norm_eps"],
                    not a.local,
                    device_counter=scope,
                )

            fused()
            torch.cuda.synchronize()
            if flags[0].item() != int(not a.local) or flags[16].item() != 0:
                raise RuntimeError(
                    "Fused producer failed to publish exactly one complete batch"
                )
            count = [
                (v != ref).count_nonzero().item()
                for v, ref in zip(
                    (qout, canonical[0][loc], canonical[1][loc]), reference
                )
            ]
            errors = [
                (v.float() - ref.float()).abs().max().item()
                for v, ref in zip(
                    (qout, canonical[0][loc], canonical[1][loc]), reference
                )
            ]
            print("batch", b, "Q/K/V neq", count, "max", errors, flush=True)
            results[str(b)] = {"bf16_mismatches": count, "max_abs": errors}
            if any(count):
                a.output.write_text(json.dumps(results, indent=2) + "\n")
                raise RuntimeError("Q/K/V producer disagrees with stock BF16 boundary")
            if a.compare_count_scope:
                flags.zero_()
                qout.zero_()
                canonical[:, loc] = 0
                fused(True)
                torch.cuda.synchronize()
                if flags[0].item() != int(not a.local) or flags[16].item() != 0:
                    raise RuntimeError(
                        "Device-counter path did not publish one complete batch"
                    )
                for v, ref in zip(
                    (qout, canonical[0][loc], canonical[1][loc]), reference, strict=True
                ):
                    torch.testing.assert_close(v, ref, rtol=0, atol=0)
                for scope in (False, True):
                    flags.zero_()
                    qout.zero_()
                    canonical[:, loc] = 0
                    # This synchronization establishes the cleared initial
                    # state. Validation after the subsequent launch depends
                    # only on release/acquire, with both kernels in flight.
                    torch.cuda.synchronize()
                    host.send(("observe", b, loc.cpu().tolist()))
                    fused(scope)
                    owner_mailbox_wait(flags, False, 8_000_000_000)
                    observed = host.recv()
                    for bits, ref in zip(observed, reference, strict=True):
                        assert (
                            bits
                            == ref.contiguous()
                            .view(torch.uint16)
                            .cpu()
                            .numpy()
                            .tobytes()
                        ), "Remote-acquire visibility error"
                    torch.cuda.synchronize()
                results[str(b)]["remote_acquire_bit_exact_both_scopes"] = True

            def baseline():
                fused_inplace_qknorm(qs, ks, qw, kw, cfg["rms_norm_eps"], head_dim=dim)
                apply_rope_with_cos_sin_cache_inplace(qs, ks, table, pos, is_neox=True)
                if a.local:
                    store_cache(
                        ks.view(b, -1),
                        vs.view(b, -1),
                        canonical[0].view(capacity, -1),
                        canonical[1].view(capacity, -1),
                        loc,
                        row_bytes=nk * dim * 2,
                        size_limit=capacity,
                    )
                else:
                    owner_mailbox_submit_kv(
                        qs, qout, ks, vs, canonical[0], canonical[1], loc, flags
                    )

            # Restore pristine QKV at identical cost in both graphs; the
            # stock in-place transforms must start from the same BF16 data.
            def measured_fused(device_counter=False):
                base.copy_(packed)
                owner_mailbox_qwen_qkv(
                    base,
                    qw,
                    kw,
                    table,
                    pos,
                    canonical[0],
                    canonical[1],
                    loc,
                    qout,
                    flags,
                    cfg["rms_norm_eps"],
                    not a.local,
                    device_counter=device_counter,
                )

            labels = [
                "stock_norm_rope_store" if a.local else "stock_norm_rope_submit",
                "one_kernel",
            ]
            if a.compare_count_scope:
                labels.append("one_kernel_gpu_counter")
            for label in labels:
                flags.zero_()
                if label.startswith("stock"):
                    base.copy_(packed)
                    baseline()
                else:
                    measured_fused(label == "one_kernel_gpu_counter")
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(16):
                        if label.startswith("stock"):
                            base.copy_(packed)
                            baseline()
                        else:
                            measured_fused(label == "one_kernel_gpu_counter")
                graph.replay()
                torch.cuda.synchronize()
                times = []
                for _ in range(a.samples):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    start.record()
                    for _ in range(a.iterations):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    times.append(1000 * start.elapsed_time(end) / (16 * a.iterations))
                results[str(b)][label] = {
                    "median_us": statistics.median(times),
                    "samples_us": times,
                }
                print(b, label, statistics.median(times), flush=True)
                del graph
        torch.cuda.synchronize()
        del canonical, raw
        host.send(None)
        process.join(15)
        a.output.write_text(
            json.dumps({"args": vars(a), "cases": results}, default=str, indent=2)
            + "\n"
        )
    finally:
        host.close()
        if process.is_alive():
            process.terminate()
        process.join(10)


if __name__ == "__main__":
    main()
