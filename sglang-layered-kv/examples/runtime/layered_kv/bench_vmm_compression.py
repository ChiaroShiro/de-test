"""Test CUDA VMM generic compression on real BF16 Qwen KV and a zero control.

Each measured allocation is the only GPU copy of its KV corpus. Inputs for
the A/B are prepared once with the local checkpoint and retained on the CPU.
"""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import statistics
from contextlib import contextmanager
from multiprocessing.reduction import recv_handle, send_handle
from pathlib import Path
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from cuda.bindings import driver as drv

from sglang.srt.mem_cache.layered_kv import native
from sglang.srt.utils.cuda_vmm_utils import (
    VmmReservation,
    align_up,
    check_drv,
    get_allocation_granularity,
    import_peer_handle,
    make_device_allocation_prop,
    tensor_from_pointer,
)

GENERIC = int(drv.CUmemAllocationCompType.CU_MEM_ALLOCATION_COMP_GENERIC)
POSIX = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR


@triton.jit
def _scan(source, partial, num_words: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    values = tl.load(
        source + offsets, mask=offsets < num_words, other=0, cache_modifier=".cg"
    )
    tl.store(partial + tl.program_id(0), tl.sum(values, axis=0))


@triton.jit
def _store(source, destination, words: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    data = tl.load(source + offsets, mask=offsets < words, other=0)
    tl.store(destination + offsets, data, mask=offsets < words)


def publish_pattern(buffer, corpus, pattern, writer):
    if writer == "host_copy":
        if pattern == "qwen":
            buffer.view(torch.bfloat16).view_as(corpus).copy_(corpus)
        else:
            buffer.zero_()
        return
    # Each tested allocation receives exactly the same SM store instructions
    # for both input patterns. Only one bounded local input tile is needed.
    words = buffer.view(torch.int32)
    host_words = corpus.view(torch.int32).view(-1)
    chunk_words = min(1 << 20, words.numel())
    staging = torch.empty(chunk_words, dtype=torch.int32, device=buffer.device)
    for start in range(0, words.numel(), chunk_words):
        count = min(chunk_words, words.numel() - start)
        if pattern == "qwen":
            staging[:count].copy_(host_words[start : start + count])
        else:
            staging[:count].zero_()
        _store[(triton.cdiv(count, 1024),)](
            staging, words[start : start + count], count, 1024
        )


def digest(tensor):
    return hashlib.sha256(
        memoryview(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
    ).hexdigest()


def attr(device, name):
    return int(
        check_drv(
            drv.cuDeviceGetAttribute(getattr(drv.CUdevice_attribute, name), device),
            name,
        )
    )


def properties(handle):
    prop = check_drv(
        drv.cuMemGetAllocationPropertiesFromHandle(handle),
        "actual allocation properties",
    )
    return dict(
        compression=int(prop.allocFlags.compressionType),
        gpu=int(prop.location.id),
        requested_handle_types=int(prop.requestedHandleTypes),
    )


@contextmanager
def allocation(label, size, device):
    if label == "cuda_malloc":
        data = native.allocate(size, device)
        yield data, {
            "kind": label,
            "mapped_bytes": size,
            "actual": None,
        }, native.export_handle(data)
        return
    share = label.endswith("_fd")
    requested = GENERIC if "generic" in label else 0
    prop = make_device_allocation_prop(
        device, handle_types=int(POSIX) if share else None
    )
    prop.allocFlags.compressionType = requested
    gran = get_allocation_granularity(prop)
    span = align_up(size, gran)
    arena = VmmReservation(span, prop, device, alignment=gran)
    fd = None
    data = None
    try:
        handle = arena.map(0, span, retain_handle=True)
        info = dict(
            kind=label,
            mapped_bytes=span,
            granularity_bytes=gran,
            requested_compression=requested,
            actual=properties(handle),
        )
        if share:
            try:
                fd = int(
                    check_drv(
                        drv.cuMemExportToShareableHandle(handle, POSIX, 0),
                        "export POSIX fd",
                    )
                )
                info["exported_posix_fd"] = True
            except RuntimeError as exc:
                info.update(exported_posix_fd=False, export_error=str(exc))
        data = tensor_from_pointer(arena.base, size, device_id=device)
        assert data.data_ptr() == arena.base and data.device.index == device
        yield data, info, fd
    finally:
        torch.cuda.synchronize(device)
        del data
        if fd is not None:
            os.close(fd)
        arena.close()


def measure(fn, device, repeats, samples):
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(repeats):
            fn()
    graph.replay()
    torch.cuda.synchronize(device)
    values = []
    for _ in range(samples):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000 / repeats)
    return {"us": values, "median_us": statistics.median(values)}


def decode_and_scan(buffer, q_host, args, samples):
    from sglang.srt.mem_cache.layered_kv.owner_resident import NativePagedDecode

    dev = buffer.device
    depth = args.layers
    n = args.tokens
    block_len = 16
    heads, dim = 8, 128
    k, v = buffer.view(torch.bfloat16).view(
        2, depth * n // block_len, block_len, heads, dim
    )
    q = q_host.to(dev)
    table = torch.arange(depth * n // block_len, device=dev, dtype=torch.int32).view(
        depth, -1
    )
    lengths = torch.full((args.batch,), n, dtype=torch.int32, device=dev)
    backend = NativePagedDecode(
        torch.empty(128 << 20, dtype=torch.uint8, device=dev),
        args.batch,
        32,
        block_len,
        n,
        scale=dim**-0.5,
    )
    outputs = torch.empty((depth, 32, dim), dtype=torch.bfloat16, device=dev)

    def attend():
        for i in range(0, depth, args.batch):
            backend.run(
                q[i : i + args.batch],
                (k, v),
                table[i : i + args.batch],
                lengths,
                out=outputs[i : i + args.batch],
            )

    ints = buffer.view(torch.int32)
    blocks = triton.cdiv(ints.numel(), 2048)
    partial = torch.empty(blocks, dtype=torch.int32, device=dev)

    def scan():
        _scan[(blocks,)](ints, partial, ints.numel(), 2048, num_warps=8)

    attend()
    scan()
    timing = {}
    if samples:
        for name, fn in (("decode_group_sweep", attend), ("streaming_read", scan)):
            t = measure(fn, dev, args.replays, samples)
            t["effective_gb_s"] = buffer.nbytes / (t["median_us"] * 1000)
            if name == "decode_group_sweep":
                t["median_us_per_group"] = t["median_us"] / (depth // args.batch)
            timing[name] = t
    return dict(
        timings=timing,
        output_sha256=digest(outputs),
        partial_sha256=digest(partial),
        storage_sha256=digest(buffer),
        nbytes=buffer.nbytes,
    )


def peer_worker(conn, args):
    torch.cuda.set_device(args.peer)
    tensor = None
    with conn:
        while True:
            command = conn.recv()
            if command is None:
                break
            kind, nbytes, span, ipc, q, pattern = command
            arena = None
            try:
                if kind == "cuda_malloc":
                    tensor = native.import_handle(ipc, nbytes, args.peer)
                    prop_info = None
                else:
                    fd = recv_handle(conn)
                    try:
                        handle = import_peer_handle(
                            None, fd, use_fabric=False, peer_rank=args.owner
                        )
                    finally:
                        os.close(fd)
                    try:
                        prop_info = properties(handle)
                        prop = check_drv(
                            drv.cuMemGetAllocationPropertiesFromHandle(handle),
                            "import properties",
                        )
                        gran = get_allocation_granularity(prop)
                        arena = VmmReservation(span, prop, args.peer, alignment=gran)
                        arena.map_existing(0, span, handle)
                    finally:
                        check_drv(drv.cuMemRelease(handle), "release imported handle")
                    tensor = tensor_from_pointer(
                        arena.base, nbytes, device_id=args.peer
                    )
                if pattern == "probe":
                    observed = tensor[:4].cpu().tolist()
                    tensor[4:8].copy_(
                        torch.tensor(
                            [11, 23, 37, 41], dtype=torch.uint8, device=args.peer
                        )
                    )
                    torch.cuda.synchronize(args.peer)
                    result = {"bytes_at_import": observed}
                else:
                    result = decode_and_scan(tensor, q, args, args.samples)
                result["imported_properties"] = prop_info
                reply = ("ok", result)
            except Exception as exc:
                reply = ("error", f"{type(exc).__name__}: {exc}")
            finally:
                torch.cuda.synchronize(args.peer)
                tensor = None
                if arena:
                    arena.close()
            # The exporter may free its backing allocation immediately after
            # our response. Drop even a legacy CUDA IPC mapping before ACK.
            conn.send(reply)


def send_mapping(conn, pid, label, size, alloc_info, handle, q, pattern):
    if handle is None:
        return {"unavailable": "no exportable handle"}
    conn.send(
        (
            label,
            size,
            alloc_info["mapped_bytes"],
            handle if label == "cuda_malloc" else None,
            q,
            pattern,
        )
    )
    if label != "cuda_malloc":
        send_handle(conn, handle, pid)
    status, result = conn.recv()
    return result if status == "ok" else {"unavailable": result}


@torch.inference_mode()
def actual_qwen(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3 import modeling_qwen3

    device = torch.device("cuda", args.owner)
    documents = (
        "gb200_results.md",
        "gb200_long_decode.md",
        "runtime_correctness.md",
        "gb200_owner_attention.md",
        "gb200_prefill_handoff.md",
        "ce_overlap.md",
    )
    if args.prompt_fixture is None:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        text = "\n\n".join((Path(__file__).parent / x).read_text() for x in documents)
        ids = tokenizer.encode(text, add_special_tokens=False)[: args.tokens]
    else:
        fixture = json.loads(args.prompt_fixture.read_text())["source"]
        ids = fixture["prompt_token_ids"]
        if (
            hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            != fixture["prompt_token_ids_sha256"]
        ):
            raise ValueError("Token fixture does not match its recorded SHA-256")
        documents = fixture["prompt_files"]
    if len(ids) != args.tokens:
        raise ValueError("The project text is shorter than the requested context")
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .eval()
        .to(device)
    )
    config = model.config
    assert (
        config.model_type,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    ) == ("qwen3", 32, 8, 128)
    selected = [i * config.num_hidden_layers // args.layers for i in range(args.layers)]
    assert len(set(selected)) == args.layers
    host = torch.empty(
        (2, args.layers, args.tokens, 8, 128),
        device="cpu",
        dtype=torch.bfloat16,
        pin_memory=True,
    )
    queries = torch.empty(
        (args.layers, 32, 128), device="cpu", dtype=torch.bfloat16, pin_memory=True
    )
    seen = set()
    registry = modeling_qwen3.ALL_ATTENTION_FUNCTIONS
    underlying = registry.get_interface("sdpa", modeling_qwen3.eager_attention_forward)

    def capture(layer, query, key, value, *rest, **options):
        if layer.layer_idx in selected:
            i = selected.index(layer.layer_idx)
            host[0, i].copy_(key[0].transpose(0, 1), non_blocking=True)
            host[1, i].copy_(value[0].transpose(0, 1), non_blocking=True)
            queries[i].copy_(query[0, :, -1, :], non_blocking=True)
            seen.add(i)
        return underlying(layer, query, key, value, *rest, **options)

    with patch.object(registry, "get_interface", return_value=capture):
        model(torch.tensor([ids], device=device), use_cache=False, logits_to_keep=1)
    torch.cuda.synchronize(device)
    assert len(seen) == args.layers
    del model
    torch.cuda.empty_cache()
    origin = dict(
        checkpoint=args.model,
        prompt_files=documents,
        prompt_token_ids=ids,
        prompt_token_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        captured_layers=selected,
        post_rope_q_sha256=digest(queries),
        kv_sha256=digest(host),
        kv_zero_fraction=(host == 0).sum().item() / host.numel(),
    )
    return host, queries, origin


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner", type=int, default=0)
    p.add_argument("--peer", type=int, default=2)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--replays", type=int, default=4)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--probe-only", action="store_true")
    p.add_argument(
        "--writer",
        choices=("host_copy", "sm_store"),
        default="host_copy",
        help="Publish corpus by H2D+zero-fill or identical SM stores from a bounded input tile",
    )
    p.add_argument(
        "--prompt-fixture",
        type=Path,
        help="Reproduce the exact token IDs stored in a previous benchmark JSON",
    )
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if (
        args.owner == args.peer
        or args.tokens % 16
        or args.layers % args.batch
        or min(
            args.tokens,
            args.layers,
            args.batch,
            args.samples,
            args.replays,
            args.rounds,
        )
        < 1
    ):
        p.error(
            "Use distinct GPUs, whole 16-token pages and a layer count divisible by batch"
        )
    torch.cuda.set_device(args.owner)
    torch.empty(1, device=f"cuda:{args.owner}")  # Create the primary context.
    result = {
        "model": args.model,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "owner": args.owner,
        "peer": args.peer,
        "tokens_per_sample": args.tokens,
        "batch": args.batch,
        "page_size": 16,
        "writer": args.writer,
        "sample_grouping": "Each B4 lane uses a different real model layer and its corresponding post-RoPE query; sweep all selected layers.",
        "replays_per_timing": args.replays,
        "samples_per_round": args.samples,
        "rounds": args.rounds,
        "gpu_name": torch.cuda.get_device_name(args.owner),
        "l2_bytes": attr(args.owner, "CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE"),
        "generic_compression_supported": attr(
            args.owner, "CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED"
        ),
        "posix_handle_supported": attr(
            args.owner,
            "CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED",
        ),
        "probes": {},
        "trials": [],
    }

    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    ctx = mp.get_context("spawn")
    conn, child = ctx.Pipe()
    worker = ctx.Process(target=peer_worker, args=(child, args))
    worker.start()
    child.close()
    try:
        for label in (
            "cuda_malloc",
            "vmm_none_fd",
            "vmm_generic_fd",
            "vmm_generic_private",
        ):
            try:
                with allocation(label, 2 << 20, args.owner) as (buffer, info, handle):
                    buffer[:8].zero_()
                    buffer[:4].copy_(
                        torch.tensor(
                            [17, 29, 43, 79], device=buffer.device, dtype=torch.uint8
                        )
                    )
                    torch.cuda.synchronize(args.owner)
                    remote = send_mapping(
                        conn,
                        worker.pid,
                        label,
                        buffer.nbytes,
                        info,
                        handle,
                        None,
                        "probe",
                    )
                    info["ipc"] = remote
                    if "bytes_at_import" in remote:
                        assert remote["bytes_at_import"] == [17, 29, 43, 79] and buffer[
                            4:8
                        ].cpu().tolist() == [11, 23, 37, 41]
                        info["bidirectional_ipc_alias"] = True
                    result["probes"][label] = info
            except RuntimeError as exc:
                result["probes"][label] = {"unavailable": str(exc)}
            print("probe", label, result["probes"][label], flush=True)
            save()
        if args.probe_only:
            return
        labels = ["cuda_malloc", "vmm_none_fd"]
        compressed = [
            k
            for k, v in result["probes"].items()
            if "generic" in k and v.get("actual", {}).get("compression") == GENERIC
        ]
        if not compressed:
            result["conclusion"] = "No generic-compressed allocation was granted"
            save()
            return
        labels = [k for k in labels if "unavailable" not in result["probes"][k]] + [
            compressed[0]
        ]
        corpus, queries, origin = actual_qwen(args)
        result["source"] = origin
        assert corpus.nbytes > result["l2_bytes"]
        result["logical_bytes"] = corpus.nbytes
        reference = {}
        zeros = hashlib.sha256(bytes(corpus.nbytes)).hexdigest()
        for rnd in range(args.rounds):
            for label in (labels if rnd % 2 == 0 else labels[::-1]):
                with allocation(label, corpus.nbytes, args.owner) as (
                    buffer,
                    info,
                    handle,
                ):
                    if "generic" in label and info["actual"]["compression"] != GENERIC:
                        raise RuntimeError(
                            "The full-size allocation did not receive generic compression"
                        )
                    trial = {"round": rnd, "allocation": info, "patterns": {}}
                    for pattern in ("qwen", "zero_control"):
                        publish_pattern(buffer, corpus, pattern, args.writer)
                        torch.cuda.synchronize(args.owner)
                        local = decode_and_scan(buffer, queries, args, args.samples)
                        remote = send_mapping(
                            conn,
                            worker.pid,
                            label,
                            buffer.nbytes,
                            info,
                            handle,
                            queries,
                            pattern,
                        )
                        expected = origin["kv_sha256"] if pattern == "qwen" else zeros
                        assert local["storage_sha256"] == expected
                        if "storage_sha256" in remote:
                            assert remote["storage_sha256"] == expected
                        if pattern not in reference:
                            reference[pattern] = local["output_sha256"]
                        same = local["output_sha256"] == reference[pattern]
                        target = {
                            "local": local,
                            "peer": remote,
                            "local_bitwise_matches_cuda_malloc": same,
                        }
                        if "output_sha256" in remote:
                            target["peer_bitwise_matches_cuda_malloc"] = (
                                remote["output_sha256"] == reference[pattern]
                            )
                        trial["patterns"][pattern] = target
                        print(
                            rnd,
                            label,
                            pattern,
                            "GB/s",
                            local["timings"]["streaming_read"]["effective_gb_s"],
                            "decode group us",
                            local["timings"]["decode_group_sweep"][
                                "median_us_per_group"
                            ],
                            "bitwise",
                            same,
                            flush=True,
                        )
                    result["trials"].append(trial)
                    save()
    finally:
        try:
            conn.send(None)
        except (EOFError, BrokenPipeError):
            pass
        conn.close()
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"Peer exited with {worker.exitcode}")


if __name__ == "__main__":
    main()
