"""Capture late-decode CUPTI steps and first-token OTLP request spans in PD serving."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import aiohttp
import grpc
from google.protobuf.json_format import MessageToDict
from opentelemetry.proto.collector.trace.v1 import (
    trace_service_pb2,
    trace_service_pb2_grpc,
)

from bench_long_decode import flush, generate


class Collector(trace_service_pb2_grpc.TraceServiceServicer):
    def __init__(self):
        self.batches = []
        self.lock = Lock()

    def Export(self, request, _context):
        batch = MessageToDict(request)
        with self.lock:
            self.batches.append(batch)
        return trace_service_pb2.ExportTraceServiceResponse()


def save(path: Path, result) -> None:
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def inputs(seed: int, length: int, count: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(32, 4096) for _ in range(length)] for _ in range(count)]


async def clear_caches(session, args) -> None:
    await asyncio.gather(
        *(flush(session, port) for port in (args.prefill_port, args.decode_port))
    )


async def nvlink_data() -> dict:
    start = time.time_ns()
    proc = await asyncio.create_subprocess_exec(
        "nvidia-smi",
        "nvlink",
        "-gt",
        "d",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        raw, _ = await asyncio.wait_for(proc.communicate(), timeout=4)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raw = b"NVLink data query timed out"
    return {
        "returncode": proc.returncode,
        "start_ns": start,
        "end_ns": time.time_ns(),
        "raw": raw.decode(errors="replace"),
    }


async def late_decode(session, args, length: int) -> None:
    await clear_caches(session, args)
    await asyncio.gather(
        *(
            generate(session, args.url, i, ids, 128)
            for i, ids in enumerate(inputs(124, 512, 8))
        )
    )
    cutoff = {2048: 1792, 8192: 7168}[length]
    thresholds = [cutoff - 384, cutoff - 128, cutoff]
    ready = [asyncio.Event() for _ in thresholds]
    progress = [0] * 8
    clocks = []

    def update(index: int, count: int, _meta) -> None:
        progress[index] = count
        for level, marker in zip(thresholds, ready, strict=True):
            if not marker.is_set() and min(progress) >= level:
                marker.set()
                clocks.append(
                    {
                        "threshold": level,
                        "positions": list(progress),
                        "wall_ns": time.time_ns(),
                    }
                )

    async def sample(level: int) -> dict:
        await ready[level].wait()
        before = progress.copy()
        result = await nvlink_data()
        return {
            **result,
            "before_positions": before,
            "after_positions": progress.copy(),
        }

    marker = f"o{length}-late"
    trace_dir = args.output / marker
    trace_dir.mkdir()
    trace_url = f"http://127.0.0.1:{args.decode_port}/start_profile"

    async def profile() -> None:
        await ready[-1].wait()
        sent = progress.copy()
        start_ns = time.time_ns()
        async with session.post(
            trace_url,
            json={
                "activities": ["CPU", "GPU"],
                "num_steps": args.steps,
                "detailed_annotations": True,
                "with_stack": False,
                "record_shapes": False,
                "output_dir": str(trace_dir),
                "profile_prefix": marker,
            },
        ) as response:
            body = await response.text()
            if response.status != 200:
                raise RuntimeError(
                    f"Profiler request failed: HTTP {response.status}: {body}"
                )
        save(
            trace_dir / "trigger.json",
            {
                "start_ns": start_ns,
                "ack_ns": time.time_ns(),
                "sent_positions": sent,
                "acknowledged_positions": progress.copy(),
                "thresholds": clocks,
            },
        )

    async with asyncio.TaskGroup() as group:
        requests = [
            group.create_task(
                generate(
                    session,
                    args.url,
                    i,
                    ids,
                    length,
                    request_id=f"{args.label}-{marker}-{i}",
                    observe=lambda n, meta, i=i: update(i, n, meta),
                )
            )
            for i, ids in enumerate(inputs(123, 512, 8))
        ]
        samples = [group.create_task(sample(i)) for i in (0, 1)]
        group.create_task(profile())
    save(
        trace_dir / "stream_stats.json",
        {
            "input_length": 512,
            "output_length": length,
            "completed": len(requests),
            "nvlink": [task.result() for task in samples],
            "output_ids": [task.result().output_ids for task in requests],
        },
    )
    deadline = time.monotonic() + 40
    while len(list(trace_dir.rglob("*.trace.json.gz"))) < 2:
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Expected both decode replicas' traces in {trace_dir}")
        await asyncio.sleep(0.2)
    print(f"Captured two late D traces for O{length} in {trace_dir}", flush=True)


async def ttft(session, args, collector: Collector) -> None:
    results = []
    for prompt_len, concurrency, waves in [(128, 1, 6), (8192, 1, 4), (8192, 4, 2)]:
        await clear_caches(session, args)
        prompts = inputs(2718, prompt_len, concurrency * waves)
        for wave in range(waves):

            async def one(index, ids):
                name = f"{args.label}-ttft-p{prompt_len}-c{concurrency}-r{wave}-{index}"
                trace_id = secrets.token_hex(16)
                first = {}
                last = {}

                def observe(count, meta):
                    nonlocal last
                    marker = {
                        "wall_ns": time.time_ns(),
                        "output_tokens": count,
                        "meta": meta,
                    }
                    if not first:
                        first.update(marker)
                    last = marker

                sent_ns = time.time_ns()
                request = await generate(
                    session,
                    args.url,
                    index,
                    ids,
                    32,
                    request_id=name,
                    observe=observe,
                    headers={"traceparent": f"00-{trace_id}-{secrets.token_hex(8)}-01"},
                )
                return {
                    "request_id": name,
                    "trace_id": trace_id,
                    "input_len": prompt_len,
                    "concurrency": concurrency,
                    "wave": wave,
                    "sent_wall_ns": sent_ns,
                    "client_ttft_ms": request.ttft_ms,
                    "first_event": first,
                    "last_event": last,
                    "first_token_id": request.output_ids[0],
                }

            results.extend(
                await asyncio.gather(
                    *[
                        one(i, prompts[wave * concurrency + i])
                        for i in range(concurrency)
                    ]
                )
            )
    save(args.output / "ttft_client.json", results)
    await asyncio.sleep(2)
    with collector.lock:
        save(args.output / "otlp.json", collector.batches)
    print(f"Captured {len(results)} TTFT requests in {args.output}", flush=True)


async def prefill_profile(session, args, prompt_len: int) -> None:
    await clear_caches(session, args)
    await asyncio.gather(
        *(
            generate(session, args.url, i, ids, 4)
            for i, ids in enumerate(inputs(124, prompt_len, 2))
        )
    )
    marker = f"p{prompt_len}-prefill"
    trace_dir = args.output / marker
    trace_dir.mkdir()
    steps = args.prefill_profile_steps or (2 if prompt_len == 128 else 4)
    async with session.post(
        f"http://127.0.0.1:{args.prefill_port}/start_profile",
        json={
            "activities": ["CPU", "GPU"],
            "num_steps": steps,
            "with_stack": False,
            "record_shapes": False,
            "detailed_annotations": True,
            "output_dir": str(trace_dir),
            "profile_prefix": marker,
        },
    ) as response:
        body = await response.text()
        if response.status != 200:
            raise RuntimeError(
                f"Prefill profiler request failed: {response.status} {body}"
            )
    waves = 2 if prompt_len == 128 else 1
    prompts = inputs(123, prompt_len, 2 * waves)
    requests = []
    for wave in range(waves):
        requests.extend(
            await asyncio.gather(
                *(
                    generate(
                        session,
                        args.url,
                        i,
                        ids,
                        4,
                        request_id=f"{args.label}-{marker}-w{wave}-{i}",
                    )
                    for i, ids in enumerate(prompts[wave * 2 : wave * 2 + 2])
                )
            )
        )
    # Extra short work lets a scheduler with an end-of-next-step stop flush.
    await asyncio.gather(
        *(
            generate(session, args.url, i, ids, 4)
            for i, ids in enumerate(inputs(125, 128, 2))
        )
    )
    save(
        trace_dir / "stream_stats.json",
        {
            "input_length": prompt_len,
            "output_length": 4,
            "concurrency": 2,
            "waves": waves,
            "ttft_ms": [request.ttft_ms for request in requests],
        },
    )
    deadline = time.monotonic() + 40
    while len(list(trace_dir.rglob("*.trace.json.gz"))) < 2:
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Expected both prefill replicas' traces in {trace_dir}")
        await asyncio.sleep(0.2)
    print(f"Captured two P traces for P{prompt_len} in {trace_dir}", flush=True)


async def run(args) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    collector = Collector()
    server = grpc.server(ThreadPoolExecutor(max_workers=4))
    trace_service_pb2_grpc.add_TraceServiceServicer_to_server(collector, server)
    server.add_insecure_port(f"127.0.0.1:{args.otlp_port}")
    server.start()
    try:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=600), read_bufsize=512 * 1024
        ) as session:
            if args.phase in ("both", "ttft"):
                await ttft(session, args, collector)
            if args.phase in ("both", "decode"):
                for length in args.output_length or (2048, 8192):
                    await late_decode(session, args, length)
            if args.phase == "prefill":
                for length in args.input_length or (128, 8192):
                    await prefill_profile(session, args, length)
    finally:
        server.stop(0).wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--phase", choices=("both", "ttft", "decode", "prefill"), default="both"
    )
    parser.add_argument(
        "--output-length", type=int, action="append", choices=(2048, 8192)
    )
    parser.add_argument(
        "--input-length", type=int, action="append", choices=(128, 8192)
    )
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--prefill-profile-steps", type=int, help="Prefill forwards per replica to capture, e.g. 1 for a single 8192-token chunk")
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--prefill-port", type=int, default=30001)
    parser.add_argument("--decode-port", type=int, default=30002)
    parser.add_argument("--otlp-port", type=int, default=4317)
    args = parser.parse_args()
    if args.prefill_profile_steps is not None and args.prefill_profile_steps < 1:
        parser.error("--prefill-profile-steps must be positive")
    args.output = args.output.resolve()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
