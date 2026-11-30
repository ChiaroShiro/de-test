"""Measure token-position latency across controlled waves of PD requests."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import statistics
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import orjson

POSITION_BINS = (
    (2, 96),
    (97, 256),
    (257, 512),
    (513, 768),
    (769, 1024),
    (1025, 1536),
    (1537, 2048),
    (2049, 4096),
    (4097, 6144),
    (6145, 8192),
)


@dataclass
class Request:
    prompt: int
    first_chunk: int
    ttft_ms: float
    last_token_ms: float
    end_time: float
    sse_bytes: int
    gaps_ms: list[float]
    chunks: dict[int, int]
    output_ids: list[int]


def distribution(values: list[float]) -> dict:
    def percentile(q: float) -> float:
        index = q * (len(ordered) - 1)
        lower = int(index)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])

    ordered = sorted(values)
    return {
        "count": len(values),
        "mean_ms": statistics.fmean(values),
        "p50_ms": percentile(0.5),
        "p90_ms": percentile(0.9),
    }


async def generate(
    session,
    url: str,
    index: int,
    prompt: list[int],
    length: int,
    *,
    request_id: str | None = None,
    headers=None,
    observe=None,
) -> Request:
    payload = {
        "input_ids": prompt,
        "stream": True,
        "sampling_params": {
            "temperature": 0,
            "ignore_eos": True,
            "max_new_tokens": length,
        },
    }
    if request_id is not None:
        payload["rid"] = request_id
    start = time.perf_counter()
    previous = 0
    first_count = 0
    first_time = last_time = start
    gaps = []
    counts = Counter()
    output_ids = []
    metadata = {}
    sse_bytes = 0
    request_kwargs = {"json": payload}
    if headers is not None:
        request_kwargs["headers"] = headers
    async with session.post(f"{url}/generate", **request_kwargs) as response:
        if response.status != 200:
            raise RuntimeError(
                f"Generation failed: {response.status} {await response.text()}"
            )
        async for line in response.content:
            timestamp = time.perf_counter()
            sse_bytes += len(line)
            if not line.startswith(b"data:"):
                continue
            event = line[5:].strip()
            if event == b"[DONE]":
                continue
            data = orjson.loads(event)
            meta = data.get("meta_info") or {}
            completion = meta.get("completion_tokens", previous)
            if completion < previous:
                raise RuntimeError("Server completion_tokens decreased")
            if completion == previous:
                continue
            metadata = meta
            width = completion - previous
            ids = data.get("output_ids", [])
            if len(ids) == completion:
                output_ids = ids
            elif len(ids) == width:
                output_ids.extend(ids)
            else:
                raise RuntimeError(
                    f"Expected {completion} cumulative or {width} delta output IDs"
                )
            if previous == 0:
                first_time = timestamp
                first_count = completion
            else:
                gaps.extend([(timestamp - last_time) * 1000 / width] * width)
            counts[width] += 1
            previous = completion
            last_time = timestamp
            if observe is not None:
                observe(completion, meta)
    if (
        previous != length
        or len(output_ids) != length
        or len(gaps) != length - first_count
    ):
        raise RuntimeError(f"Expected {length} output tokens, received {previous}")
    if metadata.get("prompt_tokens") != len(prompt):
        raise RuntimeError(f"Unexpected prompt length in {metadata}")
    if metadata.get("cached_tokens", 0):
        raise RuntimeError(
            f"Unexpected prefix cache hit: {metadata['cached_tokens']} tokens"
        )
    return Request(
        index,
        first_count,
        (first_time - start) * 1000,
        (last_time - start) * 1000,
        last_time,
        sse_bytes,
        gaps,
        dict(counts),
        output_ids,
    )


async def flush(session, port: int) -> None:
    async with session.post(
        f"http://127.0.0.1:{port}/flush_cache?timeout=20"
    ) as response:
        message = await response.text()
        if response.status != 200 or "Cache flushed" not in message:
            raise RuntimeError(
                f"Could not flush port {port}: {response.status} {message}"
            )


async def prime_pd_connections(session, args):
    """Warm up the four rank pairs, including their bootstrap connections."""
    nonce = uuid.uuid4().hex
    room_base = int(nonce[:12], 16)
    rng = random.Random(args.seed + 2)

    async def post(port, payload):
        async with session.post(
            f"http://127.0.0.1:{port}/generate", json=payload
        ) as response:
            response.raise_for_status()
            return await response.json()

    for p in range(2):
        for d in range(2):
            req = {
                "rid": f"ttft-prime-{nonce}-{p}-{d}",
                "bootstrap_host": "127.0.0.1",
                "bootstrap_port": args.bootstrap_port,
                "bootstrap_room": room_base + p * 2 + d,
                "input_ids": [rng.randrange(32, 4096) for _ in range(args.input_len)],
                "sampling_params": {
                    "temperature": 0,
                    "ignore_eos": True,
                    "max_new_tokens": 2,
                },
            }
            _, decoded = await asyncio.gather(
                post(args.prefill_port, {**req,"routed_dp_rank":p}),
                post(args.decode_port, {**req,"routed_dp_rank":d,"disagg_prefill_dp_rank":p}),
            )
            if decoded.get("meta_info",{}).get("completion_tokens") != 2:
                raise RuntimeError(f"Connection warmup failed for P{p}→D{d}: {decoded}")


async def run_case(args, session, concurrency: int, length: int) -> dict:
    rounds = args.serial_rounds if concurrency == 1 else args.concurrent_rounds
    await asyncio.gather(
        *(flush(session, port) for port in (args.prefill_port, args.decode_port))
    )
    warm_rng = random.Random(args.seed + 1)
    await asyncio.gather(
        *(
            generate(
                session,
                args.url,
                i,
                [warm_rng.randrange(32, 4096) for _ in range(args.input_len)],
                256,
            )
            for i in range(concurrency)
        )
    )
    rng = random.Random(args.seed)
    request_tpots = []
    ttfts = []
    wave_rates = []
    wave_client_cpu = []
    raw_requests = []
    bins = defaultdict(list)
    chunks = Counter()
    for repeat in range(rounds):
        prompts = [
            [rng.randrange(32, 4096) for _ in range(args.input_len)]
            for _ in range(concurrency)
        ]
        start = time.perf_counter()
        start_cpu = time.process_time()
        wave = await asyncio.gather(
            *(
                generate(session, args.url, repeat * concurrency + i, prompt, length)
                for i, prompt in enumerate(prompts)
            )
        )
        wave_rates.append(
            concurrency * length / (max(r.end_time for r in wave) - start)
        )
        wave_client_cpu.append(
            (time.process_time() - start_cpu) / (time.perf_counter() - start)
        )
        for r in wave:
            ttfts.append(r.ttft_ms)
            request_tpots.append((r.last_token_ms - r.ttft_ms) / len(r.gaps_ms))
            chunks.update(r.chunks)
            for lower, upper in POSITION_BINS:
                start_index = max(lower - r.first_chunk - 1, 0)
                stop_index = max(upper - r.first_chunk, 0)
                if start_index < stop_index:
                    bins[(lower, min(upper, length))].extend(
                        r.gaps_ms[start_index:stop_index]
                    )
            raw_requests.append(
                {
                    "prompt_index": r.prompt,
                    "first_chunk": r.first_chunk,
                    "ttft_ms": r.ttft_ms,
                    "last_token_ms": r.last_token_ms,
                    "sse_bytes": r.sse_bytes,
                    "chunks_by_token_count": r.chunks,
                    "gaps_ms": r.gaps_ms,
                    "output_ids": r.output_ids,
                }
            )
    result = {
        "input_tokens": args.input_len,
        "output_tokens_per_request": length,
        "concurrency": concurrency,
        "waves": rounds,
        "completed_requests": len(ttfts),
        "completed_output_tokens": len(ttfts) * length,
        "total_stream_chunks_by_token_count": dict(sorted(chunks.items())),
        "ttft": distribution(ttfts),
        "per_request_tpot": distribution(request_tpots),
        "wave_output_tokens_per_s": wave_rates,
        "median_wave_output_tokens_per_s": statistics.median(wave_rates),
        "total_sse_bytes": sum(r["sse_bytes"] for r in raw_requests),
        "wave_client_cpu_cores": wave_client_cpu,
        "first_chunk_max_tokens": max(x["first_chunk"] for x in raw_requests),
        "position_itl": [
            {
                "first_token_position": lower,
                "last_token_position": upper,
                **distribution(values),
            }
            for (lower, upper), values in bins.items()
            if values
        ],
    }
    path = args.output / f"c{concurrency}-o{length}-raw.json"
    path.write_bytes(orjson.dumps(raw_requests, option=orjson.OPT_NON_STR_KEYS))
    result["output_id_sha256"] = [
        hashlib.sha256(orjson.dumps(r["output_ids"])).hexdigest() for r in raw_requests
    ]
    print(json.dumps(result), flush=True)
    return result


async def run(args) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(
        timeout=timeout, json_serialize=json.dumps, read_bufsize=512 * 1024
    ) as session:
        if args.prime_pd_connections:
            await prime_pd_connections(session, args)
        cases = []
        for concurrency, length in args.shape:
            cases.append(await run_case(args, session, concurrency, length))
            metadata = {
                "mode": args.label,
                "seed": args.seed,
                "warmup_output": 256,
                "prewarmed_all_pd_rank_pairs": args.prime_pd_connections,
                "cases": cases,
            }
            (args.output / "summary.json").write_text(
                json.dumps(metadata, indent=2) + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--prefill-port", type=int, default=30001)
    parser.add_argument("--decode-port", type=int, default=30002)
    parser.add_argument("--bootstrap-port", type=int, default=8998)
    parser.add_argument(
        "--prime-pd-connections",
        action="store_true",
        help="Prime all four P/D rank pairs before each run's cache flush and distinct-seed warmup",
    )
    parser.add_argument("--input-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--serial-rounds", type=int, default=4)
    parser.add_argument("--concurrent-rounds", type=int, default=3)
    parser.add_argument(
        "--shape", nargs=2, type=int, action="append", metavar=("CONCURRENCY", "OUTPUT")
    )
    args = parser.parse_args()
    args.shape = args.shape or [
        (c, length) for c in (1, 8) for length in (96, 512, 1024, 2048)
    ]
    if min(args.serial_rounds, args.concurrent_rounds, args.input_len) <= 0:
        parser.error("Input length and wave counts must be positive")
    if len(set(map(tuple, args.shape))) != len(args.shape):
        parser.error("Shapes must be distinct")
    if any(c <= 0 or length <= 1 or length > 8192 for c, length in args.shape):
        parser.error("Concurrency must be positive and output length must be 2..8192")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
