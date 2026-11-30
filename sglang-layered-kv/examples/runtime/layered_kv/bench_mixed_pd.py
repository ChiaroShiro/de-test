"""Measure a long PD decode wave alongside a controlled prefill arrival rate."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import statistics
import time
from pathlib import Path

import aiohttp

from bench_long_decode import POSITION_BINS, distribution, flush, generate
from bench_pd_phases import inputs


def utilization_summary(samples: list[dict], begin_ns: int, end_ns: int) -> dict:
    names = ("gpu_percent", "memory_percent", "power_w")
    by_gpu = {}
    for sample in samples:
        row = sample["row"]
        if not begin_ns <= sample["wall_ns"] <= end_ns or len(row) != 4:
            continue
        device, *fields = row
        try:
            values = [float(field) for field in fields]
        except ValueError:
            continue
        by_gpu.setdefault(device, []).append(values)
    return {
        device: {
            "samples": len(rows),
            **{
                f"{name}_p50": statistics.median(values)
                for name, values in zip(names, zip(*rows, strict=True), strict=True)
            },
        }
        for device, rows in by_gpu.items()
    }


async def gpu_samples(rows: list) -> None:
    proc = await asyncio.create_subprocess_exec(
        "nvidia-smi",
        "--query-gpu=index,utilization.gpu,utilization.memory,power.draw",
        "--format=csv,noheader,nounits",
        "--loop-ms=250",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        async for row in proc.stdout:
            cols = next(
                csv.reader([row.decode(errors="replace")], skipinitialspace=True)
            )
            rows.append({"wall_ns": time.time_ns(), "row": cols})
    finally:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()


async def run(args) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    primary_prompts = inputs(123, 512, 8)
    warm_prompts = inputs(124, 512, 8)
    excluded = {row[0] for row in primary_prompts + warm_prompts}
    prefix_tokens = iter(token for token in range(32, 4096) if token not in excluded)
    bg_rng = random.Random(2718)
    primary_done = asyncio.Event()
    background_start = asyncio.Event()
    progress = [0] * 8
    gpu = []

    def on_progress(index: int, new_count: int, _meta):
        progress[index] = new_count
        if min(progress) >= 1024:
            background_start.set()

    async def secondary(session, index: int, prompt: list[int]) -> dict:
        start = time.time_ns()
        output = await generate(session, args.url, index, prompt, 4)
        return {
            "index": index,
            "sent_ns": start,
            "finished_ns": time.time_ns(),
            "ttft_ms": output.ttft_ms,
            "finished_output_tokens": len(output.output_ids),
        }

    async def background(session) -> tuple[list, int | None, int]:
        if args.rate == 0:
            return [], None, time.time_ns()
        await background_start.wait()
        start_ns = time.time_ns()
        loop = asyncio.get_running_loop()
        epoch = loop.time()
        tasks = []
        async with asyncio.TaskGroup() as group:
            while not primary_done.is_set():
                target = epoch + len(tasks) / args.rate
                try:
                    await asyncio.wait_for(
                        primary_done.wait(), timeout=max(target - loop.time(), 0)
                    )
                    break
                except TimeoutError:
                    if primary_done.is_set():
                        break
                prompt = [next(prefix_tokens)] + [
                    bg_rng.randrange(32, 4096) for _ in range(args.background_input - 1)
                ]
                tasks.append(group.create_task(secondary(session, len(tasks), prompt)))
            stop_submit_ns = time.time_ns()
        return [task.result() for task in tasks], start_ns, stop_submit_ns

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=600), read_bufsize=512 * 1024
    ) as session:
        await asyncio.gather(
            *(flush(session, port) for port in (args.prefill_port, args.decode_port))
        )
        await asyncio.gather(
            *(
                generate(session, args.url, i, prompt, 256)
                for i, prompt in enumerate(warm_prompts)
            )
        )
        sampler = asyncio.create_task(gpu_samples(gpu))
        try:
            async with asyncio.TaskGroup() as group:
                bg = group.create_task(background(session))
                primary_start_ns = time.time_ns()
                primary = [
                    group.create_task(
                        generate(
                            session,
                            args.url,
                            i,
                            prompt,
                            8192,
                            observe=lambda n, meta, i=i: on_progress(i, n, meta),
                        )
                    )
                    for i, prompt in enumerate(primary_prompts)
                ]
                await asyncio.gather(*primary)
                primary_end_ns = time.time_ns()
                primary_done.set()
        finally:
            sampler.cancel()
            try:
                await sampler
            except asyncio.CancelledError:
                pass
    background_results, start_ns, stop_submit_ns = bg.result()
    all_primary = [task.result() for task in primary]
    assert all(r.first_chunk == 1 for r in all_primary)
    stops = [r["finished_ns"] for r in background_results]
    completed_during_offer = sum(n <= stop_submit_ns for n in stops)
    windows = []
    for first, last in POSITION_BINS:
        window = [x for r in all_primary for x in r.gaps_ms[first - 2 : last - 1]]
        windows.append(
            {"first_token": first, "last_token": last, **distribution(window)}
        )
    info = {
        "label": args.label,
        "background_requested_rate": args.rate,
        "background_input_tokens": args.background_input,
        "background_output_per_request": 4,
        "background_submitted": len(background_results),
        "background_completed_during_offer": completed_during_offer,
        "background_completed_input_tokens_per_s_during_offer": (
            completed_during_offer
            * args.background_input
            / ((stop_submit_ns - start_ns) / 1e9)
            if start_ns and stop_submit_ns > start_ns
            else 0
        ),
        "background_wait_seconds": (max(stops, default=stop_submit_ns) - stop_submit_ns)
        / 1e9,
        "background_ttft": (
            distribution([r["ttft_ms"] for r in background_results]) if stops else {}
        ),
        "background_input_throughput_including_drain": (
            len(stops) * args.background_input / ((max(stops) - start_ns) / 1e9)
            if stops
            else 0
        ),
        "background_offer_seconds": (
            (stop_submit_ns - start_ns) / 1e9 if start_ns else 0
        ),
        "long_requests": len(all_primary),
        "long_output_tokens": sum(len(r.output_ids) for r in all_primary),
        "long_request_tpot": distribution(
            [statistics.fmean(r.gaps_ms) for r in all_primary]
        ),
        "long_position_itl": windows,
        "gpu_sample_rows": len(gpu),
        "gpu_utilization_during_shared_window": utilization_summary(
            gpu, start_ns or primary_start_ns, primary_end_ns
        ),
    }
    (args.output / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    (args.output / "gpu_samples.json").write_text(json.dumps(gpu))
    (args.output / "background.json").write_text(json.dumps(background_results))
    (args.output / "long_output_ids.json").write_text(
        json.dumps([r.output_ids for r in all_primary])
    )
    print(json.dumps(info, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--rate", type=float, default=4.0, help="Background requests per second"
    )
    parser.add_argument(
        "--background-input", type=int, choices=(2048, 4096), default=4096
    )
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--prefill-port", type=int, default=30001)
    parser.add_argument("--decode-port", type=int, default=30002)
    args = parser.parse_args()
    if not 0 <= args.rate <= 16:
        parser.error("--rate must be in [0, 16]")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
