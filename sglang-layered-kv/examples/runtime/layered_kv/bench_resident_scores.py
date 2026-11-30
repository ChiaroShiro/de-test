"""Collect and compare true long-decode scores at matched, pinned P/D ranks."""

import argparse
import asyncio
import gzip
import json
import math
import random
import time
from pathlib import Path
import aiohttp


async def main(a):
    rng = random.Random(123)
    prompts = [
        [rng.randrange(32, 4096) for _ in range(512)] for _ in range(a.concurrency)
    ]
    base = time.time_ns() % (1 << 48)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:

        async def post(port, payload):
            async with s.post(
                f"http://127.0.0.1:{port}/generate", json=payload
            ) as response:
                response.raise_for_status()
                return await response.json()

        async def one(i):
            rank = i % 2
            data = dict(
                input_ids=prompts[i],
                rid=f"long-scores-{a.label}-{base}-{i}",
                bootstrap_host="127.0.0.1",
                bootstrap_port=8998,
                bootstrap_room=base + i,
                sampling_params=dict(
                    temperature=0, ignore_eos=True, max_new_tokens=a.length
                ),
                return_logprob=True,
                logprob_start_len=-1,
                routed_dp_rank=rank,
            )
            p, d = await asyncio.gather(
                post(30001, data), post(30002, {**data, "disagg_prefill_dp_rank": rank})
            )
            L = d["meta_info"]["output_token_logprobs"]
            assert len(L) == a.length and all(math.isfinite(row[0]) for row in L)
            assert L[0][1] == p["meta_info"]["output_token_logprobs"][0][1]
            return {
                "input_ids": prompts[i],
                "token_ids": [r[1] for r in L],
                "logprobs": [r[0] for r in L],
            }

        actual = await asyncio.gather(*(one(i) for i in range(len(prompts))))
    with gzip.open(a.output, "wt") as f:
        json.dump({"label": a.label, "requests": actual}, f)
    print(
        "completed",
        len(actual),
        "scored output tokens",
        sum(len(r["token_ids"]) for r in actual),
    )
    if a.reference:
        with gzip.open(a.reference, "rt") as f:
            expected = json.load(f)["requests"]
        for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
            assert x["input_ids"] == y["input_ids"] and len(x["token_ids"]) == len(
                y["token_ids"]
            )
            same = next(
                (
                    j
                    for j, (p, q) in enumerate(zip(x["token_ids"], y["token_ids"]))
                    if p != q
                ),
                a.length,
            )
            deltas = [
                abs(p - q) for p, q in zip(x["logprobs"][:same], y["logprobs"][:same])
            ]
            print(
                "request",
                i,
                "compared_common_prefix",
                same,
                "first_different_zero_based",
                None if same == a.length else same,
                "max_common_selected_logprob_delta",
                max(deltas, default=None),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--length", type=int, default=8192)
    args = p.parse_args()
    if args.length < 1 or args.concurrency < 1:
        p.error("Output length and concurrency must be positive")
    asyncio.run(main(args))
