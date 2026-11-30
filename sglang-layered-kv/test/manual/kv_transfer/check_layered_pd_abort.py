"""Abort a real P0→D1 transfer and replay the same bootstrap room on warm workers."""

import argparse
import asyncio
import json
import random
import time
import uuid
from pathlib import Path

import aiohttp


async def main(args):
    nonce = uuid.uuid4().hex[:12]
    rng = random.Random(713)
    prompt = [rng.randrange(32, 4096) for _ in range(args.prompt_tokens)]
    room = int(nonce, 16)

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=90)
    ) as session:

        async def generate(port, payload):
            async with session.post(
                f"http://127.0.0.1:{port}/generate", json=payload
            ) as response:
                try:
                    result = await response.json()
                except aiohttp.ContentTypeError:
                    return response.status, {"message": await response.text()}
                return response.status, result

        async def abort(port, rid):
            async with session.post(
                f"http://127.0.0.1:{port}/abort_request", json={"rid": rid}
            ) as response:
                if response.status != 200:
                    raise RuntimeError(
                        f"Abort HTTP {response.status}: {await response.text()}"
                    )

        async def run_pair(label, cancel=False, room_offset=0):
            rid = f"direct-page-lease-{nonce}-{label}"
            sampling = {"max_new_tokens": 12, "temperature": 0, "ignore_eos": True}
            payload = {
                "rid": rid,
                "input_ids": prompt,
                "sampling_params": sampling,
                "bootstrap_room": room + room_offset,
                "bootstrap_host": "127.0.0.1",
                "bootstrap_port": args.bootstrap_port,
                "return_logprob": True,
                "logprob_start_len": -1,
            }
            # Record D's explicit preallocation request before starting the P leg.
            d = asyncio.create_task(
                generate(
                    args.decode_port,
                    {**payload, "routed_dp_rank": 1, "disagg_prefill_dp_rank": 0},
                )
            )
            await asyncio.sleep(0.04)
            p = asyncio.create_task(
                generate(args.prefill_port, {**payload, "routed_dp_rank": 0})
            )
            start = time.perf_counter()
            if cancel:
                # Warm workers make this delay shorter than an 8K prefill.
                # Send decode's abort first so the normal peer drain/ACK protocol runs.
                await asyncio.sleep(args.delay_ms / 1000)
                assert (
                    not d.done()
                ), "Decode had already completed; no cancellation was exercised"
                await abort(args.decode_port, rid)
                await abort(args.prefill_port, rid)
            (ps, prefill), (ds, decode) = await asyncio.gather(p, d)
            meta = decode.get("meta_info", {})
            reason = meta.get("finish_reason") or {}
            if cancel:
                failed = ds >= 400 or (
                    isinstance(reason, dict) and reason.get("type") == "abort"
                )
                assert failed, (ds, reason, meta.get("completion_tokens"))
            else:
                assert ps == ds == 200, (ps, prefill, ds, decode)
                assert meta["completion_tokens"] == 12, meta
            return {
                "prefill_http": ps,
                "decode_http": ds,
                "decode_finish": reason,
                "elapsed_ms": 1000 * (time.perf_counter() - start),
                "tokens": [x[1] for x in meta.get("output_token_logprobs", [])],
                "logprobs": [x[0] for x in meta.get("output_token_logprobs", [])],
            }

        async def flush():
            for port in (args.prefill_port, args.decode_port):
                async with session.post(
                    f"http://127.0.0.1:{port}/flush_cache?timeout=20"
                ) as response:
                    body = await response.text()
                    if response.status != 200 or "Cache flushed" not in body:
                        raise RuntimeError(
                            f"{port} did not release its inflight state: {response.status} {body}"
                        )

        if args.diagnostic:
            cases = {}
            # Same room on different allocator positions; then change room
            # alone. Repeating the initial flush aligns the allocator as well.
            for i, (reset, cancel, offset) in enumerate(
                (
                    (True, False, 0),
                    (False, False, 0),
                    (False, False, 1),
                    (True, False, 0),
                    (False, True, 0),
                    (True, False, 0),
                    (False, False, 1),
                    (True, False, 2),
                )
            ):
                if reset:
                    await flush()
                cases[str(i)] = await run_pair(f"diagnostic-{i}", cancel, offset)
                args.output.write_text(json.dumps(cases, indent=2) + "\n")
                print(i, reset, cancel, offset, cases[str(i)]["tokens"], flush=True)
            return

        await flush()
        control = await run_pair("control")
        interrupted = await run_pair("interrupted", cancel=True)
        # Start both the control and the replacement with the same allocator
        # state. The separate diagnostic also compares distinct slot ranges.
        await flush()
        replacement = await run_pair("replacement")
        assert control["tokens"] == replacement["tokens"], (control, replacement)
        delta = max(
            abs(a - b)
            for a, b in zip(control["logprobs"], replacement["logprobs"], strict=True)
        )
        assert delta <= 0.08, delta
        result = {
            "bootstrap_room": room,
            "prompt_tokens": len(prompt),
            "cancel_delay_ms": args.delay_ms,
            "replacement_max_logprob_delta": delta,
            "control": control,
            "interrupted": interrupted,
            "replacement": replacement,
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(
            f"PASS: P0→D1 cancel, drain, room reuse; 12/12 token IDs, max logprob delta {delta}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prefill-port", type=int, default=30001)
    parser.add_argument("--decode-port", type=int, default=30002)
    parser.add_argument("--bootstrap-port", type=int, default=8998)
    parser.add_argument("--prompt-tokens", type=int, default=8192)
    parser.add_argument("--delay-ms", type=float, default=40)
    parser.add_argument("--diagnostic", action="store_true")
    asyncio.run(main(parser.parse_args()))
