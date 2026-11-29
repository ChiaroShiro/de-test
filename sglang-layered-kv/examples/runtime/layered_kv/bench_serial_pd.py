"""Replay generation fixtures serially through a rank-pinned prefill/decode pair."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import urllib.request
from pathlib import Path


def generate(port: int, payload: dict) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=180) as response:
        result = json.load(response)
    meta = result["meta_info"]
    return {
        "output_ids": result.get("output_ids"),
        "output_logprobs": meta["output_token_logprobs"],
        "output_top2": meta["output_top_logprobs"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture", type=Path, required=True, help="bench_pd generation.json"
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixtures = json.loads(args.fixture.read_text(encoding="utf-8"))
    sampling = {"temperature": 0, "ignore_eos": True, "max_new_tokens": 24}
    cases = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        for index, fixture in enumerate(fixtures):
            payload = {
                "rid": f"serial-long-{args.label}-{index}",
                "input_ids": fixture["input_ids"],
                "sampling_params": sampling,
                "routed_dp_rank": 0,
                "bootstrap_host": "127.0.0.1",
                "bootstrap_port": 8998,
                "bootstrap_room": 89000 + index,
                "return_logprob": True,
                "logprob_start_len": -1,
                "top_logprobs_num": 2,
            }
            # Both legs of the same request must run together so the KV handoff
            # can complete. Finish both legs before sending the next request.
            prefill = executor.submit(generate, 30001, payload)
            decode = executor.submit(
                generate, 30002, {**payload, "disagg_prefill_dp_rank": 0}
            )
            p, d = prefill.result(), decode.result()
            p_logprobs = p["output_logprobs"]
            d_logprobs = d["output_logprobs"]
            if len(d_logprobs) != 24 or any(
                not math.isfinite(item[0]) for item in d_logprobs
            ):
                raise RuntimeError(
                    f"Expected 24 finite decode logprobs for request {index}"
                )
            cases.append(
                {
                    "request": index,
                    "input_length": len(fixture["input_ids"]),
                    "prefill": p,
                    "decode": d,
                    "handoff_first_token_matches": bool(
                        p_logprobs and p_logprobs[0][1] == d_logprobs[0][1]
                    ),
                }
            )
    output = {
        "label": args.label,
        "prefill_dp_rank": 0,
        "decode_dp_rank": 0,
        "concurrency": 1,
        "sampling": sampling,
        "cases": cases,
    }
    args.output.write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if any(not case["handoff_first_token_matches"] for case in cases):
        raise RuntimeError(
            "Prefill and decode first token IDs differ; see saved responses"
        )


if __name__ == "__main__":
    main()
