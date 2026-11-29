"""Check generation and run the SGLang serving benchmark against a PD router."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def generate(url: str, input_ids: list[int]) -> dict:
    request = urllib.request.Request(
        f"{url}/generate",
        data=json.dumps(
            {
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 24,
                    "ignore_eos": True,
                },
                "return_logprob": True,
                "logprob_start_len": -1,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 30
    while True:
        try:
            with opener.open(request, timeout=180) as response:
                result = json.load(response)
                break
        except urllib.error.HTTPError as exc:
            # The router can accept health probes before it assigns a PD pair.
            if exc.code != 503 or time.monotonic() >= deadline:
                raise
            exc.close()
            time.sleep(0.5)
    logprobs = result["meta_info"]["output_token_logprobs"]
    if len(logprobs) != 24 or any(not math.isfinite(item[0]) for item in logprobs):
        raise RuntimeError(f"Expected 24 finite logprobs, received {logprobs}")
    return {"input_ids": input_ids, "output_logprobs": logprobs}


def measure(args, input_len: int, output_len: int, concurrency: int) -> dict:
    name = f"i{input_len}-o{output_len}-c{concurrency}"
    filename = args.output_dir / f"{name}.jsonl"
    command = [
        sys.executable,
        "-m",
        "sglang.benchmark.serving",
        "--backend",
        "sglang",
        "--base-url",
        args.url,
        "--model",
        args.model,
        "--dataset-name",
        "random-ids",
        "--tokenize-prompt",
        "--random-range-ratio",
        "1",
        "--random-input-len",
        str(input_len),
        "--random-output-len",
        str(output_len),
        "--num-prompts",
        str(args.num_prompts),
        "--warmup-requests",
        str(args.warmup_requests),
        "--seed",
        str(args.seed),
        "--max-concurrency",
        str(concurrency),
        "--temperature",
        "0",
        "--disable-tqdm",
        "--output-file",
        str(filename),
        "--output-details",
        "--pd-separated",
    ]
    if args.profile_decode_url:
        command += [
            "--profile",
            "--profile-decode-url",
            args.profile_decode_url,
            "--profile-activities",
            "CPU",
            "GPU",
            "--profile-num-steps",
            "12",
            "--profile-output-dir",
            str(args.output_dir),
            "--profile-prefix",
            name,
        ]
    repo = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(repo / "python"), env.get("PYTHONPATH", "")) if part
    )
    env["NO_PROXY"] = "*"
    with (args.output_dir / f"{name}.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    result = json.loads(filename.read_text(encoding="utf-8").strip().splitlines()[-1])
    if (
        result["completed"] != args.num_prompts
        or result["total_input_tokens"] != args.num_prompts * input_len
        or result["total_output_tokens"] != args.num_prompts * output_len
    ):
        raise RuntimeError(f"Requests or output tokens missing from {filename}")
    metrics = (
        "completed",
        "total_input_tokens",
        "total_output_tokens",
        "output_throughput",
        "mean_ttft_ms",
        "mean_tpot_ms",
        "p99_tpot_ms",
    )
    return {
        "shape": [input_len, output_len, concurrency],
        **{k: result[k] for k in metrics},
    }


def compare(generated: list[dict], reference: list[dict], tolerance: float) -> dict:
    max_delta = 0.0
    tokens_compared = 0
    mismatches = []
    for index, (actual, expected) in enumerate(zip(generated, reference, strict=True)):
        if actual["input_ids"] != expected["input_ids"]:
            raise RuntimeError(f"Input tokens differ for request {index}")
        if any(
            item[0] is None or not math.isfinite(item[0])
            for item in expected["output_logprobs"]
        ):
            raise RuntimeError(f"Non-finite reference logprob for request {index}")
        for step, (logprob, ref_logprob) in enumerate(
            zip(actual["output_logprobs"], expected["output_logprobs"], strict=True)
        ):
            if logprob[1] != ref_logprob[1]:
                mismatches.append(
                    {
                        "request": index,
                        "step": step,
                        "actual": logprob[1],
                        "expected": ref_logprob[1],
                    }
                )
                break
            max_delta = max(max_delta, abs(logprob[0] - ref_logprob[0]))
            tokens_compared += 1
    return {
        "tokens_compared": tokens_compared,
        "token_mismatches": mismatches,
        "max_logprob_delta": max_delta,
        "logprob_atol": tolerance,
        "passed": not mismatches and max_delta <= tolerance,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--label", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Serving generation.json")
    parser.add_argument("--logprob-atol", default=0.08, type=float)
    parser.add_argument("--num-prompts", default=32, type=int)
    parser.add_argument("--warmup-requests", default=8, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument(
        "--generation-length",
        type=int,
        action="append",
        help="Input token length to check twice for greedy generation parity",
    )
    parser.add_argument(
        "--shape",
        nargs=3,
        type=int,
        action="append",
        metavar=("INPUT", "OUTPUT", "CONCURRENCY"),
    )
    parser.add_argument("--profile-decode-url")
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()
    case_shapes = args.shape or ((128, 64, 1), (512, 96, 8), (2048, 96, 8))
    generation_lengths = args.generation_length or (128, 512, 2048, 2601)
    if args.num_prompts <= 0 or args.warmup_requests < 0:
        parser.error("Request count must be positive and warmup cannot be negative")
    if not math.isfinite(args.logprob_atol) or args.logprob_atol < 0:
        parser.error("Logprob tolerance must be finite and nonnegative")
    if args.skip_generation and args.reference:
        parser.error("A generation reference requires generation to be enabled")
    if any(min(shape) <= 0 for shape in case_shapes):
        parser.error("All workload dimensions must be positive")
    if min(generation_lengths) <= 0:
        parser.error("Generation input lengths must be positive")
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "label": args.label,
        "model": args.model,
        "seed": args.seed,
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profiled": bool(args.profile_decode_url),
        "generation": None,
        "workloads": [],
    }
    if not args.skip_generation:
        rng = random.Random(args.seed)
        fixtures = [
            [rng.randrange(32, 4096) for _ in range(length)]
            for length in generation_lengths
            for _ in range(2)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            generated = list(
                executor.map(lambda ids: generate(args.url, ids), fixtures)
            )
        (args.output_dir / "generation.json").write_text(
            json.dumps(generated, allow_nan=False) + "\n", encoding="utf-8"
        )
        if args.reference:
            reference = json.loads(args.reference.read_text(encoding="utf-8"))
            summary["generation"] = compare(generated, reference, args.logprob_atol)
    for shape in case_shapes:
        workload = measure(args, *shape)
        print(json.dumps(workload), flush=True)
        summary["workloads"].append(workload)
    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (args.output_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    print(summary_text, end="")
    return int(
        summary["generation"] is not None and not summary["generation"]["passed"]
    )


if __name__ == "__main__":
    raise SystemExit(main())
