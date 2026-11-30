"""Pin both PD legs and compare a near-tie after decode page recycling."""

import argparse
import concurrent.futures
import itertools
import json
import math
import random
import time
from pathlib import Path

from bench_serial_pd import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture", type=Path, required=True, help="generation.json from bench_pd.py"
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text())[4]
    if len(fixture["input_ids"]) != 2049:
        parser.error(
            "Use the [128, 512, 2049, 8192] generation fixture, two requests per length"
        )
    prompt = fixture["input_ids"]
    prefix = [row[1] for row in fixture["output_logprobs"][:21]]
    rooms = itertools.count(time.time_ns() % (1 << 50))
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:

        def run(rank, name, inputs, count):
            room = next(rooms)
            payload = dict(
                rid=f"teacher-{args.label}-{rank}-{name}-{room}",
                input_ids=inputs,
                sampling_params=dict(
                    temperature=0, ignore_eos=True, max_new_tokens=count
                ),
                bootstrap_host="127.0.0.1",
                bootstrap_port=8998,
                bootstrap_room=room,
                routed_dp_rank=rank,
                top_logprobs_num=4,
                return_logprob=True,
                logprob_start_len=-1,
            )
            p = executor.submit(generate, 30001, payload)
            d = executor.submit(
                generate, 30002, {**payload, "disagg_prefill_dp_rank": rank}
            )
            prefill, decode = p.result(), d.result()
            outputs = decode["output_logprobs"]
            assert len(outputs) == count and all(math.isfinite(x[0]) for x in outputs)
            assert prefill["output_logprobs"][0][1] == outputs[0][1]
            return dict(tokens=outputs, top=decode["output_top2"])

        for rank in (0, 1):
            probes = {}
            for epoch in ("before", "after"):
                probes[epoch] = dict(
                    full=run(rank, epoch + "-full", prompt, 24),
                    teacher=run(rank, epoch + "-teacher", prompt + prefix, 3),
                )
                if epoch == "before":
                    # 73728 distinct prompt-token reservations on a 65536-token
                    # D replica force physical page reuse with radix caching off.
                    rng = random.Random(94012)
                    for i in range(9):
                        poison = [rng.randrange(32, 4096) for _ in range(8192)]
                        run(rank, f"recycle-{i}", poison, 2)
            probes["identical_after_recycling"] = probes["before"] == probes["after"]
            results[str(rank)] = probes
    ref = json.loads(args.reference.read_text())["ranks"] if args.reference else None
    out = dict(label=args.label, ranks=results)
    if ref:
        out["vs_reference"] = {
            rank: {
                probe: dict(
                    tokens_match=[x[1] for x in data["after"][probe]["tokens"]]
                    == [x[1] for x in ref[rank]["after"][probe]["tokens"]],
                    selected_logprobs_bitwise=data["after"][probe]["tokens"]
                    == ref[rank]["after"][probe]["tokens"],
                    top4_bitwise=data["after"][probe]["top"]
                    == ref[rank]["after"][probe]["top"],
                )
                for probe in ("full", "teacher")
            }
            for rank, data in results.items()
        }
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    for rank, r in results.items():
        print(
            "rank",
            rank,
            "stable_after_reuse",
            r["identical_after_recycling"],
            "step22_top4",
            r["after"]["full"]["top"][22],
            "teacher_step22_top4",
            r["after"]["teacher"]["top"][1],
        )
    if ref:
        print("vs_reference", out["vs_reference"])
    if not all(r["identical_after_recycling"] for r in results.values()):
        raise RuntimeError("The pinned logits changed after cache page reuse")


if __name__ == "__main__":
    main()
