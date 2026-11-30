"""Summarize PD request spans, late decode graphs, and read-only NVLink counters."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read(path: Path):
    return json.loads(path.read_text())


def attributes(entity: dict) -> dict:
    return {
        item["key"]: next(iter(item["value"].values()), None)
        for item in entity.get("attributes", [])
    }


def summarize_ttft(path: Path) -> dict:
    traces = defaultdict(list)
    trace_ids_by_rid = {}
    for batch in read(path / "otlp.json"):
        for resource in batch["resourceSpans"]:
            service = attributes(resource.get("resource", {})).get("service.name")
            for scope in resource["scopeSpans"]:
                for span in scope.get("spans", []):
                    trace_id = span["traceId"]
                    info = attributes(span)
                    if "rid" in info:
                        trace_ids_by_rid[info["rid"]] = trace_id
                    traces[trace_id].append(
                        {
                            "service": service,
                            "span": span["name"],
                            "start_ns": int(span["startTimeUnixNano"]),
                            "end_ns": int(span["endTimeUnixNano"]),
                        }
                    )
    results = []
    for row in read(path / "ttft_client.json"):
        rid = row["request_id"]
        trace_id = trace_ids_by_rid.get(rid)
        spans = {s["span"]: s for s in traces.get(trace_id, [])}
        metrics = {
            "measured_client_ttft_ms": row["client_ttft_ms"],
            "decode_worker_ttft_ms": row["last_event"]["meta"]["first_token_latency"]
            * 1000,
        }
        for name in (
            "prefill_bootstrap",
            "prefill_forward",
            "prefill_prepare",
            "prefill_waiting",
            "prefill_transfer_kv_cache",
            "decode_transferred",
            "decode_bootstrap",
            "decode_waiting",
            "fake_output",
        ):
            if name in spans:
                s = spans[name]
                metrics[f"{name}_ms"] = (s["end_ns"] - s["start_ns"]) / 1e6
        if {"http_request", "prefill_forward", "decode_transferred"} <= spans.keys():
            send = row["sent_wall_ns"]
            router = spans["http_request"]["start_ns"]
            p_start = spans["prefill_forward"]["start_ns"]
            p_done = spans["prefill_forward"]["end_ns"]
            d_ready = spans["decode_transferred"]["end_ns"]
            d_emit = round(
                row["first_event"]["meta"]["response_sent_to_client_ts"] * 1e9
            )
            receive = row["first_event"]["wall_ns"]
            for name, start, end in (
                ("client_to_router_ms", send, router),
                ("router_receive_to_p_forward_ms", router, p_start),
                ("p_finish_to_d_ready_ms", p_done, d_ready),
                ("d_ready_to_first_response_ms", d_ready, d_emit),
                ("d_first_response_to_client_ms", d_emit, receive),
            ):
                metrics[name] = (end - start) / 1e6
        results.append(
            {
                "request_id": rid,
                "trace_complete": "p_finish_to_d_ready_ms" in metrics,
                "prompt": row["input_len"],
                "concurrency": row["concurrency"],
                "wave": row["wave"],
                "metrics": metrics,
            }
        )
    cases = defaultdict(list)
    for row in results:
        cases[row["prompt"], row["concurrency"]].append(row)
    summaries = []
    for (prompt, concurrency), rows in cases.items():
        warm = [row for row in rows if row["wave"] > 0 and row["trace_complete"]]
        series = defaultdict(list)
        for row in warm:
            for key, value in row["metrics"].items():
                series[key].append(value)
        summaries.append(
            {
                "prompt": prompt,
                "concurrency": concurrency,
                "samples": len(rows),
                "warm_samples": len(warm),
                "warm_p50": {
                    key: statistics.median(values) for key, values in series.items()
                },
                "first_wave": [row["metrics"] for row in rows if row["wave"] == 0],
            }
        )
    return {"cases": summaries, "requests": results}


def classify(name: str) -> str:
    if "peer_decode::decode" in name:
        return "fused_peer"
    if "peer_decode::merge_splits" in name:
        return "fused_merge"
    if "flashinfer::" in name and (
        "BatchPrefillWithPagedKVCacheKernel" in name or "BatchDecode" in name
    ):
        return "flashinfer_attention"
    if "flashinfer::" in name and "MergeStates" in name:
        return "flashinfer_merge"
    if "store_kvcache_kernel" in name:
        return "kv_store"
    return "other"


def decode_graphs(path: Path, length: int) -> list[dict]:
    cutoff = {2048: 1792, 8192: 7168}[length]
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    launches = []
    steps = []
    gpu = defaultdict(list)
    for event in events:
        args = event.get("args", {})
        name = event.get("name", "")
        if name == "cudaGraphLaunch":
            launches.append(event)
        elif event.get("cat") == "user_annotation" and (
            match := re.match(r"step\[DECODE bs=4 .*g_sk=(\d+)", name)
        ):
            avg_len = int(match[1]) / 4
            if 512 + cutoff - 4 <= avg_len <= 512 + length:
                steps.append((event, avg_len))
        elif event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and args.get(
            "graph id"
        ):
            gpu[args.get("correlation")].append(event)
    rows = []
    prev_end = None
    for launch in sorted(launches, key=lambda e: e["ts"]):
        group = gpu[launch["args"]["correlation"]]
        if not group:
            continue
        point = launch["ts"]
        step = next(
            ((s, n) for s, n in steps if s["ts"] <= point < s["ts"] + s["dur"]), None
        )
        first = min(event["ts"] for event in group)
        last = max(event["ts"] + event["dur"] for event in group)
        if step:
            s, avg_kv = step
            durations = Counter()
            counts = Counter()
            idle = 0
            end = first
            for event in sorted(group, key=lambda e: e["ts"]):
                if event["ts"] > end:
                    idle += event["ts"] - end
                end = max(end, event["ts"] + event["dur"])
                kind = (
                    classify(event["name"])
                    if event.get("cat") == "kernel"
                    else event["cat"]
                )
                durations[kind] += event["dur"]
                counts[kind] += 1
            if counts["fused_peer"] + counts["flashinfer_attention"] == 36:
                rows.append(
                    {
                        "avg_kv_tokens_per_request": avg_kv,
                        "graph_span_us": last - first,
                        "graph_idle_us": idle,
                        "gap_after_previous_graph_us": (
                            first - prev_end if prev_end else None
                        ),
                        "launch_cpu_us": launch["dur"],
                        "forward_cpu_us": s["dur"],
                        "kernel_count": dict(counts),
                        "activity_us": dict(durations),
                    }
                )
        prev_end = last
    if not rows:
        raise RuntimeError(f"No complete qualifying B4 decode graphs in {path}")
    return rows


def nvlink_counters(snapshot: dict) -> dict:
    if snapshot["returncode"]:
        return {}
    counters = {}
    gpu = None
    for line in snapshot["raw"].splitlines():
        if match := re.search(r"^GPU (\d+):", line):
            gpu = int(match[1])
        if match := re.search(r"Link (\d+): Data (Tx|Rx):\s+(\d+) KiB", line):
            counters[gpu, int(match[1]), match[2]] = int(match[3])
    return counters


def summarize_nvlink(path: Path) -> dict:
    a, b = read(path / "stream_stats.json")["nvlink"]
    start = nvlink_counters(a)
    end = nvlink_counters(b)
    if not start or start.keys() != end.keys():
        return {"usable": False, "return_codes": [a["returncode"], b["returncode"]]}
    sample_seconds = (b["start_ns"] + b["end_ns"] - a["start_ns"] - a["end_ns"]) / 2e9
    per_gpu = defaultdict(Counter)
    for (gpu, link, direction), amount in start.items():
        delta = end[gpu, link, direction] - amount
        if delta < 0:
            raise RuntimeError("Counters unexpectedly decreased")
        per_gpu[gpu][direction] += delta * 1024
    return {
        "usable": True,
        "seconds_between_sample_midpoints": sample_seconds,
        "by_gpu_payload_bytes": {
            gpu: dict(directions) for gpu, directions in per_gpu.items()
        },
        "by_gpu_payload_gb_per_s": {
            gpu: {
                key: value / sample_seconds / 1e9 for key, value in directions.items()
            }
            for gpu, directions in per_gpu.items()
        },
        "positions_bracketing_samples": [
            [s["before_positions"], s["after_positions"]] for s in (a, b)
        ],
    }


def estimate_remote_kv_bytes(nvlink: dict, remote_layers: int) -> dict:
    positions = [
        [(before + after) / 2 for before, after in zip(*sample, strict=True)]
        for sample in nvlink["positions_bracketing_samples"]
    ]
    ideal = sum(
        (end - start) * (512 + (start + end + 1) / 2) * remote_layers * 4096
        for start, end in zip(*positions, strict=True)
    )
    measured = sum(nvlink["by_gpu_payload_bytes"][gpu]["Rx"] for gpu in (2, 3))
    return {
        "predicted_bytes": ideal,
        "observed_decode_rx_bytes": measured,
        "observed_over_predicted": measured / ideal,
    }


def summarize_decode(path: Path, length: int) -> dict:
    case = path / f"o{length}-late"
    ranks = {}
    for file in sorted(case.rglob("*.trace.json.gz")):
        rank = re.search(r"DP-(\d+)\.trace", file.name)[1]
        if rank in ranks:
            raise RuntimeError(f"Duplicate decode graph for DP {rank} in {case}")
        rows = decode_graphs(file, length)
        aggregate = defaultdict(list)
        activity = defaultdict(list)
        for row in rows:
            for key, value in row.items():
                if isinstance(value, (float, int)):
                    aggregate[key].append(value)
            for key, value in row["activity_us"].items():
                activity[key].append(value)
        ranks[rank] = {
            "samples": len(rows),
            "p50": {
                key: statistics.median(values) for key, values in aggregate.items()
            },
            "activity_p50_us": {
                key: statistics.median(values) for key, values in activity.items()
            },
            "rows": rows,
        }
    if set(ranks) != {"0", "1"}:
        raise RuntimeError(f"Missing one or both decode traces in {case}")
    return {"ranks": ranks, "nvlink": summarize_nvlink(case)}


def prefill_role(name: str) -> str:
    if "tma_gather" in name:
        return "tma_gather"
    if "copy_rows" in name:
        return "copy_rows"
    if "store_kvcache_kernel" in name:
        return "kv_store"
    if "flashinfer::" in name and any(
        pattern in name for pattern in ("Prefill", "Attention", "MergeStates")
    ):
        return "flashinfer_prefill"
    return "other"


def summarize_prefill(path: Path) -> dict:
    results = {}
    for folder in sorted(path.glob("p*-prefill")):
        ranks = {}
        for file in sorted(folder.rglob("*.trace.json.gz")):
            rank = re.search(r"DP-(\d+)\.trace", file.name)[1]
            with gzip.open(file, "rt") as stream:
                events = json.load(stream)["traceEvents"]
            cpu = []
            gpu = defaultdict(list)
            steps = []
            for event in events:
                kind, name = event.get("cat"), event.get("name", "")
                if kind == "user_annotation" and name.startswith("step[EXTEND bs=1 "):
                    steps.append(event)
                elif kind in ("cuda_runtime", "cuda_driver"):
                    if event.get("args", {}).get("correlation") is not None:
                        cpu.append(event)
                elif kind in ("kernel", "gpu_memcpy", "gpu_memset"):
                    correlation = event.get("args", {}).get("correlation")
                    if correlation is not None:
                        gpu[correlation].append(event)
            measurements = []
            for step in steps:
                start = step["ts"]
                end = start + step["dur"]
                submitted = [event for event in cpu if start <= event["ts"] < end]
                correlations = {event["args"]["correlation"] for event in submitted}
                group = [
                    event
                    for correlation in correlations
                    for event in gpu.get(correlation, [])
                ]
                if not group:
                    continue
                timings = Counter()
                counts = Counter()
                activity = 0
                gpu_start = min(event["ts"] for event in group)
                running_end = gpu_start
                for event in sorted(group, key=lambda e: e["ts"]):
                    kind = (
                        prefill_role(event["name"])
                        if event.get("cat") == "kernel"
                        else event["cat"]
                    )
                    timings[kind] += event["dur"]
                    counts[kind] += 1
                    event_end = event["ts"] + event["dur"]
                    activity += max(0, event_end - max(running_end, event["ts"]))
                    running_end = max(running_end, event_end)
                measurements.append(
                    {
                        "step": step["name"],
                        "cpu_wall_us": step["dur"],
                        "cpu_graph_launches": sum(
                            e["name"] == "cudaGraphLaunch" for e in submitted
                        ),
                        "cpu_kernel_launches": sum(
                            "LaunchKernel" in e["name"] for e in submitted
                        ),
                        "cpu_sync_us": sum(
                            e["dur"] for e in submitted if "Synchronize" in e["name"]
                        ),
                        "first_gpu_after_cpu_start_us": gpu_start - start,
                        "gpu_span_us": running_end - gpu_start,
                        "gpu_union_active_us": activity,
                        "gpu_internal_idle_us": running_end - gpu_start - activity,
                        "gpu_activity_us": dict(timings),
                        "gpu_activity_counts": dict(counts),
                    }
                )
            ranks[rank] = measurements
        if set(ranks) != {"0", "1"}:
            raise RuntimeError(f"Missing one or both prefill traces in {folder}")
        results[folder.name] = ranks
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--mode", action="append", default=[])
    parser.add_argument("--ttft-mode", action="append", default=[])
    parser.add_argument("--prefill-mode", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-prefill", action="store_true")
    args = parser.parse_args()
    if not (args.mode or args.ttft_mode or args.prefill_mode):
        parser.error("Select at least one mode, TTFT mode, or prefill mode")
    result = {}
    for mode in args.mode:
        folder = args.input_root / mode
        result[mode] = {
            "ttft": summarize_ttft(folder),
            "late_decode": {
                length: summarize_decode(folder, length) for length in (2048, 8192)
            },
        }
        if mode == "fused":
            for row in result[mode]["late_decode"].values():
                counters = row["nvlink"]
                if counters["usable"]:
                    counters["full_remote_history_estimate"] = estimate_remote_kv_bytes(
                        counters, remote_layers=27
                    )
        if args.include_prefill:
            result[mode]["prefill_timeline"] = summarize_prefill(
                args.input_root / f"{mode}-prefill"
            )
    for mode in args.ttft_mode:
        result.setdefault(mode, {})["ttft"] = summarize_ttft(args.input_root / mode)
    for mode in args.prefill_mode:
        result.setdefault(mode, {})["prefill_timeline"] = summarize_prefill(
            args.input_root / f"{mode}-prefill"
        )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
