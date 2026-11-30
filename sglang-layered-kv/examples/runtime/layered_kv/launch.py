"""Launch GB200 PD with local KV or layer-owned KV.

Example: python examples/runtime/layered_kv/launch.py --model Qwen/Qwen3-4B
Use --dry-run to print commands without importing SGLang or starting processes.
The active Python environment must provide this repository's SGLang dependencies
and the sglang-router package, including its Rust extension.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def _log(message: str) -> None:
    print(f"[layered-kv launcher] {message}", flush=True)


def _commands(args, config_path: Path, config: dict) -> dict[str, list[str]]:
    python = sys.executable
    commands = {}
    if args.mode == "layered":
        commands["memory-service"] = [
            python,
            "-m",
            "sglang.srt.mem_cache.layered_kv.service",
            "--config",
            str(config_path),
        ]
    # Ordinary DP replicas have separate distributed process groups. Leave
    # --nccl-port unset so PortArgs.init_new allocates a port for each replica;
    # a fixed per-role port would be reused by both DP0 and DP1.
    for role, base, port in (
        ("prefill", 0, args.prefill_port),
        ("decode", 2, args.decode_port),
    ):
        commands[role] = [
            python,
            "-m",
            "sglang.launch_server",
            "--model-path",
            args.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tp-size",
            "1",
            "--dp-size",
            "2",
            # The DP-aware router selects a replica independently of its random
            # bootstrap room. Register the actual prefill rank instead of
            # requiring it to equal bootstrap_room % dp_size.
            "--load-balance-method",
            "round_robin",
            "--base-gpu-id",
            str(base),
            "--dtype",
            "bfloat16",
            "--kv-cache-dtype",
            "bfloat16",
            "--attention-backend",
            "flashinfer",
            "--context-length",
            str(args.context_length),
            "--max-total-tokens",
            str(config[f"{role}_tokens"]),
            "--max-running-requests",
            str(args.max_running_requests),
            "--chunked-prefill-size",
            str(args.chunked_prefill_size),
            "--page-size",
            str(config.get("page_size", 1)),
            "--disaggregation-mode",
            role,
            "--disaggregation-transfer-backend",
            "layered" if args.mode == "layered" else args.stock_transfer_backend,
            "--disaggregation-bootstrap-port",
            str(args.bootstrap_port),
        ]
        if args.mode == "layered":
            commands[role] += [
                "--enable-layered-kv",
                "--layered-kv-config",
                str(config_path),
            ]
        elif args.mode in ("stock-eager", "stock-graph"):
            commands[role] += [
                "--disable-prefill-cuda-graph",
                "--disable-radix-cache",
                "--disable-overlap-schedule",
                "--disaggregation-decode-retraction-backup",
                "none",
            ]
            if args.mode == "stock-eager":
                commands[role].append("--disable-decode-cuda-graph")
        if args.stock_match_layered_schedule:
            commands[role] += [
                "--disable-radix-cache",
                "--disaggregation-decode-retraction-backup",
                "none",
                "--cuda-graph-backend-prefill",
                "breakable" if role == "prefill" else "disabled",
                "--cuda-graph-backend-decode",
                "full" if role == "decode" else "disabled",
            ]
            if role == "prefill":
                commands[role].append("--disable-overlap-schedule")
        if role == "decode" and args.stock_decode_attention_backend:
            commands[role] += [
                "--prefill-attention-backend",
                "flashinfer",
                "--decode-attention-backend",
                args.stock_decode_attention_backend,
            ]
        if args.diagnostic_otlp_endpoint:
            commands[role] += [
                "--enable-metrics",
                "--enable-request-time-stats-logging",
                "--enable-trace",
                "--otlp-traces-endpoint",
                args.diagnostic_otlp_endpoint,
                "--otlp-service-name",
                f"sglang-{role}",
            ]
        if role == "prefill" and args.prefill_graph_max_tokens is not None:
            commands[role].extend(
                ["--cuda-graph-max-bs-prefill", str(args.prefill_graph_max_tokens)]
            )
    commands["router"] = [
        python,
        "-m",
        "sglang_router.launch_router",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--pd-disaggregation",
        "--dp-aware",
        "--prefill",
        f"http://127.0.0.1:{args.prefill_port}",
        str(args.bootstrap_port),
        "--decode",
        f"http://127.0.0.1:{args.decode_port}",
        "--policy",
        "round_robin",
        "--worker-startup-timeout-secs",
        str(math.ceil(args.startup_timeout)),
    ]
    if args.diagnostic_otlp_endpoint:
        commands["router"] += [
            "--enable-trace",
            "--otlp-traces-endpoint",
            args.diagnostic_otlp_endpoint,
        ]
    return commands


def _check_children(children: dict[str, subprocess.Popen]) -> None:
    for name, child in children.items():
        code = child.poll()
        if code is not None:
            raise RuntimeError(f"{name} exited unexpectedly with status {code}")


def _wait_service(path: Path, children, stopped, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not stopped.is_set():
        _check_children(children)
        if path.is_socket():
            return True
        if time.monotonic() >= deadline:
            raise TimeoutError("Memory service did not create its socket in time")
        stopped.wait(0.25)
    return False


def _wait_http(urls: list[str], children, stopped, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    remaining = set(urls)
    # Local readiness probes must not follow inherited HTTP proxy settings.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while remaining and not stopped.is_set():
        _check_children(children)
        for url in tuple(remaining):
            try:
                with opener.open(url, timeout=3) as response:
                    if response.status == 200:
                        remaining.remove(url)
            except (OSError, urllib.error.URLError):
                pass
        if remaining and time.monotonic() >= deadline:
            raise TimeoutError(f"HTTP readiness timed out for {sorted(remaining)}")
        if remaining:
            stopped.wait(0.5)
    return not stopped.is_set()


def _live_groups(groups: set[int]) -> set[int]:
    """Inspect whole groups, even after their initial Popen parent has exited.

    Zombies have already released their CUDA contexts and cannot execute work.
    Requiring killpg(pgid, 0) to fail would hang on unreaped orphan zombies.
    """
    live = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = (
                (entry / "stat")
                .read_text(encoding="utf-8", errors="replace")
                .rsplit(")", 1)[1]
                .split()
            )
        except (FileNotFoundError, ProcessLookupError):
            continue
        group = int(fields[2])
        if group in groups and fields[0] not in ("Z", "X"):
            live.add(group)
    return live


def _signal_groups(groups: set[int], sig: signal.Signals) -> None:
    for group in groups:
        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            pass


def _stop_groups(children: list[subprocess.Popen], grace: float) -> bool:
    if not children:
        return True
    groups = {child.pid for child in children}
    _signal_groups(_live_groups(groups), signal.SIGTERM)
    for timeout, force in ((grace, False), (10.0, True)):
        if force:
            _signal_groups(_live_groups(groups), signal.SIGKILL)
        deadline = time.monotonic() + timeout
        while True:
            for child in children:
                child.poll()  # Reap direct children; descendants are checked below.
            if not _live_groups(groups):
                return True
            if time.monotonic() >= deadline:
                break
            time.sleep(0.1)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument(
        "--mode",
        choices=("layered", "stock-eager", "stock-graph", "stock"),
        default="layered",
    )
    parser.add_argument(
        "--stock-transfer-backend",
        choices=("mooncake", "mooncake_tcp", "nixl"),
        default="mooncake",
    )
    parser.add_argument(
        "--stock-decode-attention-backend",
        choices=("flashinfer", "trtllm_mha"),
        help="Select the stock decode worker's attention backend; prefill uses FlashInfer",
    )
    parser.add_argument(
        "--stock-match-layered-schedule",
        action="store_true",
        help="Use breakable prefill, FULL overlapped decode, and disable prefix reuse in stock",
    )
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("gb200.json")
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--host", default="127.0.0.1", help="Router bind address")
    parser.add_argument("--port", type=int, default=30000, help="Router HTTP port")
    parser.add_argument("--prefill-port", type=int, default=30001)
    parser.add_argument("--decode-port", type=int, default=30002)
    parser.add_argument("--bootstrap-port", type=int, default=8998)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--max-running-requests", type=int, default=16)
    parser.add_argument("--chunked-prefill-size", type=int, default=2048)
    parser.add_argument(
        "--prefill-graph-max-tokens",
        type=int,
        help="Largest token count captured by the prefill server",
    )
    parser.add_argument("--startup-timeout", type=float, default=1800.0)
    parser.add_argument("--shutdown-grace", type=float, default=30.0)
    parser.add_argument("--diagnostic-otlp-endpoint", help="Local OTLP gRPC endpoint")
    args = parser.parse_args()
    if args.prefill_graph_max_tokens is not None and args.prefill_graph_max_tokens <= 0:
        parser.error("--prefill-graph-max-tokens must be positive")
    config_path = args.config.resolve(strict=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("devices", [0, 1, 2, 3]) != [0, 1, 2, 3]:
        parser.error("This launcher requires devices=[0,1,2,3] in the shared config")
    for name in ("startup_timeout", "shutdown_grace"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    ports = [
        args.port,
        args.prefill_port,
        args.decode_port,
        args.bootstrap_port,
    ]
    if len(set(ports)) != len(ports) or any(not 1 <= port <= 65535 for port in ports):
        parser.error("All HTTP and bootstrap ports must be distinct and in 1..65535")
    for name in ("context_length", "max_running_requests", "chunked_prefill_size"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.stock_match_layered_schedule and args.mode != "stock":
        parser.error("--stock-match-layered-schedule requires --mode stock")
    if args.stock_decode_attention_backend and args.mode == "layered":
        parser.error("--stock-decode-attention-backend requires stock mode")
    if args.context_length > min(config["prefill_tokens"], config["decode_tokens"]):
        parser.error("Context length must fit each replica's configured KV capacity")
    repo = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(repo / "python"), env.get("PYTHONPATH", "")) if part
    )
    commands = _commands(args, config_path, config)
    _log(f"Working directory: {repo}")
    _log("CUDA_VISIBLE_DEVICES=0,1,2,3 (shared by all processes)")
    for name, command in commands.items():
        _log(f"{name}: {shlex.join(command)}")
    if args.dry_run:
        return 0
    if not sys.platform.startswith("linux"):
        parser.error("Launching requires Linux, CUDA and four GB200 GPUs")
    socket_path = Path(config["socket_path"])
    if args.mode == "layered" and os.path.lexists(socket_path):
        parser.error(
            f"Service socket already exists: {socket_path}; choose a fresh config path"
        )
    if args.mode == "layered" and not socket_path.parent.is_dir():
        parser.error(
            f"Service socket parent directory does not exist: {socket_path.parent}"
        )
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda _signum, _frame: stopped.set())
    children: dict[str, subprocess.Popen] = {}
    result = 0

    def start(name: str) -> None:
        children[name] = subprocess.Popen(
            commands[name],
            cwd=repo,
            env=env,
            start_new_session=True,
        )
        _log(f"Started {name}, process group {children[name].pid}")

    try:
        if args.mode == "layered":
            start("memory-service")
        if args.mode != "layered" or _wait_service(
            socket_path, children, stopped, args.startup_timeout
        ):
            # Both roles must start before waiting for readiness: the memory
            # service allocates only after all four replicas have loaded weights.
            start("prefill")
            start("decode")
            if _wait_http(
                [
                    f"http://127.0.0.1:{args.prefill_port}/ready",
                    f"http://127.0.0.1:{args.decode_port}/ready",
                ],
                children,
                stopped,
                args.startup_timeout,
            ):
                start("router")
                if _wait_http(
                    [f"http://127.0.0.1:{args.port}/readiness"],
                    children,
                    stopped,
                    args.startup_timeout,
                ):
                    _log(
                        f"Ready: http://{args.host}:{args.port}; Ctrl+C stops all processes"
                    )
                    while not stopped.wait(0.5):
                        _check_children(children)
    except Exception as exc:
        _log(f"Startup or serving failed: {exc}")
        result = 1
    finally:
        _log("Stopping router and all prefill/decode process groups")
        safe = False
        try:
            safe = _stop_groups(
                [
                    children[name]
                    for name in ("router", "prefill", "decode")
                    if name in children
                ],
                args.shutdown_grace,
            )
        except Exception as exc:
            _log(f"Cannot confirm worker shutdown: {exc}")
        owner = children.get("memory-service")
        if safe and owner is not None:
            _log("All worker groups have exited; stopping the memory service")
            if not _stop_groups([owner], args.shutdown_grace):
                _log(f"Memory service group {owner.pid} did not exit")
                result = 1
        elif not safe:
            _log(
                "Workers may still use CUDA IPC memory; the memory service is "
                f"being kept alive (PID {owner.pid if owner else 'unavailable'}). "
                "Stop remaining workers before stopping that service."
            )
            result = 1
    return result


if __name__ == "__main__":
    raise SystemExit(main())
