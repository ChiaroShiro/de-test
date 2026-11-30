"""Own all four GPUs' canonical KV allocations until every worker has exited.

Run with ``python -m sglang.srt.mem_cache.layered_kv.service --config FILE``.
Launch P and D concurrently: allocation waits for all four workers to load
their weights before checking each owner's remaining HBM budget.
"""

from __future__ import annotations

import argparse
import base64
import logging
import os
import select
import signal
import socket
import struct
import threading
import time
import uuid

import torch

from . import native
from .config import load_config, receive_message, send_message

logger = logging.getLogger(__name__)


class MemoryService:
    def __init__(self, config):
        self.config = config
        self.session_id = uuid.uuid4().hex
        self.condition = threading.Condition()
        self.clients = {}
        self.geometry = None
        self.response = None
        self.error = None
        self.allocations = []
        self.ready_clients = set()
        self.stop_requested = threading.Event()
        self.peer_processes = {}
        self.resident_geometry = {}

    def _allocate(self):
        cfg, geom = self.config, self.geometry
        layers, heads, dim = (geom[k] for k in ("layers", "heads", "head_dim"))
        if any(type(n) is not int or n <= 0 for n in (layers, heads, dim)):
            raise ValueError("Invalid KV geometry")
        if (
            geom["dtype"] not in ("torch.float16", "torch.bfloat16")
            or heads * dim * 2 % 16
        ):
            raise ValueError("KV must use FP16/BF16 with 16-byte-aligned token rows")
        owners = cfg.owners(layers)
        if cfg.resident and (
            geom["dtype"] != "torch.bfloat16"
            or dim != 128
            or max(owners.count(i) for i in range(4))
            - min(owners.count(i) for i in range(4))
            > 1
            or len(set(owners)) != 4
        ):
            raise ValueError(
                "Resident decode requires BF16/D128 and balanced KV across all four GPUs"
            )
        if cfg.decode_attention in ("fused", "fused_all") and (
            geom["dtype"] != "torch.bfloat16" or dim != 128
        ):
            raise ValueError(
                "Fused layered decode requires BF16 KV and head_dim=128. "
                "Select direct or staged for other supported KV shapes."
            )
        layer_bytes = cfg.layer_bytes(heads, dim)
        for index, device in enumerate(cfg.devices):
            capability = torch.cuda.get_device_capability(device)
            if capability != (10, 0):
                raise ValueError(
                    "Layered KV requires SM100 (GB200), matching its native extension; "
                    f"GPU {device} has compute capability {capability}"
                )
            for peer in cfg.devices:
                if peer != device and not torch.cuda.can_device_access_peer(
                    device, peer
                ):
                    raise ValueError(
                        f"CUDA peer access is unavailable between {device} and {peer}"
                    )
            role = "prefill" if index < 2 else "decode"
            staging = (
                4 * (cfg.capacity(role) + cfg.page_size) * heads * dim * 2
                if cfg.needs_staging(role)
                else 0
            )
            canonical = owners.count(index) * layer_bytes
            with torch.cuda.device(device):
                free, _ = torch.cuda.mem_get_info()
            required = canonical + staging + cfg.reserve_bytes
            if required > free:
                raise MemoryError(
                    f"GPU {device}: needs {required} bytes (canonical={canonical}, "
                    f"two-layer scratch={staging}, reserve={cfg.reserve_bytes}), "
                    f"only {free} free after model loading; lower role token capacities"
                )
            logger.info(
                "GPU %d: canonical %.3f GiB, scratch %.3f GiB, reserve %.3f GiB",
                device,
                canonical / 1024**3,
                staging / 1024**3,
                cfg.reserve_bytes / 1024**3,
            )
        handles = []
        for layer, owner in enumerate(owners):
            tensor = native.allocate(layer_bytes, cfg.devices[owner])
            self.allocations.append(tensor)
            # Padding and any unread slots are initialized. Completion precedes
            # publishing IPC handles, including across CUDA contexts/processes.
            with torch.cuda.device(cfg.devices[owner]):
                tensor.zero_()
            handles.append(
                base64.b64encode(native.export_handle(tensor)).decode("ascii")
            )
            logger.info(
                "Layer %d -> GPU %d (%d bytes, %s)",
                layer,
                cfg.devices[owner],
                layer_bytes,
                (
                    "two final decode replica slices shared by prefill"
                    if cfg.prefill_handoff == "direct"
                    else "four P/D replica slices"
                ),
            )
        for device in cfg.devices:
            torch.cuda.synchronize(device)
        self.response = {
            "session_id": self.session_id,
            "handles": handles,
            "owners": owners,
            "layer_bytes": layer_bytes,
        }
        if cfg.resident:
            from .owner_resident import MailboxGeometry

            mailboxes = []
            for rank in range(2):
                shape = self.resident_geometry[rank]
                if (
                    not isinstance(shape, list)
                    or len(shape) != 3
                    or any(type(n) is not int or n < 1 for n in shape)
                    or shape[2] % heads
                ):
                    raise ValueError(
                        "Invalid resident decode batch/context/GQA geometry"
                    )
                geometry = MailboxGeometry(layers, 4, *shape)
                dev = cfg.devices[rank + 2]
                with torch.cuda.device(dev):
                    raw = native.allocate(geometry.nbytes, dev)
                    self.allocations.append(raw)
                    raw.zero_()
                    torch.cuda.current_stream(dev).synchronize()
                mailboxes.append(
                    {
                        "geometry": shape,
                        "handle": base64.b64encode(native.export_handle(raw)).decode(
                            "ascii"
                        ),
                    }
                )
            self.response["resident_arenas"] = mailboxes
            self.response["resident_pids"] = [
                self.peer_processes[role, rank][0]
                for role in ("prefill", "decode")
                for rank in range(2)
            ]

    def _fail(self, message):
        # Called with condition held. Shutdown, rather than an unsolicited
        # framed write, also handles threads currently sending their response.
        if self.error is None:
            self.error = message
            logger.error("Layered KV session failed: %s", message)
        self.stop_requested.set()
        self.condition.notify_all()
        for key in self.ready_clients:
            try:
                self.clients[key].shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def serve_client(self, conn):
        key = None
        try:
            conn.settimeout(self.config.connect_timeout)
            request = receive_message(conn)
            role, rank = request["role"], request["replica_rank"]
            if (
                role not in ("prefill", "decode")
                or type(rank) is not int
                or rank not in (0, 1)
            ):
                raise ValueError("Expected one prefill/decode worker per DP rank 0/1")
            candidate = (role, rank)
            ordinal = self.config.devices[(0 if role == "prefill" else 2) + rank]
            configured = self.config.wire()
            received = request["config"]
            if received != configured:
                changed = {
                    key: (configured.get(key, "<missing>"), received.get(key, "<missing>"))
                    for key in configured.keys() | received.keys()
                    if key not in configured or key not in received or configured[key] != received[key]
                }
                raise ValueError(f"Layered KV config mismatch (service, worker): {changed}")
            if request["device"] != ordinal or request["uuid"] != str(
                torch.cuda.get_device_properties(ordinal).uuid
            ):
                raise ValueError("Worker/service CUDA_VISIBLE_DEVICES ordering differs")
            with self.condition:
                if self.stop_requested.is_set():
                    raise RuntimeError("Memory service is stopping")
                if candidate in self.clients:
                    raise ValueError(
                        f"Duplicate participant {candidate}; restart the session"
                    )
                if self.error:
                    raise RuntimeError(self.error)
                key = candidate
                self.clients[key] = conn
                # A closed Unix lease is not proof that CUDA IPC imports were
                # unmapped. On shutdown retain HBM until the worker PID exits.
                pid, _, _ = struct.unpack(
                    "3i",
                    conn.getsockopt(
                        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
                    ),
                )
                pidfd = os.pidfd_open(pid) if hasattr(os, "pidfd_open") else None
                self.peer_processes[key] = (pid, pidfd)
                if self.config.resident and role == "decode":
                    self.resident_geometry[rank] = request["resident_geometry"]
                if self.geometry is None:
                    self.geometry = request["geometry"]
                if self.geometry != request["geometry"]:
                    raise ValueError("P/D model KV geometry/dtype mismatch")
                if len(self.clients) == 4:
                    self._allocate()
                    self.condition.notify_all()
                deadline = time.monotonic() + self.config.connect_timeout
                while self.response is None and self.error is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            "All four P/D workers must join before allocation"
                        )
                    self.condition.wait(remaining)
                if self.error:
                    raise RuntimeError(self.error)
                send_message(conn, self.response)
                self.ready_clients.add(key)
            conn.settimeout(None)
            # The persistent connection is a lease. No reconnection into an old
            # pool: stale scheduler token IDs must never address a new session.
            if conn.recv(1):
                raise ValueError("Unexpected data on layered KV lifetime lease")
        except Exception as exc:
            try:
                send_message(conn, {"error": str(exc)})
            except OSError:
                pass
            with self.condition:
                if key is not None:
                    self._fail(str(exc))
            logger.exception("Layered KV worker connection failed")
        finally:
            with self.condition:
                if key is not None:
                    self._fail(f"Worker {key} disconnected; restart all participants")
            conn.close()

    def run(self):
        path = self.config.socket_path
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        bound = False
        previous_handlers = {}
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(
                signum, lambda *_: self.stop_requested.set()
            )
        try:
            # Never unlink a pre-existing socket; it may belong to a live job.
            listener.bind(path)
            bound = True
            os.chmod(path, 0o600)
            listener.listen(4)
            listener.settimeout(1.0)
            logger.info(
                "Layered KV memory service %s listening at %s", self.session_id, path
            )
            while not self.stop_requested.is_set():
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                threading.Thread(
                    target=self.serve_client, args=(conn,), daemon=True
                ).start()
        finally:
            listener.close()
            self.stop_requested.set()
            with self.condition:
                self._fail("Memory service stopping; stop all P/D worker processes")
                peers = list(self.peer_processes.values())
            if peers:
                logger.info("Retaining CUDA IPC allocations until all P/D workers exit")
            for pid, pidfd in peers:
                if pidfd is not None:
                    while not select.select([pidfd], [], [], 1.0)[0]:
                        pass
                    os.close(pidfd)
                else:
                    while True:
                        try:
                            os.kill(pid, 0)
                        except ProcessLookupError:
                            break
                        time.sleep(1.0)
            if bound:
                os.unlink(path)
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if os.name != "posix" or not torch.cuda.is_available():
        raise RuntimeError("Layered KV service requires Linux and CUDA")
    # Compile before opening the socket, so the four-worker allocation barrier
    # does not include first-build latency. --help still needs no compiler.
    native._extension()
    MemoryService(load_config(args.config)).run()


if __name__ == "__main__":
    main()
