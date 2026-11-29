"""Keep CUDA IPC mappings and a service lease alive for a worker's lifetime."""

from __future__ import annotations

import base64
import select
import socket
import time

import torch

from . import native
from .config import load_config, receive_message, send_message


class LayeredKVClient:
    def __init__(
        self,
        *,
        config_path,
        role,
        replica_rank,
        layer_num,
        head_num,
        head_dim,
        dtype,
        page_size,
        device,
        model_identity,
    ):
        self.config = cfg = load_config(config_path)
        self._socket = None
        self._mappings = []
        self._buffers = {}
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Layered KV supports only FP16 and BF16")
        if page_size != cfg.page_size or replica_rank not in (0, 1):
            raise ValueError("Layered KV requires matching page size and DP=2")
        self.replica_rank = replica_rank
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("Layered KV requires CUDA")
        ordinal = dev.index if dev.index is not None else torch.cuda.current_device()
        expected = cfg.devices[(0 if role == "prefill" else 2) + replica_rank]
        if ordinal != expected:
            raise ValueError(
                f"{role} DP rank {replica_rank} must use CUDA device {expected}"
            )
        # All five processes must use the same CUDA_VISIBLE_DEVICES ordering.
        # Match UUID as well as ordinal, so a role-local mask fails at startup.
        gpu_uuid = str(torch.cuda.get_device_properties(ordinal).uuid)
        deadline = time.monotonic() + cfg.connect_timeout
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(cfg.connect_timeout)
        try:
            while True:
                try:
                    conn.connect(cfg.socket_path)
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out connecting to layered KV service")
                    time.sleep(0.1)
            send_message(
                conn,
                {
                    "config": cfg.wire(),
                    "role": role,
                    "replica_rank": replica_rank,
                    "device": ordinal,
                    "uuid": gpu_uuid,
                    "geometry": {
                        "layers": layer_num,
                        "heads": head_num,
                        "head_dim": head_dim,
                        "dtype": str(dtype),
                        "model_identity": model_identity,
                    },
                },
            )
            response = receive_message(conn)
            if "error" in response:
                raise RuntimeError(response["error"])
            self.session_id = response["session_id"]
            self.owners = response["owners"]
            layer_bytes = (
                4
                * (cfg.prefill_tokens + cfg.decode_tokens + 2 * page_size)
                * head_num
                * head_dim
                * 2
            )
            if (
                len(response["handles"]) != layer_num
                or response["layer_bytes"] != layer_bytes
            ):
                raise RuntimeError("Layered KV service returned incompatible geometry")
            for encoded in response["handles"]:
                mapping = native.import_handle(
                    base64.b64decode(encoded, validate=True), layer_bytes, ordinal
                )
                self._mappings.append(mapping)
            for buffer_role in ("prefill", "decode"):
                rows = cfg.capacity(buffer_role) + page_size
                shard_elems = 2 * rows * head_num * head_dim
                role_offset = (
                    0
                    if buffer_role == "prefill"
                    else 4 * (cfg.prefill_tokens + page_size) * head_num * head_dim
                )
                for rank in range(2):
                    offset = role_offset + rank * shard_elems
                    ks, vs = [], []
                    for mapping in self._mappings:
                        shard = mapping.view(dtype)[offset : offset + shard_elems].view(
                            2, rows, head_num, head_dim
                        )
                        ks.append(shard[0])
                        vs.append(shard[1])
                    self._buffers[buffer_role, rank] = (ks, vs)
            conn.settimeout(None)
            self._socket = conn
        except BaseException:
            conn.close()
            raise

    def buffers(self, role, replica_rank=None):
        if replica_rank is None:
            replica_rank = self.replica_rank
        return self._buffers[role, replica_rank]

    def capacity(self, role):
        return self.config.capacity(role)

    def check_alive(self):
        if self._socket is None:
            raise RuntimeError("Layered KV client has been closed")
        if select.select([self._socket], [], [], 0)[0]:
            # The service never sends further successful responses: data or EOF
            # means the collective session failed and its mappings are unusable.
            raise RuntimeError(
                "Layered KV session lost a participant; restart all five processes"
            )

    def close(self):
        # Do not explicitly release mappings here: pool views may still hold
        # references. Tensor deleters close each mapping at its true last use.
        if self._socket is not None:
            torch.cuda.synchronize()
            self._socket.close()
            self._socket = None


def connect_pool(**kwargs):
    return LayeredKVClient(**kwargs)
