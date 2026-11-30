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
        q_heads=None,
        max_batch=None,
        context=None,
        model_context_len=None,
    ):
        self.config = cfg = load_config(config_path)
        if cfg.all_trt and model_context_len is not None:
            # Match the native TRT-LLM dispatch bound. The request table can
            # include extra padding columns beyond the supported context.
            context = model_context_len
        self._socket = None
        self._mappings = []
        self._buffers = {}
        self._owner_views = {}
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Layered KV supports only FP16 and BF16")
        if page_size != cfg.page_size or replica_rank not in (0, 1):
            raise ValueError("Layered KV requires matching page size and DP=2")
        self.replica_rank = replica_rank
        self.role = role
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("Layered KV requires CUDA")
        ordinal = dev.index if dev.index is not None else torch.cuda.current_device()
        self._device = torch.device("cuda", ordinal)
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
                    "resident_geometry": (
                        [max_batch, context, q_heads]
                        if cfg.resident and role == "decode"
                        else None
                    ),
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
            self.owners = tuple(response["owners"])
            layer_bytes = cfg.layer_bytes(head_num, head_dim)
            if (
                len(response["handles"]) != layer_num
                or response["layer_bytes"] != layer_bytes
                or self.owners != cfg.owners(layer_num)
            ):
                raise RuntimeError("Layered KV service returned incompatible geometry")
            self._handles = [
                base64.b64decode(encoded, validate=True)
                for encoded in response["handles"]
            ]
            if cfg.resident:
                from .owner_resident import MailboxGeometry, OwnerArena

                self.resident_pids = tuple(response["resident_pids"])
                self.resident_arenas = []
                for sender, spec in enumerate(response["resident_arenas"]):
                    if cfg.decode_attention == "direct_all_trt" and (
                        role != "decode" or sender != replica_rank
                    ):
                        self.resident_arenas.append(None)
                        continue
                    geom = MailboxGeometry(layer_num, 4, *spec["geometry"])
                    raw = native.import_handle(
                        base64.b64decode(spec["handle"], validate=True),
                        geom.nbytes,
                        ordinal,
                    )
                    self.resident_arenas.append(OwnerArena(raw, geom))
            for handle in self._handles:
                mapping = native.import_handle(handle, layer_bytes, ordinal)
                self._mappings.append(mapping)
            if cfg.prefill_handoff == "direct":
                # One physical K plane and one V plane. Either decode replica
                # can join a P batch, so P indexes the whole plane. A decoder
                # retains its normal replica-local allocator and physical IDs.
                rows = cfg.decode_tokens + page_size
                whole = [
                    m.view(dtype).view(2, 2 * rows, head_num, head_dim)
                    for m in self._mappings
                ]
                self._buffers["decode_all", 0] = (
                    [layer[0] for layer in whole],
                    [layer[1] for layer in whole],
                )
                for rank in range(2):
                    self._buffers["decode", rank] = tuple(
                        [p.narrow(0, rank * rows, rows) for p in planes]
                        for planes in self._buffers["decode_all", 0]
                    )
            else:
                self._build_role_buffers(cfg, page_size, head_num, head_dim, dtype)
            conn.settimeout(None)
            self._socket = conn
        except BaseException:
            conn.close()
            raise

    def _build_role_buffers(self, cfg, page_size, head_num, head_dim, dtype):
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

    def buffers(self, role, replica_rank=None):
        if replica_rank is None:
            replica_rank = self.replica_rank
        return self._buffers[role, replica_rank]

    def capacity(self, role):
        return self.config.capacity(role)

    def owner_kv_buffers(self, layer_id):
        """Map this replica's two planes into the physical owner's CUDA context."""
        if self._socket is None:
            raise RuntimeError("Layered KV client has been closed")
        keys, values = self.buffers(self.role)
        owner = self.config.devices[self.owners[layer_id]]
        planes = keys[layer_id], values[layer_id]
        if owner == self._device.index:
            return planes
        if layer_id not in self._owner_views:
            mapping = native.import_handle(
                self._handles[layer_id], self._mappings[layer_id].numel(), owner
            ).view(planes[0].dtype)
            # Both mappings describe the entire exported allocation. Reuse the
            # original D replica's offsets, including its role's reserved page.
            self._owner_views[layer_id] = tuple(
                mapping.narrow(0, plane.storage_offset(), plane.numel()).view(
                    plane.shape
                )
                for plane in planes
            )
        return self._owner_views[layer_id]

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
            try:
                devices = {self._device} | {
                    keys.device for keys, _ in self._owner_views.values()
                }
                for device in devices:
                    torch.cuda.synchronize(device)
            finally:
                self._socket.close()
                self._socket = None


def connect_pool(**kwargs):
    return LayeredKVClient(**kwargs)
