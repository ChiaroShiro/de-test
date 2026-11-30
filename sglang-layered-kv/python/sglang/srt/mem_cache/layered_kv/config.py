"""Configuration and wire format for the single-host layered KV experiment."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import socket
import struct
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class LayeredKVConfig:
    socket_path: str
    prefill_tokens: int
    decode_tokens: int
    page_size: int = 1
    devices: tuple[int, ...] = (0, 1, 2, 3)
    layer_owners: tuple[int, ...] | None = None
    reserve_bytes: int = 2 * 1024**3
    connect_timeout: float = 600.0
    # Preserve existing JSON configurations. The GB200 example selects direct.
    decode_attention: str = "staged"
    decode_cuda_graph: bool = False
    decode_overlap_schedule: bool = False
    prefill_prefix_only: bool = False
    # Direct prefill writes leased decode pages on their final layer owner.
    prefill_handoff: str = "copy"
    prefill_cuda_graph: bool = False
    prefill_prefix_attention: str = "paged"
    resident_qwen_qkv: bool = False
    resident_direct_max_tokens: int = 0

    @property
    def resident(self) -> bool:
        return self.decode_attention == "resident" or self.all_trt

    @property
    def all_trt(self) -> bool:
        return self.decode_attention in ("resident_all_trt", "direct_all_trt")

    def capacity(self, role: str) -> int:
        if role not in ("prefill", "decode"):
            raise ValueError(f"Invalid layered KV role: {role}")
        return self.prefill_tokens if role == "prefill" else self.decode_tokens

    def owners(self, layers: int) -> tuple[int, ...]:
        owners = self.layer_owners or tuple(i % 4 for i in range(layers))
        if len(owners) != layers:
            raise ValueError("layer_owners must contain exactly one owner per layer")
        return owners

    def needs_staging(self, role: str) -> bool:
        if role == "prefill":
            return self.prefill_handoff == "copy"
        return self.decode_attention == "staged"

    def layer_bytes(self, heads: int, dim: int) -> int:
        rows = self.decode_tokens + self.page_size
        if self.prefill_handoff == "copy":
            rows += self.prefill_tokens + self.page_size
        return 2 * 2 * rows * heads * dim * 2  # two replicas, K/V, BF16/FP16

    def fused_layers(self, owners, replica_rank: int) -> frozenset[int]:
        # Owner indices address cfg.devices. Decode replicas use entries 2 and 3.
        return frozenset(
            layer
            for layer, owner in enumerate(owners)
            if self.decode_attention == "fused_all"
            or (self.decode_attention == "fused" and owner != 2 + replica_rank)
        )

    def owner_layers(self, owners, replica_rank: int) -> frozenset[int]:
        return frozenset(
            layer
            for layer, owner in enumerate(owners)
            if (self.decode_attention == "owner" and owner != 2 + replica_rank)
            or (self.decode_attention == "owner_paired" and owner == replica_rank)
        )

    def wire(self) -> dict:
        # JSON normalizes tuple/list representation for cross-process comparison.
        return json.loads(json.dumps(dataclasses.asdict(self)))


def load_config(path: str) -> LayeredKVConfig:
    if not path:
        raise ValueError("--enable-layered-kv requires --layered-kv-config")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Layered KV configuration must be a JSON object")
    for key in ("devices", "layer_owners"):
        if key in data and data[key] is not None:
            data[key] = tuple(data[key])
    cfg = LayeredKVConfig(**data)
    if not os.path.isabs(cfg.socket_path) or len(os.fsencode(cfg.socket_path)) > 100:
        raise ValueError("socket_path must be an absolute Unix socket path <=100 bytes")
    if len(cfg.devices) != 4 or len(set(cfg.devices)) != 4:
        raise ValueError("Exactly four distinct CUDA device ordinals are required")
    if any(type(d) is not int or d < 0 for d in cfg.devices):
        raise ValueError("devices must be nonnegative integer CUDA ordinals")
    for key in ("prefill_tokens", "decode_tokens", "page_size"):
        value = getattr(cfg, key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if cfg.prefill_tokens % cfg.page_size or cfg.decode_tokens % cfg.page_size:
        raise ValueError("Both role capacities must be page-aligned")
    if type(cfg.reserve_bytes) is not int or cfg.reserve_bytes < 0:
        raise ValueError("reserve_bytes must be a nonnegative integer")
    if not math.isfinite(cfg.connect_timeout) or cfg.connect_timeout <= 0:
        raise ValueError("connect_timeout must be finite and positive")
    if cfg.decode_attention not in (
        "staged",
        "direct",
        "fused",
        "fused_all",
        "owner",
        "owner_paired",
        "resident",
        "resident_all_trt",
        "direct_all_trt",
    ):
        raise ValueError(
            "decode_attention must be staged, direct, fused, fused_all, owner, "
            "owner_paired, resident, resident_all_trt or direct_all_trt"
        )
    if cfg.resident and (
        cfg.page_size not in (1, 16) or cfg.prefill_handoff != "direct"
    ):
        raise ValueError(
            "Resident decode requires 1- or 16-token pages and direct prefill handoff"
        )
    if cfg.all_trt and cfg.page_size != 16:
        raise ValueError("Full TRT decode requires a 16-token paged allocator")
    if cfg.resident_qwen_qkv and not cfg.all_trt:
        raise ValueError("resident_qwen_qkv requires a full TRT decode configuration")
    if type(cfg.resident_direct_max_tokens) is not int or cfg.resident_direct_max_tokens < 0:
        raise ValueError("resident_direct_max_tokens must be a nonnegative integer")
    if cfg.resident_direct_max_tokens and cfg.decode_attention != "resident_all_trt":
        raise ValueError("Adaptive placement requires resident_all_trt")
    if cfg.prefill_handoff not in ("copy", "direct"):
        raise ValueError("prefill_handoff must be copy or direct")
    if cfg.prefill_prefix_attention not in ("paged", "cutlass_runs"):
        raise ValueError("prefill_prefix_attention must be paged or cutlass_runs")
    if (
        cfg.prefill_prefix_attention == "cutlass_runs"
        and cfg.prefill_handoff != "direct"
    ):
        raise ValueError("cutlass_runs requires direct prefill handoff")
    for flag in (
        "decode_cuda_graph",
        "decode_overlap_schedule",
        "prefill_prefix_only",
        "prefill_cuda_graph",
        "resident_qwen_qkv",
    ):
        if type(getattr(cfg, flag)) is not bool:
            raise ValueError(f"{flag} must be a boolean")
    if cfg.decode_cuda_graph and cfg.decode_attention == "staged":
        raise ValueError(
            "decode_cuda_graph requires a decode path without history staging"
        )
    if cfg.decode_overlap_schedule and not cfg.decode_cuda_graph:
        raise ValueError("decode_overlap_schedule requires decode_cuda_graph")
    if cfg.prefill_cuda_graph and cfg.prefill_handoff != "direct":
        raise ValueError("prefill_cuda_graph requires direct prefill handoff")
    if cfg.layer_owners is not None and (
        not cfg.layer_owners
        or any(type(d) is not int or d not in range(4) for d in cfg.layer_owners)
    ):
        raise ValueError("layer_owners must contain indices 0..3 into devices")
    return cfg


_MAX_FRAME = 16 * 1024**2


def send_message(conn: socket.socket, message: dict) -> None:
    payload = json.dumps(message, separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > _MAX_FRAME:
        raise ValueError("Layered KV control message is too large")
    conn.sendall(struct.pack("!I", len(payload)) + payload)


def _read_exact(conn: socket.socket, size: int) -> bytes:
    parts = bytearray()
    while len(parts) < size:
        data = conn.recv(size - len(parts))
        if not data:
            raise ConnectionError("Layered KV memory service disconnected")
        parts.extend(data)
    return bytes(parts)


def receive_message(conn: socket.socket) -> dict:
    size = struct.unpack("!I", _read_exact(conn, 4))[0]
    if size > _MAX_FRAME:
        raise ValueError("Layered KV control message exceeds size limit")
    result = json.loads(_read_exact(conn, size))
    if not isinstance(result, dict):
        raise ValueError("Layered KV control message must be an object")
    return result
