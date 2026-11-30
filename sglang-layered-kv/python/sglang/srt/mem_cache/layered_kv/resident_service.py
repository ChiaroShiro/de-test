"""Arm attention graphs in the existing physical-owner worker processes."""

from __future__ import annotations

import logging
import os
import socket
import struct
import threading
import time

import torch

from sglang.kernels.ops.communication.owner_mailbox import warmup_owner_mailbox

from .owner_resident import ResidentGraph, flash_plan_sizes

logger = logging.getLogger(__name__)

# A single Unix seqpacket carries each command. PREPARE is acknowledged by
# all three owners before any ARM is sent. Steady-state ARM has no host ACK:
# the per-layer device reply is the completion fence consumed by the model.
_PREPARE = struct.Struct("!cII15q")
_PREPARE_PAGES = struct.Struct("!cII")
_ARM = struct.Struct("!cI")
_PEERCRED = struct.Struct("3i")
_TIMEOUT_NS = 8_000_000_000


class ResidentAttentionPlacement:
    capture_labels = ("kv_owner", "kv_direct")

    def __init__(self, direct_max_tokens):
        self.direct_max_tokens = direct_max_tokens

    def select(self, batch):
        # The scheduler knows the unpadded sum. No per-layer decision or
        # device readback is needed; unknown lengths use the owner path.
        total = batch.seq_lens_sum
        if total is not None and total <= self.direct_max_tokens:
            return "kv_direct"
        return "kv_owner"


class ResidentWorker:
    def __init__(self, client):
        self.client = client
        self.index = client.config.devices.index(client._device.index)
        self.device = client._device
        self.sender = self.index - 2 if self.index >= 2 else None
        self.owners = client.owners
        self.page_size = client.config.page_size
        self.pull_only = client.config.decode_attention == "direct_all_trt"
        self.qwen_device_counter = False
        if self.sender is not None and client.config.resident_qwen_qkv:
            from sglang.srt.environ import envs

            self.qwen_device_counter = envs.SGLANG_OPT_RESIDENT_QWEN_DEVICE_COUNTER.get()
        self.placement = (
            ResidentAttentionPlacement(client.config.resident_direct_max_tokens)
            if self.sender is not None and client.config.resident_direct_max_tokens
            else None
        )
        self._logged_placements = set()
        self.arena = (
            client.resident_arenas[self.sender] if self.sender is not None else None
        )
        self.remote_layers = (
            {i for i, owner in enumerate(self.owners) if owner != self.index}
            if self.sender is not None
            else set()
        )
        if self.pull_only:
            self.remote_layers.clear()
        self.first_remote_layer = min(self.remote_layers, default=None)
        self.replay_plan = None
        self._plans = {}
        self._channels = []
        self._incoming = set()
        self._server_graphs = {}
        self._workspace_bytes = {}
        self._capture_lock = threading.Lock()
        self._ready_senders = set()
        self._condition = threading.Condition()
        self._model_captured = threading.Event()
        self._closed = False
        self._failure = None
        self.started = False
        if not self.pull_only or self.sender is not None:
            warmup_owner_mailbox()
        self._listener = None
        if self.pull_only:
            return
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._listener.bind(self._address(self.index))
        self._listener.listen(2)
        threading.Thread(target=self._accept, daemon=True).start()

    def _address(self, owner):
        # Linux abstract sockets disappear with their owning process and do
        # not add a filesystem path to the configured broker socket.
        return f"\0sgl-layer-owner-{self.client.session_id}-{owner}"

    def check_alive(self):
        if self._failure is not None:
            raise RuntimeError("Resident attention worker failed") from self._failure

    def validate_decode_backend(self, backend, use_tensor_cores):
        # Only a page-one requester publishes the FA2 tensor-core plan.
        # Page16 owners consume a compact block table, and P has no requester.
        if (
            self.arena is not None
            and self.page_size == 1
            and (backend != "fa2" or not use_tensor_cores)
        ):
            raise ValueError(
                "Resident page-one decode requires the FlashInfer FA2 tensor-core plan"
            )

    def _fail(self, exc):
        if self._closed:
            return
        with self._condition:
            self._failure = exc
            self._condition.notify_all()
        logger.exception("Resident attention worker on GPU %s failed", self.device)
        # Revoke the existing four-worker lease if an ARM can have been lost.
        try:
            self.client._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _accept(self):
        try:
            while not self._closed:
                conn, _ = self._listener.accept()
                pid, uid, _ = _PEERCRED.unpack(
                    conn.getsockopt(
                        socket.SOL_SOCKET, socket.SO_PEERCRED, _PEERCRED.size
                    )
                )
                if uid != os.geteuid() or pid not in self.client.resident_pids[2:]:
                    conn.close()
                    continue
                sender = self.client.resident_pids[2:].index(pid)
                if sender + 2 == self.index:
                    conn.close()
                    continue
                self._incoming.add(conn)
                threading.Thread(
                    target=self._serve, args=(sender, conn), daemon=True
                ).start()
        except Exception as exc:
            self._fail(exc)

    def _serve(self, sender, conn):
        try:
            with torch.cuda.device(self.device), torch.inference_mode():
                # No streams, plans, or other GPU calls on the control threads
                # until this worker has completed its own model capture.
                if not self._model_captured.wait(self.client.config.connect_timeout):
                    raise TimeoutError("Timed out waiting for resident model capture")
                arena = self.client.resident_arenas[sender]
                keys, values = self.client.buffers("decode", sender)
                kv = {
                    i: (keys[i], values[i])
                    for i, owner in enumerate(self.owners)
                    if owner == self.index
                }
                heads = next(iter(kv.values()))[0].shape[-2]
                stream = torch.cuda.Stream(device=self.device)
                graphs = self._server_graphs[sender] = {}
                self._workspace_bytes[sender] = 0
                workspace = None
                while packet := conn.recv(_PREPARE.size + 1):
                    if packet[:1] == b"A":
                        _, idx = _ARM.unpack(packet)
                        graphs[idx].arm()
                    elif packet[:1] in (b"P", b"T"):
                        pages = self.page_size == 16
                        header = _PREPARE_PAGES if pages else _PREPARE
                        op, idx, batch, *sig = header.unpack(packet)
                        if op != (b"T" if pages else b"P"):
                            raise ValueError(
                                "Resident attention PREPARE backend mismatch"
                            )
                        if idx in graphs or not 0 < batch <= arena.geometry.max_batch:
                            raise ValueError("Invalid resident PREPARE")
                        nbytes = (
                            128 << 20
                            if pages
                            else flash_plan_sizes(
                                sig, batch, arena.geometry.q_heads, heads
                            )[1]
                        )
                        # Graphs keep their workspace alive if a later plan
                        # needs more. All shapes for this sender use one stream.
                        with self._capture_lock:
                            if workspace is None or nbytes > workspace.nbytes:
                                workspace = torch.zeros(
                                    max(16 << 20, nbytes),
                                    device=self.device,
                                    dtype=torch.uint8,
                                )
                                self._workspace_bytes[sender] += workspace.nbytes
                                stream.wait_stream(
                                    torch.cuda.current_stream(self.device)
                                )
                            if pages:
                                graphs[idx] = ResidentGraph.from_trt_pages(
                                    arena,
                                    self.index,
                                    batch,
                                    kv,
                                    workspace,
                                    page_size=self.page_size,
                                    scale=128**-0.5,
                                    timeout_ns=_TIMEOUT_NS,
                                    stream=stream,
                                )
                            else:
                                graphs[idx] = ResidentGraph.from_flash_plan(
                                    arena,
                                    self.index,
                                    batch,
                                    kv,
                                    sig,
                                    workspace,
                                    scale=128**-0.5,
                                    timeout_ns=_TIMEOUT_NS,
                                    stream=stream,
                                    localize_plan=True,
                                )
                        conn.sendall(b"K")
                    elif packet == b"R":
                        with self._condition:
                            self._ready_senders.add(sender)
                            self._condition.notify_all()
                    else:
                        raise ValueError("Unknown resident control packet")
                if not self._closed:
                    raise ConnectionError("Resident decode peer disconnected")
        except Exception as exc:
            self._fail(exc)
        finally:
            conn.close()

    def remember(self, wrapper, batch):
        # Model capture is local; no owner waits are ever armed by dummy runs.
        if self.pull_only:
            return
        key = batch, () if self.page_size == 16 else tuple(wrapper._plan_info)
        if key not in self._plans:
            self._plans[key] = None

    def _prepare(self, batch, signature):
        key = batch, tuple(signature)
        idx = self._plans.get(key)
        if idx is None:
            idx = len([value for value in self._plans.values() if value is not None])
            packet = (
                _PREPARE_PAGES.pack(b"T", idx, batch)
                if self.page_size == 16
                else _PREPARE.pack(b"P", idx, batch, *signature)
            )
            for conn in self._channels:
                conn.sendall(packet)
            for conn in self._channels:
                if conn.recv(8) != b"K":
                    raise ConnectionError("Resident owner did not acknowledge PREPARE")
            self._plans[key] = idx
        return idx

    def finish_capture(self):
        if self.started:
            return
        if self.pull_only:
            self.started = True
            logger.info(
                "Direct TRT GPU %s ready: %d authoritative layers, all decode attention "
                "runs on the requester, no owner control streams or ARM packets",
                self.device,
                self.owners.count(self.index),
            )
            return
        self._model_captured.set()
        deadline = time.monotonic() + self.client.config.connect_timeout
        try:
            if self.sender is not None:
                for owner in sorted(set(self.owners) - {self.index}):
                    conn = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                    self._channels.append(conn)
                    conn.settimeout(self.client.config.connect_timeout)
                    # Every listener is opened in KV pool construction, before
                    # model capture starts. Account for asymmetric role startup.
                    while True:
                        try:
                            conn.connect(self._address(owner))
                            break
                        except ConnectionRefusedError:
                            self.client.check_alive()
                            if time.monotonic() >= deadline:
                                raise
                            time.sleep(0.05)
                for batch, signature in list(self._plans):
                    self._prepare(batch, signature)
                for conn in self._channels:
                    conn.sendall(b"R")
            expected = {sender for sender in range(2) if sender + 2 != self.index}
            with self._condition:
                while self._ready_senders != expected:
                    self.check_alive()
                    self.client.check_alive()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Resident CUDA graph preparation timed out")
                    self._condition.wait(min(remaining, 1))
            self.started = True
            logger.info(
                "Resident owner GPU %s ready: %d authoritative layers, %d sender streams, "
                "%d owner graphs, %.1f MiB private owner workspaces, %d prepared requester plans, "
                "%d remote decode layers",
                self.device,
                self.owners.count(self.index),
                len(expected),
                sum(map(len, self._server_graphs.values())),
                sum(self._workspace_bytes.values()) / (1 << 20),
                len(self._plans),
                len(self.remote_layers),
            )
        except BaseException as exc:
            self._fail(exc)
            raise

    def direct_step(self, batch):
        if self.placement is None:
            return self.pull_only
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_capture_attention_variant,
        )

        variant = get_capture_attention_variant()
        if variant is None:
            variant = self.placement.select(batch)
        return variant == "kv_direct"

    def arm(
        self, wrapper, batch, used_slots, table, requests, lengths, *, direct=False
    ):
        if not self.started:
            raise RuntimeError("Resident replay before the workers completed startup")
        self.check_alive()
        try:
            if self.page_size == 16:
                self.arena.publish_pages(
                    table, requests[:batch], lengths[:batch], self.page_size
                )
                signature = ()
            else:
                signature = self.arena.publish_plan(wrapper, batch, used_slots)
            if self.pull_only or direct:
                return
            idx = self._prepare(batch, signature)
            packet = _ARM.pack(b"A", idx)
            for conn in self._channels:
                conn.sendall(packet)
        except BaseException as exc:
            self._fail(exc)
            raise

    def arm_replay(self, variant):
        if self.replay_plan is None:
            raise RuntimeError("Resident replay has no current FlashInfer plan")
        plan, self.replay_plan = self.replay_plan, None
        if self.placement is not None and variant not in self.placement.capture_labels:
            raise RuntimeError(
                f"Missing resident placement for CUDA graph replay: {variant}"
            )
        self.arm(*plan, direct=variant == "kv_direct")
        if self.placement is not None and variant not in self._logged_placements:
            self._logged_placements.add(variant)
            logger.info(
                "Resident decode GPU %s replayed %s, batch=%d, packed tokens=%s, direct limit=%d",
                self.device,
                variant,
                plan[1],
                plan[2],
                self.placement.direct_max_tokens,
            )

    @staticmethod
    def check_layer(layer):
        if (
            layer.scaling != 128**-0.5
            or layer.logit_cap
            or layer.k_scale_float not in (None, 1.0)
            or layer.v_scale_float not in (None, 1.0)
        ):
            raise ValueError("Resident attention requires ordinary unscaled BF16 GQA")

    def attend(self, q, layer, append):
        self.check_layer(layer)
        return self.arena.attend(
            q, layer.layer_id, self.owners[layer.layer_id], _TIMEOUT_NS, append=append
        )

    def qwen_attention(self, model, positions, qkv, batch, pool, native_decode):
        from sglang.kernels.ops.communication.owner_qwen_qkv import (
            owner_mailbox_qwen_qkv,
        )
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        layer = model.attn
        rope = model.rotary_emb
        if (
            type(rope) is not RotaryEmbedding
            or not rope.is_neox_style
            or rope.rotary_dim != 128
            or rope.cos_sin_cache.dtype != torch.float32
            or qkv.dtype != torch.bfloat16
            or model.q_norm.weight.dtype != qkv.dtype
            or model.k_norm.weight.dtype != qkv.dtype
            or model.q_norm.variance_epsilon != model.k_norm.variance_epsilon
            or layer.scaling != 128**-0.5
            or layer.logit_cap
            or layer.k_scale_float not in (None, 1.0)
            or layer.v_scale_float not in (None, 1.0)
        ):
            raise ValueError(
                "Resident Qwen QKV requires ordinary BF16 Q/K RMSNorm and full-head FP32 NeoX RoPE"
            )
        b = qkv.shape[0]
        recording = torch.cuda.is_current_stream_capturing()
        live = self.started and not get_is_capture_mode()
        direct = self.direct_step(batch)
        with pool.layer_scope(layer, batch):
            if live and not recording and layer.layer_id == pool.start_layer:
                self.arm(
                    None,
                    b,
                    batch.seq_lens_sum,
                    pool._req_to_token_pool.req_to_token,
                    batch.req_pool_indices,
                    batch.seq_lens,
                    direct=direct,
                )
            owner = self.owners[layer.layer_id]
            remote = (
                not direct
                and layer.layer_id in self.remote_layers
                and (recording or live)
            )
            query = self.arena.query_slot(
                layer.layer_id, owner if remote else self.index, b
            )
            kv = pool.get_kv_buffer(layer.layer_id)
            loc = KVWriteLoc.for_layer(batch, layer)
            pool._check_physical_write_loc(loc, "resident Qwen QKV")
            owner_mailbox_qwen_qkv(
                qkv.view(b, -1, 128),
                model.q_norm.weight,
                model.k_norm.weight,
                rope.cos_sin_cache,
                positions,
                *kv,
                loc.loc,
                query,
                self.arena.flags[layer.layer_id],
                model.q_norm.variance_epsilon,
                remote,
                device_counter=self.qwen_device_counter,
            )
            if remote:
                out = self.arena.wait_output(layer.layer_id, owner, b, _TIMEOUT_NS)
            else:
                out = native_decode.run(
                    query,
                    kv,
                    self.arena.pages(b, self.page_size),
                    self.arena.lengths[:b],
                )
            return out.view(b, -1)

    def close(self):
        self._closed = True
        self._model_captured.set()
        for conn in [self._listener, *self._channels, *self._incoming]:
            if conn is None:
                continue
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()
