"""Layer-owned CUDA IPC KV storage with two local attention staging slots.

Only the broker's buffers are authoritative. Both DP replicas, and both PD
namespaces, of a layer live on its one owner GPU. The local buffers are
temporary read/write working sets; they never become PD transfer endpoints.
"""

from __future__ import annotations

import atexit
import logging
from contextlib import contextmanager
from typing import Optional

import torch

from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc

logger = logging.getLogger(__name__)
_POOL: Optional["LayeredKVPool"] = None


def get_layered_pool() -> "LayeredKVPool":
    if _POOL is None:
        raise RuntimeError("The layered KV pool has not been initialized")
    return _POOL


class LayeredKVPool(MHATokenToKVPool):
    layered_kv_enabled = True

    def __init__(
        self,
        *args,
        layered_kv_config: str,
        role: str,
        replica_rank: int,
        req_to_token_pool,
        model_identity: str,
        **kwargs,
    ):
        global _POOL
        if _POOL is not None:
            raise RuntimeError("Only one layered KV model may run in a worker")
        self._config_path = layered_kv_config
        self.role = role
        self.replica_rank = replica_rank
        self._model_identity = model_identity
        self._req_to_token_pool = req_to_token_pool
        self._connection = None
        self._closed = False
        self._failed = False
        self._active_layer = None
        self._next_layer = None
        self._epoch = 0
        self._write_indices = None
        self._active_indices = None
        self._stages = []
        # All writes run on the forward stream.  The parent's optional alternate
        # store stream would invalidate the staging-slot lifetime fences.
        kwargs["enable_alt_stream"] = False
        kwargs["enable_kv_cache_copy"] = False
        super().__init__(*args, **kwargs)
        self._transfer_stream = torch.cuda.Stream(device=self.device)
        self._ready = [torch.cuda.Event() for _ in range(2)]
        self._consumed = [torch.cuda.Event() for _ in range(2)]
        self._slot_used = [False, False]
        self._resident = [None, None]
        _POOL = self
        atexit.register(self.close)

    def _create_buffers(self):
        from sglang.srt.mem_cache.layered_kv.client import connect_pool

        if (
            self.dtype not in (torch.float16, torch.bfloat16)
            or self.head_dim != self.v_head_dim
            or self.kv_cache_layout != "nhd"
            or self.post_capture_active
            or self.is_quantized_kv_cache
            or self.start_layer != 0
            or self.layer_num < 2
        ):
            raise ValueError(
                "Layered KV requires at least two full-attention layers, "
                "FP16/BF16 NHD KV, equal K/V head dimensions and no PP"
            )
        self.k_scale_buffer = self.v_scale_buffer = None
        self.native_k_scale_buffer = self.native_v_scale_buffer = None
        self.dq_k_buffer = self.dq_v_buffer = None
        self._connection = connect_pool(
            config_path=self._config_path,
            role=self.role,
            replica_rank=self.replica_rank,
            layer_num=self.layer_num,
            head_num=self.head_num,
            head_dim=self.head_dim,
            dtype=self.dtype,
            page_size=self.page_size,
            device=self.device,
            model_identity=self._model_identity,
        )
        if self._connection.capacity(self.role) != self.size:
            raise ValueError("Broker and scheduler KV capacities disagree")
        self.session_id = self._connection.session_id
        # Keep these lists canonical: PD reads them through the normal buffer
        # descriptors, while attention reads exclusively through our getters.
        self.k_buffer, self.v_buffer = self._connection.buffers(self.role)
        shape = (self.size + self.page_size, self.head_num, self.head_dim)
        self._stages = [
            tuple(
                torch.empty(shape, dtype=self.dtype, device=self.device)
                for _ in range(2)
            )
            for _ in range(2)
        ]
        self._kv_buffer_descs = self._build_kv_buffer_descs()
        self._init_data_ptrs_and_strides()

    def _finalize_allocation_log(self, num_tokens: int):
        canonical = sum(
            t.numel() * t.element_size()
            for group in (self.k_buffer, self.v_buffer)
            for t in group
        )
        staging = sum(
            t.numel() * t.element_size() for slot in self._stages for t in slot
        )
        # ModelRunner memory accounting concerns allocations in this process.
        # The broker separately checks and reports authoritative HBM per owner.
        self.mem_usage = staging / (1 << 30)
        logger.info(
            "Layered KV %s DP%d: %d tokens, %.3f GiB addressable canonical KV "
            "across four owners, %.3f GiB local double staging",
            self.role,
            self.replica_rank,
            num_tokens,
            canonical / (1 << 30),
            self.mem_usage,
        )

    def role_buffers(self, role: str, replica_rank=None):
        return self._connection.buffers(role, replica_rank)

    def begin_forward(self, forward_batch):
        if self._failed:
            raise RuntimeError(
                "Layered KV cannot resume after an interrupted forward: "
                "KV writes may be incomplete. Restart the shared KV session."
            )
        if self._closed:
            raise RuntimeError("Layered KV pool is closed")
        self._connection.check_alive()
        mode = forward_batch.forward_mode
        if not (mode.is_decode() or mode.is_extend()):
            raise ValueError("Layered KV supports only ordinary decode and extend")
        if self._next_layer is not None:
            raise RuntimeError("Previous layered KV forward did not finish all layers")
        # Host planning is intentional in this experimental eager-only mode.
        # Snapshot the selected table rows: the scheduler may recycle its table
        # after this forward, while the transfer stream is still consuming them.
        reqs = forward_batch.req_pool_indices.detach().cpu().tolist()
        lengths = forward_batch.seq_lens_cpu
        if lengths is None:
            lengths = forward_batch.seq_lens.detach().cpu()
        lengths = lengths.tolist()
        if len(reqs) != len(lengths):
            raise ValueError("Layered KV request and sequence-length counts disagree")
        table = self._req_to_token_pool.req_to_token
        rows = [table[req, :length] for req, length in zip(reqs, lengths) if length]
        self._active_indices = (
            torch.unique(torch.cat(rows).long())
            if rows
            else torch.empty(0, dtype=torch.int64, device=self.device)
        )
        self._epoch += 1
        self._next_layer = self.start_layer
        self._prefetch(self.start_layer)

    def _prefetch(self, layer_id: int):
        from sglang.srt.mem_cache.layered_kv import native

        if layer_id >= self.start_layer + self.layer_num:
            return
        slot = layer_id % 2
        key = (self._epoch, layer_id)
        if self._resident[slot] == key:
            return
        compute = torch.cuda.current_stream(self.device)
        # This also orders the first gather after index construction and the
        # preceding iteration's authoritative writes.  Called before enqueueing
        # current-layer attention, so the next gather can overlap that attention.
        self._transfer_stream.wait_stream(compute)
        if self._slot_used[slot]:
            self._transfer_stream.wait_event(self._consumed[slot])
        with torch.cuda.stream(self._transfer_stream):
            if self.layer_transfer_counter is not None:
                self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
            for source, target in zip(
                (self.k_buffer[layer_id], self.v_buffer[layer_id]), self._stages[slot]
            ):
                native.tma_gather(source, target, self._active_indices)
            self._active_indices.record_stream(self._transfer_stream)
            self._ready[slot].record(self._transfer_stream)
        self._resident[slot] = key

    def begin_layer(self, layer, forward_batch):
        layer_id = layer.layer_id
        if layer_id == self.start_layer:
            self.begin_forward(forward_batch)
        if layer_id != self._next_layer or self._active_layer is not None:
            raise RuntimeError(
                "Layered KV requires exactly one ascending visit per layer"
            )
        if layer.is_cross_attention or layer.sliding_window_size != -1:
            raise ValueError("Layered KV supports full self-attention only")
        slot = layer_id % 2
        if self._resident[slot] != (self._epoch, layer_id):
            raise RuntimeError("Layered KV staging residency mismatch")
        torch.cuda.current_stream(self.device).wait_event(self._ready[slot])
        self._active_layer = layer_id
        self._write_indices = None
        self._prefetch(layer_id + 1)

    def _finish_layer(self, layer_id: int):
        # KVCache.end_layer is integer layer-range metadata. Keep the staging
        # lifecycle hook distinct so the inherited attribute cannot shadow it.
        from sglang.srt.mem_cache.layered_kv import native

        if self._active_layer != layer_id:
            raise RuntimeError("Layered KV layer lifetime mismatch")
        slot = layer_id % 2
        # Publish only this forward's new rows.  Writing back the whole staging
        # buffer would corrupt inactive requests and concurrent PD receives.
        if self._write_indices is not None:
            for source, target in zip(
                self._stages[slot], (self.k_buffer[layer_id], self.v_buffer[layer_id])
            ):
                native.copy_rows(
                    source, target, self._write_indices, self._write_indices
                )
        stream = torch.cuda.current_stream(self.device)
        self._consumed[slot].record(stream)
        self._slot_used[slot] = True
        self._active_layer = None
        self._next_layer = layer_id + 1
        if self._next_layer == self.start_layer + self.layer_num:
            self._next_layer = None

    @contextmanager
    def layer_scope(self, layer, forward_batch):
        try:
            self.begin_layer(layer, forward_batch)
            yield
            self._finish_layer(layer.layer_id)
        except BaseException:
            # Prefetch or authoritative writes may already be in flight, with
            # only part of the batch committed. There is no rollback protocol;
            # resetting layer counters would allow reuse of inconsistent KV.
            self._failed = True
            raise

    def _stage(self, layer_id: int):
        if self._active_layer != layer_id:
            raise RuntimeError("Layered KV read outside the active attention layer")
        return self._stages[layer_id % 2]

    def get_key_buffer(self, layer_id: int):
        return self._stage(layer_id)[0]

    def get_value_buffer(self, layer_id: int):
        return self._stage(layer_id)[1]

    def get_kv_buffer(self, layer_id: int):
        return self._stage(layer_id)

    def get_kv_buffer_shape(self):
        return self._stages[0][0].shape, self._stages[0][1].shape

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k,
        cache_v,
        k_scale=None,
        v_scale=None,
        layer_id_override=None,
        dcp_kv_mask=None,
    ):
        if dcp_kv_mask is not None or layer_id_override is not None:
            raise ValueError("Layered KV does not support DCP or layer aliases")
        loc, _, _ = unwrap_write_loc(loc_info)
        k_buf, v_buf = self._stage(layer.layer_id)
        indices = loc.long().contiguous()
        # Match the ordinary MHA pool: scales are applied only on dtype casts.
        if cache_k.dtype != self.dtype:
            if k_scale is not None:
                cache_k = cache_k / k_scale
            if v_scale is not None:
                cache_v = cache_v / v_scale
        k_buf.index_copy_(0, indices, cache_k.to(self.dtype))
        v_buf.index_copy_(0, indices, cache_v.to(self.dtype))
        self._write_indices = (
            indices
            if self._write_indices is None
            else torch.unique(torch.cat((self._write_indices, indices)))
        )

    def move_kv_cache(self, *args, **kwargs):
        raise NotImplementedError("Layered KV does not support speculative cache moves")

    def get_cpu_copy(self, *args, **kwargs):
        raise NotImplementedError("Layered KV does not support CPU KV offload")

    def load_cpu_copy(self, *args, **kwargs):
        raise NotImplementedError("Layered KV does not support CPU KV offload")

    def close(self):
        from sglang.srt.mem_cache.layered_kv import native

        global _POOL
        if self._closed:
            return
        self._closed = True
        # CUDA IPC mappings must outlive every in-flight reader and writer.
        try:
            torch.cuda.synchronize(self.device)
            # Release the native wrappers' completion-event/tensor references
            # only after GPU completion has been established. On CUDA failure
            # they stay retained until worker exit, as do the owner's buffers.
            native.drain()
        finally:
            try:
                if self._connection is not None:
                    self._connection.close()
            finally:
                if _POOL is self:
                    _POOL = None
