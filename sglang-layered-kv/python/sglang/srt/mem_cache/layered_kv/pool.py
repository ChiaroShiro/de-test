"""Layer-owned CUDA IPC KV storage for single-host PD workers.

Only the broker's buffers are authoritative. Both DP replicas, and both PD
namespaces, of a layer live on its one owner GPU. Prefill and the staged
decode baseline use two temporary layers. Direct and fused decode read
the owner's HBM mapping and allocate no history staging buffers.
"""

from __future__ import annotations

import atexit
import logging
from contextlib import contextmanager

import numpy as np
import torch

from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc

logger = logging.getLogger(__name__)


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
        q_head_num: int | None = None,
        model_context_len: int | None = None,
        **kwargs,
    ):
        self._config_path = layered_kv_config
        self.role = role
        self.replica_rank = replica_rank
        self._model_identity = model_identity
        self._q_head_num = q_head_num
        self._model_context_len = model_context_len
        self.resident_worker = None
        self._req_to_token_pool = req_to_token_pool
        self._connection = None
        self._closed = False
        self._failed = False
        self._active_layer = None
        self._next_layer = None
        self._epoch = 0
        self._write_indices = None
        self._active_indices = None
        self._decode_inputs = None
        self._logged_fused_decode = False
        self._stages = []
        # All writes run on the forward stream.  The parent's optional alternate
        # store stream would invalidate the staging-slot lifetime fences.
        kwargs["enable_alt_stream"] = False
        kwargs["enable_kv_cache_copy"] = False
        super().__init__(*args, **kwargs)
        if self._stages:
            self._transfer_stream = torch.cuda.Stream(device=self.device)
            self._ready = [torch.cuda.Event() for _ in range(2)]
            self._consumed = [torch.cuda.Event() for _ in range(2)]
            self._slot_used = [False, False]
            self._resident = [None, None]
        if self.role == "prefill":
            self._published = torch.cuda.Event()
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
            q_heads=self._q_head_num,
            max_batch=self._req_to_token_pool.req_to_token.shape[0],
            context=self._req_to_token_pool.req_to_token.shape[1],
            model_context_len=self._model_context_len,
        )
        if self._connection.capacity(self.role) != self.size:
            raise ValueError("Broker and scheduler KV capacities disagree")
        self.session_id = self._connection.session_id
        config = self._connection.config
        self.resident_qwen_qkv = self.role == "decode" and config.resident_qwen_qkv
        self.prefill_leases = None
        self.direct_prefill = (
            self.role == "prefill" and config.prefill_handoff == "direct"
        )
        self.prefill_breakable_graph = self.direct_prefill and config.prefill_cuda_graph
        self.owner_decode_layers = (
            config.owner_layers(self._connection.owners, self.replica_rank)
            if self.role == "decode"
            else frozenset()
        )
        self.fused_decode_layers = (
            config.fused_layers(self._connection.owners, self.replica_rank)
            if self.role == "decode"
            else frozenset()
        )
        # The number of CTAs and size of split-KV scratch are baked into a
        # CUDA graph. Choose a shape-stable upper bound for each captured
        # batch size; the kernel reads each lane's actual length on replay.
        self._graph_length_hint = (
            min(self.size, self._req_to_token_pool.req_to_token.shape[1])
            if self.fused_decode_layers and config.decode_cuda_graph
            else None
        )
        if self.direct_prefill:
            from sglang.srt.mem_cache.layered_kv.handoff import PrefillPageLeases

            self.k_buffer, self.v_buffer = self._connection.buffers("decode_all", 0)
            self.prefill_leases = PrefillPageLeases(
                self.k_buffer[0].device,
                config.decode_tokens,
                self.page_size,
                plan_runs=config.prefill_prefix_attention == "cutlass_runs",
            )
        else:
            self.k_buffer, self.v_buffer = self._connection.buffers(self.role)
        # Pin stream, synchronization and transfer allocations to the IPC
        # import device even when the caller supplied the unindexed "cuda".
        self.device = str(self.k_buffer[0].device)
        if config.resident:
            from .resident_service import ResidentWorker

            self.resident_worker = ResidentWorker(self._connection)
        if config.needs_staging(self.role):
            shape = self.k_buffer[0].shape
            self._stages = [
                tuple(
                    torch.empty(shape, dtype=self.dtype, device=self.device)
                    for _ in range(2)
                )
                for _ in range(2)
            ]
        self._stage_forward = bool(self._stages)
        self._prefill_prefix_only = (
            self.role == "prefill" and config.prefill_prefix_only
        )
        if not self.direct_prefill:
            self._kv_buffer_descs = self._build_kv_buffer_descs()
        self._init_data_ptrs_and_strides()

    def get_contiguous_buf_infos(self):
        if self.direct_prefill:
            # The layered transport registers geometry, never a separate P
            # allocation. These are the complete, physically backed D planes.
            tensors = self.k_buffer + self.v_buffer
            return (
                [t.data_ptr() for t in tensors],
                [t.nbytes for t in tensors],
                [t.stride(0) * t.element_size() * self.page_size for t in tensors],
            )
        return super().get_contiguous_buf_infos()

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
            "across four owners, %.3f GiB local history staging",
            self.role,
            self.replica_rank,
            num_tokens,
            canonical / (1 << 30),
            self.mem_usage,
        )
        if self.role == "decode":
            logger.info(
                "Layered decode DP%d: %s, %d of %d layers remote, "
                "%d using fused peer decode",
                self.replica_rank,
                self._connection.config.decode_attention,
                sum(
                    owner != self.replica_rank + 2 for owner in self._connection.owners
                ),
                self.layer_num,
                len(self.fused_decode_layers),
            )

    def role_buffers(self, role: str, replica_rank=None):
        return self._connection.buffers(role, replica_rank)

    def layer_is_local(self, layer_id):
        compute_index = self.replica_rank + (2 if self.role == "decode" else 0)
        return self._connection.owners[layer_id] == compute_index

    def owner_kv_buffers(self, layer_id):
        return self._connection.owner_kv_buffers(layer_id)

    def check_alive(self):
        if self.resident_worker is not None:
            self.resident_worker.check_alive()
        if self._failed:
            raise RuntimeError(
                "Interrupted layered KV forward may have published partial rows; "
                "restart the shared KV session"
            )
        if self._closed:
            raise RuntimeError("Layered KV pool is closed")
        self._connection.check_alive()

    def copy_pages_to_decode(
        self, source_pages, dest_pages, dest_rank: int, num_tokens: int | None
    ):
        """Enqueue this chunk's token rows from P into D's allocated page IDs."""
        from sglang.srt.mem_cache.layered_kv import native

        if self.direct_prefill:
            raise RuntimeError("Direct prefill has no source KV pages to copy")
        self.check_alive()
        torch.cuda.current_stream(self.device).wait_event(self._published)
        if len(source_pages) != len(dest_pages):
            raise ValueError("Layered PD source/destination length mismatch")
        if num_tokens is None:
            num_tokens = len(source_pages) * self.page_size
        if num_tokens < 0 or (num_tokens + self.page_size - 1) // self.page_size != len(
            source_pages
        ):
            raise ValueError("Layered PD token count does not match the page count")
        if num_tokens == 0:
            return
        # The final chunk may occupy only a prefix of its last page. The
        # remaining decode slots have never been published by the sender.
        offsets = np.arange(self.page_size, dtype=np.int64)

        def token_rows(pages):
            rows = (pages[:, None] * self.page_size + offsets).reshape(-1)[:num_tokens]
            return torch.as_tensor(rows, dtype=torch.int64, device=self.device)

        src, dst = token_rows(source_pages), token_rows(dest_pages)
        dest_k, dest_v = self.role_buffers("decode", replica_rank=dest_rank)
        for source, target in zip(self.k_buffer + self.v_buffer, dest_k + dest_v):
            native.copy_rows(source, target, src, dst)

    def begin_forward(self, forward_batch):
        self.check_alive()
        mode = forward_batch.forward_mode
        if not (mode.is_decode() or mode.is_extend()):
            raise ValueError("Layered KV supports only ordinary decode and extend")
        if self._next_layer is not None:
            raise RuntimeError("Previous layered KV forward did not finish all layers")
        self._next_layer = self.start_layer
        if self.direct_prefill:
            self.prefill_leases.begin()
            return
        # A fresh prompt has no prior KV to fetch. FlashInfer consumes this
        # step's K/V directly in ragged prefill, or reads the just-stored
        # canonical rows in paged prefill. Chunked continuations only need
        # their existing prefix in the staging buffers.
        prefix_lens = (
            forward_batch.extend_prefix_lens_cpu
            if self._prefill_prefix_only and mode.is_extend()
            else None
        )
        self._stage_forward = bool(self._stages) and (
            prefix_lens is None or any(prefix_lens)
        )
        if not self._stage_forward:
            if mode.is_decode() and self.fused_decode_layers:
                max_len = self._graph_length_hint
                if max_len is None:
                    max_len = forward_batch.max_seq_len_host
                if max_len is None:
                    lengths = forward_batch.seq_lens_cpu
                    max_len = (
                        int(lengths.max())
                        if lengths is not None and lengths.numel()
                        else self._req_to_token_pool.req_to_token.shape[1]
                    )
                self._decode_inputs = (
                    forward_batch.req_pool_indices.contiguous(),
                    forward_batch.seq_lens.contiguous(),
                    max_len,
                )
            return
        # Host planning is confined to the full-layer staging implementation.
        # Snapshot the selected table rows: the scheduler may recycle its table
        # after this forward, while the transfer stream is still consuming them.
        reqs = forward_batch.req_pool_indices.detach().cpu().tolist()
        lengths = prefix_lens
        if lengths is None:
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
        self._active_layer = layer_id
        if self._stage_forward:
            slot = layer_id % 2
            if self._resident[slot] != (self._epoch, layer_id):
                raise RuntimeError("Layered KV staging residency mismatch")
            torch.cuda.current_stream(self.device).wait_event(self._ready[slot])
            self._write_indices = None
            self._prefetch(layer_id + 1)
        elif self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)

    def _finish_layer(self, layer_id: int):
        # KVCache.end_layer is integer layer-range metadata. Keep the staging
        # lifecycle hook distinct so the inherited attribute cannot shadow it.
        if self._active_layer != layer_id:
            raise RuntimeError("Layered KV layer lifetime mismatch")
        if self._stage_forward:
            from sglang.srt.mem_cache.layered_kv import native

            slot = layer_id % 2
            # Write back only this forward's rows. Other requests may be
            # receiving unrelated pages into the same layer at the same time.
            if self._write_indices is not None:
                for source, target in zip(
                    self._stages[slot],
                    (self.k_buffer[layer_id], self.v_buffer[layer_id]),
                ):
                    native.copy_rows(
                        source, target, self._write_indices, self._write_indices
                    )
            self._consumed[slot].record(torch.cuda.current_stream(self.device))
            self._slot_used[slot] = True
        self._active_layer = None
        self._next_layer = layer_id + 1
        if self._next_layer == self.start_layer + self.layer_num:
            self._next_layer = None
            self._decode_inputs = None
            if self.role == "prefill":
                self._published.record(torch.cuda.current_stream(self.device))
                if self.direct_prefill:
                    self.prefill_leases.finish()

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
            if self.direct_prefill:
                self.prefill_leases.finish(failed=True)
            raise

    def get_kv_buffer(self, layer_id: int):
        if self._active_layer != layer_id:
            raise RuntimeError("Layered KV read outside the active attention layer")
        if self._stage_forward:
            return self._stages[layer_id % 2]
        return self.k_buffer[layer_id], self.v_buffer[layer_id]

    def get_key_buffer(self, layer_id: int):
        return self.get_kv_buffer(layer_id)[0]

    def get_value_buffer(self, layer_id: int):
        return self.get_kv_buffer(layer_id)[1]

    def get_kv_buffer_shape(self):
        return self.k_buffer[0].shape, self.v_buffer[0].shape

    def forward_fused_decode(self, q, layer):
        from sglang.kernels.ops.communication.peer_kv_decode import peer_kv_decode

        k_buf, v_buf = self.get_kv_buffer(layer.layer_id)
        req_indices, seq_lens, max_len = self._decode_inputs
        out = peer_kv_decode(
            q,
            k_buf,
            v_buf,
            self._req_to_token_pool.req_to_token,
            req_indices,
            seq_lens,
            max_len,
            layer.scaling,
            logits_soft_cap=layer.logit_cap,
            k_scale=1.0 if layer.k_scale_float is None else layer.k_scale_float,
            v_scale=1.0 if layer.v_scale_float is None else layer.v_scale_float,
        )
        if not self._logged_fused_decode:
            logger.info(
                "Layered decode DP%d launched fused peer attention on layer %d (owner GPU %d)",
                self.replica_rank,
                layer.layer_id,
                self._connection.config.devices[
                    self._connection.owners[layer.layer_id]
                ],
            )
            self._logged_fused_decode = True
        return out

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
        k_buf, v_buf = self.get_kv_buffer(layer.layer_id)
        if self.direct_prefill:
            from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_impl

            if cache_k.dtype != self.dtype:
                cache_k = (cache_k if k_scale is None else cache_k / k_scale).to(
                    self.dtype
                )
                cache_v = (cache_v if v_scale is None else cache_v / v_scale).to(
                    self.dtype
                )
            _set_kv_buffer_impl(
                cache_k,
                cache_v,
                k_buf,
                v_buf,
                self.prefill_leases.write_slots[: cache_k.shape[0]],
                row_dim=self.row_dim,
                store_dtype=self.store_dtype,
                device_module=self.device_module,
                size_limit=k_buf.shape[0],
                alt_stream=None,
                v_row_dim=self.v_row_dim,
                require_skip_zero=True,
            )
            return
        if not self._stage_forward:
            # The ordinary NHD store writes the new token directly to owner
            # HBM. Launching the reader on this stream orders the RAW dependency.
            return super().set_kv_buffer(
                layer, loc_info, cache_k, cache_v, k_scale, v_scale
            )
        loc, _, _ = unwrap_write_loc(loc_info)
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
            if self.resident_worker is not None:
                self.resident_worker.close()
            if self._connection is not None:
                self._connection.close()
