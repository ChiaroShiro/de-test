"""Use SM100 ragged FMHA directly on consecutive physical prefix rows."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


class PrefixRunAttention:
    def __init__(self, pool, workspace, num_query_heads):
        from flashinfer import BatchPrefillWithRaggedKVCacheWrapper

        self.pool = pool
        self.workspace = workspace
        self.wrapper_type = BatchPrefillWithRaggedKVCacheWrapper
        self.num_query_heads = num_query_heads
        self.wrappers = []
        self.shapes = []
        self.runs = ()
        self.prefix_batches = 0
        self.routed_batches = 0
        self.executed_layers = 0

    def prepare(self, batch):
        self.runs = self.pool.prefill_leases.current_runs
        if not batch.rids or not any(batch.extend_prefix_lens_cpu):
            return
        self.prefix_batches += 1
        if self.runs:
            self.routed_batches += 1
            query_length = batch.extend_seq_lens_cpu[0]
            for index, (_, length) in enumerate(self.runs):
                if index == len(self.wrappers):
                    self.wrappers.append(
                        self.wrapper_type(self.workspace, "NHD", backend="cutlass")
                    )
                    self.shapes.append(None)
                shape = (query_length, length)
                if self.shapes[index] != shape:
                    qo = torch.tensor(
                        [0, query_length],
                        device=self.workspace.device,
                        dtype=torch.int32,
                    )
                    kv = torch.tensor(
                        [0, length], device=self.workspace.device, dtype=torch.int32
                    )
                    self.wrappers[index].plan(
                        qo,
                        kv,
                        self.num_query_heads,
                        self.pool.head_num,
                        self.pool.head_dim,
                        q_data_type=self.pool.dtype,
                        kv_data_type=self.pool.dtype,
                        causal=False,
                    )
                    self.shapes[index] = shape
        if self.prefix_batches & (self.prefix_batches - 1) == 0:
            logger.info(
                "Direct prefill DP%d prefix routing: %d/%d prefix batches use consecutive KV runs",
                self.pool.replica_rank,
                self.routed_batches,
                self.prefix_batches,
            )

    def forward(self, q, kv, layer, merge):
        if (
            not self.runs
            or self.pool.layer_is_local(layer.layer_id)
            or layer.logit_cap
            or layer.scaling != self.pool.head_dim**-0.5
            or (
                layer.k_scale_float not in (None, 1.0)
                or layer.v_scale_float not in (None, 1.0)
            )
        ):
            return None
        k, v = kv
        state = None
        for index, (start, length) in enumerate(self.runs):
            # Both are contiguous views of the final IPC-backed layer. Only
            # query×head outputs and log-sum-exp are materialized locally.
            part = self.wrappers[index].run(
                q,
                k.narrow(0, start, length),
                v.narrow(0, start, length),
                return_lse=True,
            )
            state = part if state is None else merge(*state, *part)
        self.executed_layers += 1
        if self.executed_layers == 1:
            logger.info(
                "Direct prefill DP%d launched CUTLASS prefix attention on layer %d using %d physical runs",
                self.pool.replica_rank,
                layer.layer_id,
                len(self.runs),
            )
        return state
