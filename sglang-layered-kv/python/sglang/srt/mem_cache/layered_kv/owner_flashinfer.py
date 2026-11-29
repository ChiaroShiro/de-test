"""Run FlashInfer FA2 tensor-core decode on the layer's physical KV owner."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import torch


@dataclass
class _Owner:
    workspace: torch.Tensor
    stream: torch.cuda.Stream
    inputs_ready: torch.cuda.Event
    output_ready: torch.cuda.Event


class OwnerFlashInfer:
    def __init__(self, pool, workspace_buffer: torch.Tensor, *, layer_ids=None):
        self.device = workspace_buffer.device
        self.layers = {}
        owners = {}
        if layer_ids is None:
            layer_ids = range(pool.start_layer, pool.start_layer + pool.layer_num)
        for layer_id in layer_ids:
            kv = pool.owner_kv_buffers(layer_id)
            device = kv[0].device
            if device == self.device:
                continue
            if device not in owners:
                if not torch.cuda.can_device_access_peer(device, self.device):
                    raise ValueError(
                        f"KV owner {device} needs P2P access to {self.device}"
                    )
                stream = torch.cuda.Stream(device=device)
                with torch.cuda.stream(stream):
                    scratch = torch.zeros_like(workspace_buffer, device=device)
                    # A cross-device ATen copy enables owner-to-decode access
                    # in PyTorch's allocator, before any graph is captured.
                    torch.empty_like(scratch[:1], device=self.device).copy_(
                        scratch[:1], non_blocking=True
                    )
                owners[device] = _Owner(
                    scratch,
                    stream,
                    torch.cuda.Event(),
                    torch.cuda.Event(),
                )
            self.layers[layer_id] = (owners[device], kv)
        self.workspace_bytes = len(owners) * workspace_buffer.nbytes

    def forward(self, q: torch.Tensor, layer, decode_wrapper) -> torch.Tensor:
        if decode_wrapper._backend != "fa2" or not decode_wrapper.use_tensor_cores:
            raise ValueError(
                "Owner execution requires FlashInfer FA2 tensor-core decode"
            )
        owner, kv = self.layers[layer.layer_id]
        # FlashInfer 0.7.2's FA2 BatchPrefillWithPagedKVCache kernel, used by
        # tensor-core decode, selects its device and stream from this workspace.
        # The stock plan's integer scratch and page indices remain read-only
        # inputs on the decoding GPU. Shallow-copy the current plan because
        # eager planning may replace buffers and FULL graph replay updates
        # their contents in place.
        wrapper = copy(decode_wrapper)
        wrapper._float_workspace_buffer = owner.workspace
        compute = torch.cuda.current_stream(self.device)
        owner.inputs_ready.record(compute)
        owner.stream.wait_event(owner.inputs_ready)
        with torch.cuda.stream(owner.stream):
            result = wrapper.forward(
                q,
                kv,
                sm_scale=layer.scaling,
                logits_soft_cap=layer.logit_cap,
                k_scale=layer.k_scale_float,
            )
        owner.output_ready.record(owner.stream)
        compute.wait_event(owner.output_ready)
        # FlashInfer performs a non-unit V scale as a separate PyTorch op.
        # Its output is on the decoding GPU and can be scaled after the join.
        if layer.v_scale_float is not None and layer.v_scale_float != 1.0:
            result.mul_(layer.v_scale_float)
        return result
