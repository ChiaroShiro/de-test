"""Decode and owner endpoints for independent, single-device CUDA graphs."""

import math
from dataclasses import dataclass

import torch

from sglang.kernels.ops.communication.owner_mailbox import (
    owner_mailbox_reply,
    owner_mailbox_publish_pages,
    owner_mailbox_observe,
    owner_mailbox_submit,
    owner_mailbox_submit_kv,
    owner_mailbox_wait,
)
from sglang.kernels.ops.communication.peer_kv_decode import peer_kv_decode


@dataclass(frozen=True)
class MailboxGeometry:
    layers: int
    owners: int
    max_batch: int
    context: int
    q_heads: int
    q_per_layer: bool = False

    def __post_init__(self):
        if (
            min(self.layers, self.owners, self.max_batch, self.context, self.q_heads)
            < 1
        ):
            raise ValueError("Mailbox dimensions must be positive")

    @property
    def plan_capacity(self):
        # FA2's CTA descriptors depend on the GPU SM count and the fixed
        # batch bucket; flattened physical page IDs live in a separate array.
        return max(65536, 64 * self.max_batch)

    @property
    def nbytes(self):
        return (
            self.layers * 64 * 4
            + self.plan_capacity
            + (self.query_slots + self.owners) * self.max_batch * self.q_heads * 128 * 2
            + self.max_batch * (self.context + 1) * 4
            + (self.max_batch + 1) * 4
        )

    @property
    def query_slots(self):
        return self.layers if self.q_per_layer else self.owners


def flash_plan_sizes(signature, batch, heads=None, kv_heads=None):
    """Byte bounds of FlashInfer 0.7.2 FA2 PrefillPlanInfo (int32, Q length 1)."""
    if len(signature) != 15 or signature[1] != batch:
        raise ValueError(f"Unsupported FA2 decode plan {signature}, batch={batch}")
    (
        padded,
        n,
        n_offset,
        tile,
        req,
        qo,
        kv,
        merge,
        oind,
        chunk,
        v_off,
        s_off,
        mask,
        graph,
        split,
    ) = signature
    if (
        min(signature) < 0
        or padded < 1
        or tile < 1
        or graph not in (0, 1)
        or split not in (0, 1)
    ):
        raise ValueError(f"Invalid FlashInfer FA2 signature {signature}")
    int_end = max(
        req + 4 * padded,
        qo + 4 * padded,
        kv + 4 * padded,
        oind + 4 * (batch + 1),
        chunk + 4,
    )
    if graph:
        int_end = max(int_end, n_offset + 4, mask + padded)
    float_end = 0
    if split:
        int_end = max(int_end, merge + 4 * (n + 1))
        if heads is not None and kv_heads is not None:
            group = heads // kv_heads
            partial = (padded * tile + group - 1) // group
            float_end = max(
                v_off + partial * heads * 128 * 4, s_off + partial * heads * 4
            )
    return int_end, float_end


def _graph_memops(flags, operations):
    """Append wait/write nodes to this CUDA capture. Isolated bench use only.

    Driver memops do not provide deadlines or CUDA-visible cross-process
    dependencies. This experimental path uses the four-process test
    supervisor to tear down an unresponsive run; serving uses bounded waits.
    """
    from cuda.bindings import driver as cu

    def checked(result):
        if result[0] != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA stream memory operation failed: {result[0]}")
        return result[1:]

    stream = cu.CUstream(torch.cuda.current_stream(flags.device).cuda_stream)
    commands = []
    for kind, offset, value in operations:
        command = cu.CUstreamBatchMemOpParams()
        field = command.waitValue if kind == "wait" else command.writeValue
        field.operation = (
            cu.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_WAIT_VALUE_32
            if kind == "wait"
            else cu.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_WRITE_VALUE_32
        )
        field.address = flags.data_ptr() + 4 * offset
        field.value = value
        field.flags = (
            int(cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ)
            if kind == "wait"
            else 0
        )
        commands.append(command)
    if not torch.cuda.is_current_stream_capturing():
        checked(cu.cuStreamBatchMemOp(stream, len(commands), commands, 0))
        return
    status, _, graph, dependencies, _, count = checked(
        cu.cuStreamGetCaptureInfo(stream)
    )
    if status != cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
        raise RuntimeError("Cannot attach owner mailbox nodes to an inactive capture")
    params = cu.CUDA_BATCH_MEM_OP_NODE_PARAMS()
    params.ctx = checked(cu.cuCtxGetCurrent())[0]
    params.count, params.paramArray, params.flags = len(commands), commands, 0
    (node,) = checked(cu.cuGraphAddBatchMemOpNode(graph, dependencies, count, params))
    checked(
        cu.cuStreamUpdateCaptureDependencies(
            stream,
            [node],
            None,
            1,
            int(
                cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES
            ),
        )
    )


class OwnerArena:
    """IPC allocation on a decode GPU, tagged locally in each importing process.

    Slot tables and lengths belong to the current batch. Each owner has
    one Q and one O slot; the result is consumed on the requester's ordered
    stream before that owner receives another request. KV never enters here.
    """

    def __init__(self, raw, geometry, *, benchmark_memops=False):
        self.raw = raw
        self.geometry = g = geometry
        self.benchmark_memops = benchmark_memops
        if raw.dtype != torch.uint8 or raw.ndim != 1 or raw.numel() != g.nbytes:
            raise ValueError("Incompatible owner IPC arena")
        offset = 0

        def take(shape, dtype):
            nonlocal offset
            nbytes = math.prod(shape) * dtype.itemsize
            view = raw[offset : offset + nbytes].view(dtype).view(shape)
            offset += nbytes
            return view

        self.flags = take((g.layers, 64), torch.int32)
        self.plan = take((g.plan_capacity,), torch.uint8)
        self.q = take((g.query_slots, g.max_batch, g.q_heads, 128), torch.bfloat16)
        self.o = take((g.owners, g.max_batch, g.q_heads, 128), torch.bfloat16)
        self.table = take((g.max_batch, g.context), torch.int32)
        self.lengths = take((g.max_batch,), torch.int32)
        self.indptr = take((g.max_batch + 1,), torch.int32)

    def publish_plan(self, wrapper, batch, used_slots=None):
        """Publish the exact page list, split descriptors and merge mask planned by D.

        The signature contains only host scalars. No CUDA length is read back.
        In FULL mode one signature is normally stable across replans of a
        bucket; protocol peers key graph executables by the entire signature.
        """
        if wrapper._backend != "fa2" or not wrapper.use_tensor_cores:
            raise ValueError(
                "Resident FlashInfer requires the FA2 tensor-core decode plan"
            )
        signature = tuple(int(x) for x in wrapper._plan_info)
        b = int(batch)
        if not 1 <= b <= self.geometry.max_batch:
            raise ValueError("Invalid resident batch")
        nbytes, _ = flash_plan_sizes(signature, b)
        if nbytes > self.plan.numel() or nbytes > wrapper._int_workspace_buffer.nbytes:
            raise ValueError("FA2 integer plan exceeds shared arena")
        indices = wrapper._paged_kv_indices_buf
        if used_slots is None:
            used_slots = min(b * self.geometry.context, indices.numel())
        if not 0 <= used_slots <= min(indices.numel(), b * self.geometry.context):
            raise ValueError("Physical slot stream exceeds resident arena")
        self.table.view(-1)[:used_slots].copy_(indices[:used_slots], non_blocking=True)
        self.indptr[: b + 1].copy_(
            wrapper._paged_kv_indptr_buf[: b + 1], non_blocking=True
        )
        self.lengths[:b].copy_(
            wrapper._paged_kv_last_page_len_buf[:b], non_blocking=True
        )
        self.plan[:nbytes].copy_(
            wrapper._int_workspace_buffer[:nbytes], non_blocking=True
        )
        return signature

    def publish_table(self, source, requests, lengths):
        """Pack request rows once on the D stream, before any layer ticket."""
        b = requests.numel()
        if (
            b < 1
            or b > self.geometry.max_batch
            or source.size(1) < self.geometry.context
        ):
            raise ValueError("Decode batch exceeds owner IPC geometry")
        torch.index_select(
            source[:, : self.geometry.context], 0, requests, out=self.table[:b]
        )
        self.lengths[:b].copy_(lengths)

    def pages(self, batch, page_size):
        columns = (self.geometry.context + page_size - 1) // page_size
        return self.table.view(-1)[: batch * columns].view(batch, columns)

    def publish_pages(self, source, requests, lengths, page_size):
        b = requests.numel()
        if not 1 <= b <= self.geometry.max_batch:
            raise ValueError("Decode batch exceeds resident page table capacity")
        owner_mailbox_publish_pages(
            source,
            requests,
            lengths,
            self.pages(b, page_size),
            self.lengths[:b],
            self.geometry.context,
            page_size,
        )

    def attend(self, q, layer, owner, timeout_ns, *, append=None):
        b = q.size(0)
        target = self.query_slot(layer, owner, b)
        if append is None:
            owner_mailbox_submit(q, target, self.flags[layer])
        else:
            k, v, cache_k, cache_v, indices = append
            owner_mailbox_submit_kv(
                q, target, k, v, cache_k, cache_v, indices, self.flags[layer]
            )
        return self.wait_output(layer, owner, b, timeout_ns)

    def wait_output(self, layer, owner, b, timeout_ns):
        """Consume the owner reply to an already-published fused Q/K/V request."""
        if self.benchmark_memops:
            # The owner reset request to zero before acknowledging. The next
            # GPU-generated ticket is one again. D resets done before reuse.
            _graph_memops(self.flags[layer], (("wait", 32, 1), ("write", 32, 0)))
        else:
            owner_mailbox_wait(self.flags[layer], False, timeout_ns)
        return self.o[owner, :b]

    def query_slot(self, layer, owner, batch):
        return self.q[layer if self.geometry.q_per_layer else owner, :batch]


class NativePagedDecode:
    """Identical SM100 BF16 arithmetic for requester-local and owner-resident layers.

    Keep one instance per concurrently executing stream. Its workspace and
    self-resetting completion counters must not be shared by simultaneous
    requester/owner operations on the same physical device.
    """

    def __init__(self, workspace, max_batch, q_heads, page_size, max_context, *, scale):
        from flashinfer.utils import (
            get_device_sm_count,
            get_trtllm_gen_multi_ctas_kv_counter_bytes,
        )

        if page_size not in (16, 32, 64) or min(max_batch, q_heads, max_context) <= 0:
            raise ValueError("TRTLLM decode needs genuine 16/32/64-token NHD pages")
        self.workspace = workspace
        self.page_size = page_size
        self.max_context = max_context
        self.scale = scale
        self.counter = torch.zeros(
            get_trtllm_gen_multi_ctas_kv_counter_bytes(
                max_batch, q_heads, get_device_sm_count(workspace.device)
            ),
            dtype=torch.uint8,
            device=workspace.device,
        )

    def run(self, q, cache, blocks, lengths, out=None):
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache

        planes = tuple(x.view(-1, self.page_size, x.shape[-2], 128) for x in cache)
        return trtllm_batch_decode_with_kv_cache(
            q,
            planes,
            self.workspace,
            blocks,
            lengths,
            self.max_context,
            kv_layout="NHD",
            backend="trtllm-gen",
            bmm1_scale=self.scale,
            bmm2_scale=1.0,
            out=out,
            multi_ctas_kv_counter_buffer=self.counter,
        )


class ResidentGraph:
    """One independent owner subgraph per (D rank, static batch bucket).

    Capture does not execute the waits. The host must arm exactly once for
    each real requester forward; static graph warmup is not an arm. A
    given requester always visits its owned layers in ascending order.
    """

    def __init__(
        self,
        arena,
        owner,
        batch,
        layer_kv,
        *,
        scale,
        timeout_ns,
        flashinfer=None,
        stream=None,
        bind_plan=None,
        refresh_plan=None,
        warm_stream=None,
        before_attention=None,
        after_reply=None,
    ):
        if not layer_kv:
            raise ValueError("Owner graph must have at least one remote layer")
        self.arena = arena
        self.layer_kv = layer_kv
        self.stream = (
            torch.cuda.Stream(device=arena.raw.device) if stream is None else stream
        )
        self.graph = torch.cuda.CUDAGraph()
        g = arena.geometry
        with torch.cuda.device(arena.raw.device):
            rows = table = lengths = None
            if flashinfer is None:
                rows = torch.arange(batch, dtype=torch.int32, device=arena.raw.device)
                table = torch.empty(
                    (batch, g.context), dtype=torch.int32, device=arena.raw.device
                )
                lengths = torch.empty(batch, dtype=torch.int32, device=arena.raw.device)
            self.work = (rows, table, lengths, flashinfer)
            first = min(layer_kv)
            q, out = arena.query_slot(first, owner, batch), arena.o[owner, :batch]

            def attention(q, k, v):
                if flashinfer is None:
                    peer_kv_decode(
                        q, k, v, table, rows, lengths, g.context, scale, out=out
                    )
                else:
                    # Optional fixed-page-plan baseline for the microbenchmark.
                    flashinfer.run(q, (k, v), out=out)

            # Compile all first-use functions ahead of capture. Dummy zero
            # lengths make the attention warmup independent of external input.
            # Only warm a local temporary arena, never signal a live client.
            warm_stream = self.stream if warm_stream is None else warm_stream
            with torch.cuda.stream(warm_stream):
                warm_flags = torch.zeros(64, device=arena.raw.device, dtype=torch.int32)
                warm_q = torch.zeros_like(q)
                owner_mailbox_submit(warm_q, torch.empty_like(warm_q), warm_flags)
                owner_mailbox_wait(warm_flags, True, timeout_ns)
                owner_mailbox_reply(warm_flags)
                owner_mailbox_wait(warm_flags, False, timeout_ns)
                k, v = layer_kv[first]
                if flashinfer is None:
                    lengths.zero_()
                    peer_kv_decode(warm_q, k, v, table, rows, lengths, g.context, scale)
                else:
                    flashinfer.run(warm_q, (k, v))
            warm_stream.synchronize()
            if bind_plan is not None:
                bind_plan()
            # The high-level torch.cuda.graph context synchronizes the whole
            # device before capture. That can deadlock an unrelated in-flight
            # D graph waiting for this server. Warm only this private stream.
            with torch.cuda.stream(self.stream):
                self.graph.capture_begin(capture_error_mode="thread_local")
                for layer in sorted(layer_kv):
                    if arena.benchmark_memops:
                        _graph_memops(arena.flags[layer], (("wait", 0, 1),))
                    else:
                        owner_mailbox_wait(arena.flags[layer], True, timeout_ns)
                    if layer == first and refresh_plan is not None:
                        refresh_plan()
                    if before_attention is not None:
                        before_attention(layer)
                    if layer == first and flashinfer is None:
                        table.copy_(arena.table[:batch], non_blocking=True)
                        lengths.copy_(arena.lengths[:batch], non_blocking=True)
                    attention(arena.query_slot(layer, owner, batch), *layer_kv[layer])
                    if arena.benchmark_memops:
                        _graph_memops(
                            arena.flags[layer], (("write", 0, 0), ("write", 32, 1))
                        )
                    else:
                        owner_mailbox_reply(arena.flags[layer])
                    if after_reply is not None:
                        after_reply(layer)
                self.graph.capture_end()

    @classmethod
    def from_flash_plan(
        cls,
        arena,
        owner,
        batch,
        layer_kv,
        signature,
        workspace,
        *,
        scale,
        timeout_ns,
        stream=None,
        localize_plan=False,
    ):
        """Capture the D planner's FA2 geometry with owner-local KV and peer metadata.

        The fixed page list used to initialize the JIT wrapper is consumed only
        by the local warmup. Every real layer uses D's live IPC plan. The float
        workspace must be private to a requester stream on this physical GPU.
        """
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        g = arena.geometry
        k, _ = next(iter(layer_kv.values()))
        kv_heads = k.shape[-2]
        int_bytes, float_bytes = flash_plan_sizes(signature, batch, g.q_heads, kv_heads)
        if int_bytes > arena.plan.numel() or float_bytes > workspace.nbytes:
            raise ValueError(
                f"Resident FA2 plan needs {int_bytes} int bytes and {float_bytes} float bytes"
            )
        dev = arena.raw.device
        if stream is None:
            stream = torch.cuda.Stream(device=dev)
        # Preparation can overlap another requester's in-flight graph. Never
        # synchronize a service stream that may already be waiting for Q.
        warm_stream = torch.cuda.Stream(device=dev)
        with torch.cuda.device(dev), torch.cuda.stream(warm_stream):
            warm_workspace = torch.empty(16 << 20, dtype=torch.uint8, device=dev)
            wrapper = BatchDecodeWithPagedKVCacheWrapper(
                warm_workspace, "NHD", backend="fa2", use_tensor_cores=True
            )
            arange = torch.arange(batch + 1, dtype=torch.int32)
            zeros = torch.zeros(batch, dtype=torch.int32, device=dev)
            ones = torch.ones(batch, dtype=torch.int32)
            wrapper.plan(
                arange,
                zeros,
                ones,
                g.q_heads,
                kv_heads,
                128,
                1,
                data_type=torch.bfloat16,
                q_data_type=torch.bfloat16,
                sm_scale=scale,
            )

        # One bounded working set of *metadata* can be copied once per D step
        # into this owner's HBM. All historical K/V remain exclusively owned.
        sources = (
            arena.table.view(-1)[: batch * g.context],
            arena.indptr[: batch + 1],
            arena.lengths[:batch],
            arena.plan[:int_bytes],
        )
        if localize_plan:
            metadata = torch.empty(
                sum(x.nbytes for x in sources), device=dev, dtype=torch.uint8
            )
            views, offset = [], 0
            for source in sources:
                views.append(
                    metadata[offset : offset + source.nbytes].view(source.dtype)
                )
                offset += source.nbytes
        else:
            views = sources

        def bind():
            # The bootstrap's CPU plan is retired. Captured nodes only
            # consume fixed-address arrays refreshed from the real D planner.
            wrapper._int_workspace_buffer = views[3]
            wrapper._float_workspace_buffer = workspace
            wrapper._pin_memory_int_workspace_buffer = None
            wrapper._plan_info = list(signature)
            wrapper._paged_kv_indptr_buf = views[1]
            wrapper._paged_kv_indices_buf = views[0]
            wrapper._paged_kv_last_page_len_buf = views[2]

        def refresh():
            for dest, src in zip(views, sources, strict=True):
                dest.copy_(src, non_blocking=True)

        return cls(
            arena,
            owner,
            batch,
            layer_kv,
            scale=scale,
            timeout_ns=timeout_ns,
            flashinfer=wrapper,
            stream=stream,
            bind_plan=bind,
            refresh_plan=refresh if localize_plan else None,
            warm_stream=warm_stream,
        )

    def arm(self):
        with torch.cuda.stream(self.stream):
            self.graph.replay()

    @classmethod
    def from_trt_pages(
        cls,
        arena,
        owner,
        batch,
        layer_kv,
        workspace,
        *,
        page_size,
        scale,
        timeout_ns,
        stream=None,
        benchmark_page_hints=None,
    ):
        """Use real NHD physical pages and an owner-local TRTLLM-Gen decode.

        Only the compact block IDs and true token lengths are refreshed once
        per step. No planner data, KV replicas or converted KV layouts.
        """
        if page_size not in (16, 32, 64):
            raise ValueError("Resident TRTLLM needs genuine 16/32/64-token NHD pages")
        dev = arena.raw.device
        g = arena.geometry
        k, _ = next(iter(layer_kv.values()))
        if k.size(0) % page_size or not k.is_contiguous() or k.shape[-1] != 128:
            raise ValueError("Authoritative NHD storage is not page aligned")
        with torch.cuda.device(dev):
            warm_stream = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(warm_stream):
                blocks = torch.zeros_like(arena.pages(batch, page_size))
                lens = torch.ones(batch, dtype=torch.int32, device=dev)
                warm_workspace = torch.zeros(128 << 20, dtype=torch.uint8, device=dev)
                engine = NativePagedDecode(
                    warm_workspace, batch, g.q_heads, page_size, g.context, scale=scale
                )

        class PagedTRT:
            def run(self, q, cache, out=None):
                return engine.run(q, cache, blocks, lens, out=out)

        def refresh():
            blocks.copy_(arena.pages(batch, page_size), non_blocking=True)
            lens.copy_(arena.lengths[:batch], non_blocking=True)

        def bind():
            engine.workspace = workspace

        before = after = None
        if benchmark_page_hints is not None:
            from sglang.kernels.ops.kvcache.owner_page_prefetch import (
                prefetch_owner_pages,
            )

            timing, with_value, budget, block_count, local_requester = (
                benchmark_page_hints
            )
            order = sorted(layer_kv)
            following = dict(zip(order[:-1], order[1:]))

            def hint(layer):
                prefetch_owner_pages(
                    *layer_kv[layer],
                    blocks,
                    lens,
                    page_size,
                    budget,
                    with_value=with_value,
                    blocks=block_count,
                )

            # Only warm the JIT. Zero lengths mean no real KV line is touched.
            with torch.cuda.stream(warm_stream):
                hint(order[0])
            if timing == "arrival":
                before = hint
            elif timing in ("previous", "one-ahead"):

                def after(layer):
                    if layer not in following:
                        return
                    target = following[layer]
                    if timing == "one-ahead":
                        # Only remote layers publish a service ticket. When
                        # the predecessor runs locally, use the prior remote
                        # layer's generation, about two model layers ahead.
                        trigger = target - 1
                        if trigger % g.owners == local_requester:
                            trigger -= 1
                        owner_mailbox_observe(
                            arena.flags[trigger], arena.flags[target], timeout_ns
                        )
                    hint(target)

            else:
                raise ValueError(f"Unknown owner KV hint point {timing}")

        return cls(
            arena,
            owner,
            batch,
            layer_kv,
            scale=scale,
            timeout_ns=timeout_ns,
            flashinfer=PagedTRT(),
            stream=stream,
            bind_plan=bind,
            refresh_plan=refresh,
            warm_stream=warm_stream,
            before_attention=before,
            after_reply=after,
        )
