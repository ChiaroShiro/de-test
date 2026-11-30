"""Same-host PD handoff inside the shared layer-owned KV allocation.

Only indices and CPU auxiliary rows cross the control socket. Device addresses
are always taken from this process's CUDA IPC mappings, never from a peer's
virtual address space. P and D have separate allocator namespaces; copying at
handoff preserves SGLang's existing prefix-cache and request-release semantics.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
import time
import uuid

import numpy as np
import requests
import torch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import (
    ABORT_TAG,
    AbortNotification,
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.utils import AuxDataCodec
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _Destination:
    endpoint: str
    dst_port: int
    indices: np.ndarray
    aux_index: int
    replica_rank: int
    is_dummy: bool = False


class LayeredKVManager(CommonKVManager):
    supports_deferred_decode_kv_release = True
    requires_abort_ack_before_release = True
    kv_status_msg_tag = b"LAYERED_STATUS"
    kv_status_msg_carries_reason = True
    reports_transfer_latency = True

    def __init__(
        self, args, disaggregation_mode, server_args, is_mla_backend=False, *, pool
    ):
        if not getattr(pool, "layered_kv_enabled", False) or (
            pool.role != disaggregation_mode.value
            or pool.replica_rank != args.system_dp_rank
        ):
            raise ValueError(
                "The layered transfer backend requires this PD replica's layer-owned pool"
            )
        self.pool = pool
        if is_mla_backend or args.state_types or args.num_draft_entries:
            raise ValueError("Layered PD supports full-attention MHA/GQA KV only")
        if envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL.get() == "INTRA_NODE_NVLINK":
            raise ValueError("Layered PD requires CPU auxiliary metadata buffers")
        if not envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.get():
            raise ValueError("Layered PD requires deferred decode KV release")
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        if (
            self.attn_tp_size != 1
            or self.attn_cp_size != 1
            or self.pp_size != 1
            or self.system_dp_size != 2
            or self.defer_decode_allocation
        ):
            raise ValueError(
                "Layered PD requires TP1, CP1, PP1, DP2 and early allocation"
            )

        # An abort may race the synchronous CUDA copy on the scheduler thread.
        # Decode must wait for our drain ACK before recycling its destinations.
        self.enable_deferred_decode_kv_release = True
        self._session = uuid.uuid4().hex
        self._transfer_lock = threading.RLock()
        self._decode_destinations = {}
        self._received_aux = set()
        if self.pool.direct_prefill:
            self.pool.prefill_leases.on_writes_submitted = self._direct_writes_submitted
        self._stopped = False
        self._thread = threading.Thread(target=self._control_loop, daemon=True)
        self._thread.start()
        if disaggregation_mode == DisaggregationMode.DECODE:
            self._heartbeat_thread = self._start_heartbeat_checker_thread()

    def _registration(self):
        return {
            "session": self._session,
            "pool": self.pool.session_id,
            "rank": self.attn_tp_rank,
            "replica": self.pool.replica_rank,
            "tp": self.attn_tp_size,
            "page_size": self.kv_args.page_size,
            "dtype": self.kv_args.kv_cache_dtype_str,
            "items": self.kv_args.kv_item_lens,
            "layers": self.kv_args.kv_layer_ids,
            "aux_items": self.kv_args.aux_item_lens,
            "aux_lengths": self.kv_args.aux_data_lens,
        }

    def build_receiver_registration_message(self):
        return [b"LAYERED_REGISTER", json.dumps(self._registration()).encode()]

    def build_receiver_metadata_message(
        self,
        *,
        bootstrap_room,
        required_dst_info_num,
        kv_indices,
        aux_index,
        state_indices,
        decode_prefix_len,
        is_dummy,
        device_kv_indices=None,
    ):
        if is_dummy or required_dst_info_num != 1 or state_indices:
            raise ValueError("Layered PD requires one TP1 destination")
        if device_kv_indices is not None:
            raise ValueError("Layered PD does not support host/offload destinations")
        self._validate_aux_index(aux_index)
        indices = self._validate_pages(kv_indices, "decode")
        with self._transfer_lock:
            self._decode_destinations[bootstrap_room] = aux_index
            self._received_aux.discard(bootstrap_room)
        metadata = {
            "room": int(bootstrap_room),
            "session": self._session,
            "ip": self.local_ip,
            "port": self.rank_port,
            "aux": int(aux_index),
            "prefix": int(decode_prefix_len or 0),
        }
        return [
            b"LAYERED_DESTINATION",
            json.dumps(metadata).encode(),
            indices.astype("<i8", copy=False).tobytes(),
        ]

    def _validate_aux_index(self, index, lengths=None):
        if (
            index is None
            or index < 0
            or any(
                (index + 1) * item > length
                for item, length in zip(
                    self.kv_args.aux_item_lens,
                    self.kv_args.aux_data_lens if lengths is None else lengths,
                )
            )
        ):
            raise ValueError("Layered PD auxiliary index is out of bounds")

    def _validate_pages(self, indices, role):
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise ValueError(
                "Layered PD indices must be a one-dimensional integer array"
            )
        k_buffers, _ = self.pool.role_buffers(role)
        capacity = k_buffers[0].shape[0]
        page_size = self.kv_args.page_size
        if indices.size and (
            int(indices.min()) < 1 or (int(indices.max()) + 1) * page_size > capacity
        ):
            raise ValueError(f"Layered PD {role} page index is out of bounds")
        return indices.astype(np.int64, copy=False)

    def _control_loop(self):
        recv = self._make_worker_recv(self.server_socket)
        while not self._stopped:
            msg = recv()
            if msg is None:
                continue
            try:
                with self._transfer_lock:
                    if self.disaggregation_mode == DisaggregationMode.PREFILL:
                        self._prefill_control(msg)
                    else:
                        self._decode_control(msg)
            except Exception:
                # Never let a malformed message silently kill the control thread.
                # The request times out; no success is published for bad data.
                logger.exception("Rejected layered PD control message")

    def _prefill_control(self, msg):
        notification = AbortNotification.from_zmq(msg) if msg[0] == ABORT_TAG else None
        if notification is not None:
            if self.pool.direct_prefill:
                self.pool.prefill_leases.cancel(notification.room)
            self.update_status(notification.room, KVPoll.Failed)
            target = notification.deferred_ack_target()
            if target is not None:
                self.register_deferred_ack_target(notification.room, target)
                self._maybe_ack_drained_abort(notification.room)
            return
        if msg[0] == b"LAYERED_REGISTER":
            remote = json.loads(msg[1])
            local = self._registration()
            for field in (
                "pool",
                "rank",
                "tp",
                "page_size",
                "dtype",
                "items",
                "layers",
                "aux_items",
            ):
                if remote[field] != local[field]:
                    raise ValueError(f"Layered PD registration mismatch: {field}")
            if len(remote["aux_lengths"]) != len(local["aux_items"]):
                raise ValueError("Layered PD auxiliary buffer count mismatch")
            if type(remote["replica"]) is not int or remote["replica"] not in (0, 1):
                raise ValueError("Layered PD requires a decode DP replica in [0, 1]")
            self.decode_kv_args_table[remote["session"]] = remote
            return
        if msg[0] != b"LAYERED_DESTINATION" or len(msg) != 3:
            raise ValueError("Unknown layered prefill message")
        metadata = json.loads(msg[1])
        session = metadata["session"]
        if session not in self.decode_kv_args_table:
            raise ValueError("Layered PD destination arrived before valid registration")
        room = int(metadata["room"])
        if self.request_status.get(room) == KVPoll.Failed:
            return
        indices = self._validate_pages(np.frombuffer(msg[2], dtype="<i8"), "decode")
        if np.unique(indices).size != indices.size:
            raise ValueError("Layered PD destination pages must be unique")
        self._validate_aux_index(
            metadata["aux"], self.decode_kv_args_table[session]["aux_lengths"]
        )
        self.transfer_infos[room] = {
            session: _Destination(
                endpoint=metadata["ip"],
                dst_port=int(metadata["port"]),
                indices=indices,
                aux_index=int(metadata["aux"]),
                replica_rank=self.decode_kv_args_table[session]["replica"],
            )
        }
        self.req_to_decode_prefix_len[room] = int(metadata["prefix"])
        self.update_status(room, KVPoll.WaitingForInput)

    def _maybe_ack_drained_abort(self, room):
        if self.pool.direct_prefill and self._deferred_ack_targets.get(room):
            if not self.pool.prefill_leases.drained(room):
                return
        super()._maybe_ack_drained_abort(room)

    def _direct_writes_submitted(self, room):
        # Callback runs after the forward has recorded the owner-write event,
        # and outside the lease lock. The control thread uses the same lock order.
        with self._transfer_lock:
            self._maybe_ack_drained_abort(room)

    def _decode_control(self, msg):
        if self.handle_abort_ack_message(msg):
            return
        if msg[0] == b"LAYERED_AUX":
            room, aux_index = int(msg[1]), int(msg[2])
            if (
                self.request_status.get(room) != KVPoll.WaitingForInput
                or self._decode_destinations.get(room) != aux_index
            ):
                return
            self._validate_aux_index(aux_index)
            if len(msg) != 3 + len(self.kv_args.aux_item_lens):
                raise ValueError("Layered auxiliary buffer count mismatch")
            # Validate every row before modifying any buffer, including the room
            # marker used by the scheduler's metadata gate.
            if any(
                len(row) != size
                for row, size in zip(msg[3:], self.kv_args.aux_item_lens)
            ):
                raise ValueError("Layered auxiliary row size mismatch")
            for index, row in enumerate(msg[3:]):
                AuxDataCodec.deserialize_data_to_buffer(
                    self.kv_args, index, aux_index, row
                )
            self._received_aux.add(room)
            return
        parsed = self.parse_kv_status_message(msg)
        if parsed is not None:
            room, status, rank, reason = parsed
            if status == KVPoll.Success and room not in self._received_aux:
                # Metadata describes the first token and is part of the
                # handoff. An invalid/missing AUX frame cannot authorize decode.
                status = KVPoll.Failed
                reason = (
                    "Layered PD transfer completed without valid auxiliary metadata"
                )
            self.apply_prefill_status(
                bootstrap_room=room,
                status=status,
                prefill_rank=rank,
                failure_reason=reason,
            )

    def add_transfer_request(
        self,
        bootstrap_room,
        kv_indices,
        index_slice,
        is_last_chunk,
        aux_index=None,
        state_indices=None,
        num_kv_tokens=None,
        *,
        wait_event=None,
        indices_event=None,
        trace_ctx=None,
    ):
        # Synchronous handoff deliberately keeps source slots alive until the
        # GPU work finishes. The decode layer-prefetch pipeline is independent.
        with self._transfer_lock:
            if self.request_status.get(bootstrap_room) != KVPoll.WaitingForInput:
                return
            stream = torch.cuda.current_stream(self.pool.device)
            try:
                if wait_event is not None:
                    stream.wait_event(wait_event)
                if indices_event is not None:
                    indices_event.synchronize()
                if isinstance(kv_indices, torch.Tensor):
                    kv_indices = kv_indices.cpu().numpy()
                if state_indices:
                    raise ValueError(
                        "Layered PD does not transfer auxiliary model state"
                    )
                destinations = self.transfer_infos.get(bootstrap_room, {})
                if len(destinations) != 1:
                    raise ValueError("Layered PD requires exactly one destination")
                destination = next(iter(destinations.values()))
                if self.pool.direct_prefill:
                    if is_last_chunk:
                        self.pool.prefill_leases.complete(bootstrap_room)
                else:
                    source_pages = self._validate_pages(kv_indices, "prefill")
                    dest_pages = destination.indices[index_slice]
                    self.pool.copy_pages_to_decode(
                        source_pages,
                        dest_pages,
                        destination.replica_rank,
                        num_kv_tokens,
                    )
                    stream.synchronize()
                if is_last_chunk:
                    self._validate_aux_index(aux_index)
                    address = NetworkAddress(destination.endpoint, destination.dst_port)
                    rows = [
                        AuxDataCodec.serialize_data_from_buffer(
                            ptr + aux_index * size, size
                        )
                        for ptr, size in zip(
                            self.kv_args.aux_data_ptrs, self.kv_args.aux_item_lens
                        )
                    ]
                    self._send_multipart_locked(
                        address.to_tcp(),
                        [
                            b"LAYERED_AUX",
                            str(bootstrap_room).encode(),
                            str(destination.aux_index).encode(),
                            *rows,
                        ],
                        is_ipv6=address.is_ipv6,
                    )
                    self.conclude_transfer(
                        bootstrap_room=bootstrap_room, status=KVPoll.Success
                    )
            except Exception as exc:
                try:
                    stream.synchronize()
                except Exception:
                    # A failed GPU context cannot prove that peer writes drained.
                    self.poison_deferred_ack_room(bootstrap_room)
                self.conclude_failure(
                    bootstrap_room=bootstrap_room, failure_reason=str(exc)
                )


class LayeredKVSender(CommonKVSender):
    def publish_direct(self):
        if self.conclude_state not in (KVPoll.Success, KVPoll.Failed):
            self.kv_mgr.add_transfer_request(
                self.bootstrap_room, None, None, True, aux_index=self.aux_index
            )

    def reserve_destination(self, rid, length):
        mgr = self.kv_mgr
        with mgr._transfer_lock:
            # An abort may have won the race after the scheduler polled. In
            # that case only a padding plan may be used, never these pages.
            if mgr.request_status.get(self.bootstrap_room) != KVPoll.WaitingForInput:
                mgr.pool.prefill_leases.register_fake(rid, self.bootstrap_room, length)
                return
            (destination,) = mgr.transfer_infos[self.bootstrap_room].values()
            mgr.pool.prefill_leases.register(
                rid,
                self.bootstrap_room,
                destination.replica_rank,
                destination.indices,
                length,
            )

    def clear(self):
        mgr = self.kv_mgr
        if not mgr.pool.direct_prefill:
            return super().clear()
        with mgr._transfer_lock:
            if getattr(self, "direct_prefill_rid", None) is not None:
                mgr.pool.prefill_leases.release(self.direct_prefill_rid)
            super().clear()

    def __init__(
        self,
        mgr,
        bootstrap_addr,
        bootstrap_room,
        req_has_disagg_prefill_dp_rank=False,
    ):
        # Common's fallback registration identifies attention-DP ranks. This
        # mode uses two independent system-DP replicas, each with attention TP1.
        self.uses_final_decode_pages = mgr.pool.direct_prefill
        super().__init__(
            mgr, bootstrap_addr, bootstrap_room, req_has_disagg_prefill_dp_rank=True
        )
        if req_has_disagg_prefill_dp_rank:
            return
        if (
            get_parallel().load_balance_method != "follow_bootstrap_room"
            or envs.SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK.get()
        ):
            self._register_prefill_dp_rank()
        elif self.kv_mgr.pool.replica_rank != bootstrap_room % 2:
            self.kv_mgr.record_failure(
                bootstrap_room,
                "Layered prefill replica conflicts with follow_bootstrap_room routing",
            )
            self.kv_mgr.update_status(bootstrap_room, KVPoll.Failed)
        self.init_time = time.time()

    def _register_prefill_dp_rank(self):
        try:
            response = requests.post(
                f"http://{self.bootstrap_server_url}/register_dp_rank",
                json={
                    "bootstrap_room": self.bootstrap_room,
                    "dp_rank": self.kv_mgr.pool.replica_rank,
                },
                timeout=5,
            )
            response.raise_for_status()
        except Exception as exc:
            self.kv_mgr.record_failure(self.bootstrap_room, str(exc))
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)


class LayeredKVReceiver(CommonKVReceiver):
    def clear(self):
        with self.kv_mgr._transfer_lock:
            super().clear()
            self.kv_mgr._decode_destinations.pop(self.bootstrap_room, None)
            self.kv_mgr._received_aux.discard(self.bootstrap_room)


LayeredKVBootstrapServer = CommonKVBootstrapServer
