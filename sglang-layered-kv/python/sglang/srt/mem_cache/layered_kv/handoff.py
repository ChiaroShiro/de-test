"""Lease final decode slots to prefill until every submitted write has drained."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(eq=False)
class _Lease:
    rid: str
    room: int
    slots: torch.Tensor | None
    length: int
    cancelled: bool = False
    ready: torch.cuda.Event | None = None
    last_write: torch.cuda.Event | None = None
    written_until: int = 0
    planned_end: int = 0
    runs: tuple = ()

    def runs_covering(self, prefix):
        selected = []
        remaining = prefix
        for start, length in self.runs:
            take = min(remaining, length)
            selected.append((start, take))
            remaining -= take
            if remaining == 0:
                return tuple(selected)
        return ()


class PrefillPageLeases:
    def __init__(self, device, decode_tokens, page_size, plan_runs=False):
        self.device = torch.device(device)
        self.rows_per_rank = decode_tokens + page_size
        self.page_size = page_size
        self.plan_runs = plan_runs
        self.current_runs = ()
        self.lock = threading.RLock()
        self.by_rid = {}
        self.by_room = {}
        self.active = ()
        self.failed = False
        self.write_slots = None
        self._planned = None
        self._capture_dummy = False
        self.on_writes_submitted = None

    def register(self, rid, room, rank, pages, length):
        with self.lock:
            if self.failed or rid in self.by_rid or room in self.by_room:
                raise RuntimeError("Duplicate or failed direct prefill page lease")
            if (
                rank not in (0, 1)
                or length <= 0
                or len(pages) != (length + self.page_size - 1) // self.page_size
            ):
                raise ValueError("Decode reservation does not cover the prompt")
            if np.any(pages < 1) or np.any(
                (pages + 1) * self.page_size > self.rows_per_rank
            ):
                raise ValueError(
                    "Decode reservation contains a padding or out-of-range page"
                )
            offsets = np.arange(self.page_size, dtype=np.int64)
            slots = (pages[:, None] * self.page_size + offsets).reshape(-1)[:length]
            slots += rank * self.rows_per_rank
            slots = torch.as_tensor(slots, dtype=torch.int64, device=self.device)
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.device))
            lease = _Lease(rid, room, slots, length, ready=ready)
            if self.plan_runs:
                # Retain at most four physical runs. If later pages fragment,
                # an earlier, still-contiguous prefix remains eligible.
                breaks = np.flatnonzero(np.diff(pages) != 1) + 1
                starts = np.r_[0, breaks][:4]
                stops = np.r_[breaks, len(pages)][:4]
                lease.runs = tuple(
                    (
                        int(pages[start]) * self.page_size + rank * self.rows_per_rank,
                        min(int(stop) * self.page_size, length)
                        - int(start) * self.page_size,
                    )
                    for start, stop in zip(starts, stops)
                )
            self.by_rid[rid] = self.by_room[room] = lease

    def plan(self, batch, use_ragged):
        prefixes = batch.extend_prefix_lens_cpu
        extents = batch.extend_seq_lens_cpu
        if prefixes is None or extents is None:
            raise RuntimeError("Direct prefill requires host extend lengths")
        rids = batch.rids
        self._capture_dummy = not rids
        self.current_runs = ()
        # SGLang's synthetic graph warmup has no request or D reservation.
        # Its padding slot is never allocated to a real request.
        if not rids:
            self._planned = ()
            self.write_slots = torch.zeros(
                sum(extents), device=self.device, dtype=torch.int64
            )
            return torch.zeros(
                sum(prefixes) if use_ragged else sum(extents) + sum(prefixes),
                device=self.device,
                dtype=torch.int32,
            )
        if len(rids) != len(prefixes) or len(rids) != len(extents):
            raise ValueError("Direct prefill batch metadata counts disagree")
        reads, writes, leases = [], [], []
        stream = torch.cuda.current_stream(self.device)
        with self.lock:
            if self.failed or self.active or self._planned:
                raise RuntimeError("Cannot plan on a failed or running direct prefill")
            for rid, prefix, extent in zip(rids, prefixes, extents):
                lease = self.by_rid.get(rid)
                if lease is None:
                    raise RuntimeError(
                        f"No decode destination was published for request {rid}"
                    )
                end = prefix + extent
                if not (0 <= prefix <= end <= lease.length):
                    raise ValueError("Prefill chunk exceeds its decode reservation")
                if lease.ready is not None:
                    stream.wait_event(lease.ready)
                if lease.slots is None or lease.cancelled:
                    # An aborted request already scheduled may finish on the
                    # padding slot; it can never touch a recycled destination.
                    slots = torch.zeros(end, device=self.device, dtype=torch.int64)
                else:
                    if prefix > lease.written_until:
                        raise ValueError(
                            "Direct prefill would read an unwritten prefix"
                        )
                    slots = lease.slots
                    lease.planned_end = end
                    leases.append(lease)
                    if (
                        len(rids) == 1
                        and use_ragged
                        and lease.runs
                        and prefix >= 2048
                        and extent >= 2048
                    ):
                        self.current_runs = lease.runs_covering(prefix)
                reads.append(slots[: (prefix if use_ragged else end)])
                writes.append(slots[prefix:end])
            self._planned = tuple(leases)
            self.write_slots = writes[0] if len(writes) == 1 else torch.cat(writes)
            packed = reads[0] if len(reads) == 1 else torch.cat(reads)
            return packed.int()

    def register_fake(self, rid, room, length):
        # Fake bootstrap rooms are reused by warmup. They authorize no D
        # memory, so only the request id is a key.
        with self.lock:
            if rid in self.by_rid:
                raise RuntimeError("Duplicate direct prefill request ID")
            self.by_rid[rid] = _Lease(rid, room, None, length)

    def begin(self):
        with self.lock:
            if self.failed or self._planned is None or self.active:
                raise RuntimeError("Missing or stale direct prefill plan")
            # A cancel after planning cannot ACK while _planned or active
            # names this lease. This in-flight forward may safely drain.
            self.active, self._planned = self._planned, None
            if self._capture_dummy:
                # BREAKABLE runs the same warmup metadata twice and captures
                # it once. It is safe to reuse only this all-padding plan.
                self._planned = ()

    def finish(self, failed=False):
        cancelled = []
        with self.lock:
            try:
                if self.active:
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(self.device))
                    for lease in self.active:
                        lease.last_write = event
                        lease.written_until = max(
                            lease.written_until, lease.planned_end
                        )
                        if lease.cancelled:
                            cancelled.append(lease.room)
            except BaseException:
                self.failed = True
                raise
            finally:
                self.active = ()
            if failed:
                self.failed = True
        if self.on_writes_submitted is not None and not failed:
            for room in cancelled:
                self.on_writes_submitted(room)

    def cancel(self, room):
        with self.lock:
            lease = self.by_room.get(room)
            if lease is not None:
                lease.cancelled = True

    def drained(self, room):
        with self.lock:
            lease = self.by_room.get(room)
            if self.failed:
                return False
            if lease is None:
                return True
            if any(lease is other for other in self.active) or (
                self._planned and any(lease is other for other in self._planned)
            ):
                return False
            if lease.last_write is not None:
                lease.last_write.synchronize()
            return True

    def complete(self, room):
        with self.lock:
            lease = self.by_room.get(room)
            if (
                self.failed
                or lease is None
                or lease.cancelled
                or lease.last_write is None
                or lease.written_until != lease.length
            ):
                raise RuntimeError(
                    "Direct prefill completed without a valid published write"
                )
            lease.last_write.synchronize()

    def release(self, rid):
        with self.lock:
            lease = self.by_rid.get(rid)
            if lease is not None:
                if lease.slots is not None:
                    if not self.drained(lease.room):
                        raise RuntimeError("Releasing an active direct prefill lease")
                    self.by_room.pop(lease.room, None)
                self.by_rid.pop(rid, None)
