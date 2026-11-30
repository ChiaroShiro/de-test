"""The layered receiver may commit a transfer only after all AUX rows arrive."""

import ctypes
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.layered.conn import LayeredKVManager
from sglang.srt.mem_cache.layered_kv.handoff import PrefillPageLeases
from sglang.srt.mem_cache.layered_kv.pool import LayeredKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestLayeredPDMetadata(CustomTestCase):
    def test_only_requesters_sharing_fa2_plans_require_tensor_cores(self):
        from sglang.srt.mem_cache.layered_kv.resident_service import ResidentWorker

        worker = ResidentWorker.__new__(ResidentWorker)
        worker.arena, worker.page_size = None, 1
        worker.validate_decode_backend("fa2", False)
        worker.arena, worker.page_size = object(), 16
        worker.validate_decode_backend("fa2", False)
        worker.page_size = 1
        worker.validate_decode_backend("fa2", True)
        for backend, cores in (("fa2", False), ("fa3", True)):
            with self.subTest(backend=backend, cores=cores), self.assertRaisesRegex(
                ValueError, "FA2 tensor-core plan"
            ):
                worker.validate_decode_backend(backend, cores)

    def test_unavailable_store_rejects_canonical_padding_before_any_write(self):
        from sglang.srt.mem_cache import memory_pool

        pool = LayeredKVPool.__new__(LayeredKVPool)
        pool.direct_prefill = True
        pool._stage_forward = False
        pool._active_layer = 0
        pool.dtype = pool.store_dtype = torch.bfloat16
        pool.row_dim = pool.v_row_dim = 16
        pool.kv_cache_layout = "nhd"
        pool.size, pool.page_size = 11, 1
        pool.device_module, pool.alt_stream = torch, None
        pool.k_buffer = [torch.full((12, 1, 16), 7, dtype=pool.dtype)]
        pool.v_buffer = [torch.full_like(pool.k_buffer[0], -7)]
        indices = torch.tensor([0, 3])
        pool.prefill_leases = SimpleNamespace(write_slots=indices)
        k = torch.ones(2, 1, 16, dtype=pool.dtype)
        before = pool.k_buffer[0].clone(), pool.v_buffer[0].clone()
        with patch.object(memory_pool, "_is_cuda", True), patch.object(
            memory_pool, "can_use_store_cache", return_value=False
        ):
            with self.assertRaisesRegex(RuntimeError, "preserve reserved slot zero"):
                pool.set_kv_buffer(SimpleNamespace(layer_id=0), indices, k, -k)
            with self.assertRaisesRegex(RuntimeError, "preserve reserved slot zero"):
                pool._store_kv_layer(0, indices, k, -k)
        self.assertTrue(torch.equal(pool.k_buffer[0], before[0]))
        self.assertTrue(torch.equal(pool.v_buffer[0], before[1]))

    def test_prefix_runs_preserve_page_order_and_fall_back_when_fragmented(self):
        page = 16
        leases = PrefillPageLeases(
            "cpu", decode_tokens=8192, page_size=page, plan_runs=True
        )
        batch = SimpleNamespace(
            rids=["a"], extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[2048]
        )
        with patch.object(torch.cuda, "Event", MagicMock), patch.object(
            torch.cuda, "current_stream", return_value=MagicMock()
        ):
            pages = np.r_[128:192, 32:96, 256:384]
            leases.register("a", 1, 1, pages, 4096)
            leases.plan(batch, True)
            leases.begin()
            leases.finish()
            batch.extend_prefix_lens_cpu = [2048]
            packed = leases.plan(batch, True)
            offset = 8192 + page
            self.assertEqual(
                leases.current_runs,
                ((offset + 128 * page, 1024), (offset + 32 * page, 1024)),
            )
            rows = torch.cat(
                [torch.arange(start, start + n) for start, n in leases.current_runs]
            )
            self.assertTrue(torch.equal(rows.int(), packed))
            leases.begin()
            leases.finish()
            leases.complete(1)
            leases.release("a")
            # Five disjoint segments: only the first four are retained. A later
            # prefix spanning the fifth is served by the original paged kernel.
            fragmented = np.arange(1, 257) * 2
            leases.register("b", 2, 0, fragmented, 4096)
            batch.rids = ["b"]
            batch.extend_prefix_lens_cpu = [0]
            leases.plan(batch, True)
            leases.begin()
            leases.finish()
            batch.extend_prefix_lens_cpu = [2048]
            packed = leases.plan(batch, True)
            self.assertFalse(leases.current_runs)
            self.assertEqual(packed.numel(), 2048)

    def setUp(self):
        self.manager = m = LayeredKVManager.__new__(LayeredKVManager)
        self.rows = (ctypes.create_string_buffer(8), ctypes.create_string_buffer(8))
        m.kv_args = SimpleNamespace(
            aux_item_lens=[4, 4],
            aux_data_lens=[8, 8],
            aux_data_ptrs=[ctypes.addressof(row) for row in self.rows],
        )
        m._decode_destinations = {7: 1}
        m._received_aux = set()
        m.request_status = {7: KVPoll.WaitingForInput}
        m.failure_records = {}
        m.failure_lock = threading.Lock()
        m.prefill_response_tracker = {7: set()}
        m.required_prefill_response_num_table = {7: 1}
        m.enable_staging = False
        self.success = [
            m.kv_status_msg_tag,
            b"7",
            str(KVPoll.Success).encode(),
            b"0",
            b"",
        ]

    def test_invalid_aux_does_not_commit_or_partially_modify_rows(self):
        with self.assertRaisesRegex(ValueError, "row size mismatch"):
            self.manager._decode_control([b"LAYERED_AUX", b"7", b"1", b"okay", b"x"])
        self.manager._decode_control(self.success)
        self.assertEqual(self.manager.request_status[7], KVPoll.Failed)
        self.assertIn("auxiliary metadata", self.manager.failure_records[7])
        self.assertEqual([row.raw for row in self.rows], [bytes(8), bytes(8)])

    def test_success_requires_the_current_destination(self):
        self.manager._decode_control([b"LAYERED_AUX", b"7", b"0", b"old!", b"old!"])
        self.assertEqual(self.manager._received_aux, set())
        self.manager._decode_control([b"LAYERED_AUX", b"7", b"1", b"tok!", b"room"])
        self.manager._decode_control(self.success)
        self.assertEqual(self.manager.request_status[7], KVPoll.Success)
        self.assertEqual(
            [row.raw for row in self.rows], [bytes(4) + b"tok!", bytes(4) + b"room"]
        )

    def test_prefill_write_uses_decode_reservation_even_when_local_slots_differ(self):
        pool = LayeredKVPool.__new__(LayeredKVPool)
        pool.direct_prefill = True
        pool._stage_forward = False
        pool._active_layer = 0
        pool.dtype = pool.store_dtype = torch.bfloat16
        pool.row_dim = pool.v_row_dim = 16
        pool.device_module = torch
        pool.k_buffer = [torch.zeros(12, 1, 16, dtype=pool.dtype)]
        pool.v_buffer = [torch.zeros_like(pool.k_buffer[0])]
        logical_slots = torch.tensor([1, 2])
        decode_slots = torch.tensor([5, 9])
        pool.prefill_leases = SimpleNamespace(write_slots=decode_slots)

        def store_on_cpu(k, v, k_cache, v_cache, indices, **_):
            k_cache.index_copy_(0, indices, k)
            v_cache.index_copy_(0, indices, v)

        k = torch.arange(32, dtype=pool.dtype).view(2, 1, 16)
        with patch(
            "sglang.srt.mem_cache.memory_pool._set_kv_buffer_impl", store_on_cpu
        ):
            pool.set_kv_buffer(SimpleNamespace(layer_id=0), logical_slots, k, -k)
        self.assertTrue(torch.equal(pool.k_buffer[0][decode_slots], k))
        self.assertTrue(torch.equal(pool.v_buffer[0][decode_slots], -k))
        self.assertEqual(pool.k_buffer[0][logical_slots].count_nonzero().item(), 0)

    def test_prompt_must_cover_its_lease_before_success(self):
        for size in (2, 16):
            with self.subTest(page_size=size):
                leases = PrefillPageLeases(
                    "cpu", decode_tokens=4 * size, page_size=size
                )
                batch = SimpleNamespace(
                    rids=["r"], extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[size]
                )
                with patch.object(torch.cuda, "Event", MagicMock), patch.object(
                    torch.cuda, "current_stream", return_value=MagicMock()
                ):
                    leases.register("r", 7, 1, np.array([3, 1]), size + 1)
                    self.assertEqual(
                        leases.plan(batch, False).tolist(),
                        list(range(8 * size, 9 * size)),
                    )
                    leases.begin()
                    leases.finish()
                    with self.assertRaisesRegex(RuntimeError, "valid published write"):
                        leases.complete(7)
                    batch.extend_prefix_lens_cpu = [size]
                    batch.extend_seq_lens_cpu = [1]
                    self.assertEqual(
                        leases.plan(batch, True).tolist(),
                        list(range(8 * size, 9 * size)),
                    )
                    self.assertEqual(leases.write_slots.tolist(), [6 * size])
                    leases.begin()
                    leases.finish()
                    leases.complete(7)
                    leases.release("r")
                    self.assertFalse(leases.by_room)


if __name__ == "__main__":
    unittest.main()
