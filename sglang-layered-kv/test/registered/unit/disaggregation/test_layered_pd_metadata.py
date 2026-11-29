"""The layered receiver may commit a transfer only after all AUX rows arrive."""

import ctypes
import threading
import unittest
from types import SimpleNamespace

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.layered.conn import LayeredKVManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestLayeredPDMetadata(CustomTestCase):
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


if __name__ == "__main__":
    unittest.main()
