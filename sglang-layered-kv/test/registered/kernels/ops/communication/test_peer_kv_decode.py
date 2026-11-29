import math
import unittest

import torch

from sglang.kernels.ops.communication.peer_kv_decode import peer_kv_decode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 0),
    "SM100 gather4 required",
)
class TestPeerKVDecode(CustomTestCase):
    def test_replay_changes_live_splits(self):
        """A captured long-context workspace is reused for single-split and empty requests."""
        capacity, kv_heads, query_heads, dim = 4096, 2, 6, 128
        generator = torch.Generator(device="cuda").manual_seed(91)
        args = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
        q = torch.randn(1, query_heads, dim, **args)
        k = torch.randn(2 * capacity, kv_heads, dim, **args)
        v = torch.randn(k.shape, **args)
        slots = torch.stack(
            (
                torch.randperm(k.size(0), device="cuda", generator=generator)[
                    :capacity
                ],
                torch.arange(capacity, 2 * capacity, device="cuda"),
            )
        ).int()
        req = torch.zeros(1, device="cuda", dtype=torch.int32)
        length = torch.full((1,), capacity, device="cuda", dtype=torch.int64)
        scale = 1 / math.sqrt(dim)

        def reference(row, n):
            if n == 0:
                return torch.zeros_like(q)
            ids = slots[row, :n].long()
            queries = q.float().view(kv_heads, query_heads // kv_heads, dim)
            scores = torch.einsum("hgd,nhd->hgn", queries, k[ids].float())
            weights = (scores * scale).softmax(-1)
            return (
                torch.einsum("hgn,nhd->hgd", weights, v[ids].float())
                .reshape_as(q)
                .to(q.dtype)
            )

        for pack in (1, 2):
            with self.subTest(heads_per_cta=pack):

                def run():
                    return peer_kv_decode(
                        q, k, v, slots, req, length, capacity, scale, heads_per_cta=pack
                    )

                length.fill_(capacity)
                run()  # JIT and driver entry-point lookup before capture.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = run()
                for row, n in ((0, 4096), (1, 1), (0, 0), (1, 33), (0, 4095)):
                    req.fill_(row)
                    length.fill_(n)
                    output.fill_(float("nan"))
                    graph.replay()
                    torch.testing.assert_close(
                        output, reference(row, n), atol=0.002, rtol=0.01
                    )


if __name__ == "__main__":
    unittest.main()
