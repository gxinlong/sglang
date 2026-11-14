"""Native W4A8 GEMM covers every row and both halves of packed group scales."""

import unittest

import torch
from sgl_kernel import cutlass_w4a8_moe_mm

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def make_case(experts, n, k, capacity, packing=4):
    rows = (torch.arange(capacity, device="cuda") % 4 + 1).float() / 2
    a = rows[:, None].expand(capacity, k).to(torch.float8_e4m3fn).contiguous()
    # Every signed INT4 weight is one; the exact answer follows from group sums.
    b = torch.full((experts, n, k // 2), 0x11, device="cuda", dtype=torch.int8)
    scales = (
        (
            torch.arange(1, k // 128 + 1, device="cuda")[None, None, :]
            + torch.arange(experts, device="cuda")[:, None, None].remainder(3) / 8
            + torch.arange(n, device="cuda")[None, :, None].remainder(5) / 32
        )
        .div(1024)
        .to(torch.bfloat16)
    )
    packed = (
        scales.reshape(experts, n, k // 128 // packing, packing)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(experts, k // 128 // packing, n * packing)
    )
    d = torch.empty(capacity, n, device="cuda", dtype=torch.bfloat16)
    offsets = torch.empty(experts, device="cuda", dtype=torch.int32)
    sizes = torch.empty(experts, 3, device="cuda", dtype=torch.int32)
    ast = torch.full((experts, 3), k, device="cuda", dtype=torch.int64)
    dst = torch.full((experts, 3), n, device="cuda", dtype=torch.int64)
    args = [
        d,
        a,
        b,
        torch.tensor([0.25], device="cuda"),
        packed,
        offsets,
        sizes,
        ast,
        ast,
        dst,
        dst,
        128,
    ]
    return args, scales.float().sum(-1) * 128 * 0.25, rows


class TestCutlassW4A8Prefill(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            9,
            0,
        ):
            raise unittest.SkipTest("requires SM90")
        cls.case = make_case(512, 2048, 4096, 81920)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "case"):
            del cls.case
        super().tearDownClass()

    def prepare(self, case, counts, capacity):
        args, per_channel, rows = case
        args = [*args]
        args[0], args[1] = args[0][:capacity], args[1][:capacity]
        counts = torch.tensor(counts, device="cuda", dtype=torch.int32)
        args[5].copy_(counts.cumsum(0) - counts)
        args[6][:, 0].fill_(args[0].shape[1])
        args[6][:, 1].copy_(counts)
        args[6][:, 2].fill_(args[1].shape[1])
        args[0].fill_(123)
        live = int(counts.sum())
        expected = (
            per_channel.repeat_interleave(counts.long(), dim=0) * rows[:live, None]
        ).to(args[0].dtype)
        return args, expected

    def check(self, args, expected):
        live = expected.shape[0]
        torch.testing.assert_close(args[0][:live], expected, rtol=0, atol=0)
        self.assertTrue(bool((args[0][live:] == 123).all()))

    def test_prefill_expert_rows_and_scale_groups(self):
        """A narrow MMA atom must not leave rows beyond its first fragment unscaled."""
        patterns = [[80] * 512, [64, 96] * 256, [0, 160] * 256, [0] * 512]
        boundary = [80] * 512
        boundary[:4] = [64, 65, 80, 81]
        boundary[-1] += 30
        for counts in [*patterns, boundary]:
            with self.subTest(first_counts=counts[:4]):
                args, expected = self.prepare(self.case, counts, 40960)
                cutlass_w4a8_moe_mm(*args, 10)
                self.check(args, expected)

    def test_prefill_graph_changes_expert_rows(self):
        args, _ = self.prepare(self.case, [80] * 512, 40960)
        cutlass_w4a8_moe_mm(*args, 10)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cutlass_w4a8_moe_mm(*args, 10)
        for counts in [[0, 160] * 256, [64, 96] * 256, [0] * 512, [80] * 512]:
            args, expected = self.prepare(self.case, counts, 40960)
            graph.replay()
            self.check(args, expected)

    def test_token_boundary_and_small_batches(self):
        for tokens in (1, 32, 1024, 1025, 8192):
            with self.subTest(tokens=tokens):
                capacity = tokens * 10
                counts = [capacity // 512 + (e < capacity % 512) for e in range(512)]
                args, expected = self.prepare(self.case, counts, capacity)
                cutlass_w4a8_moe_mm(*args, 10)
                self.check(args, expected)

    def test_other_matrix_and_scale_layout(self):
        for n, k, packing in [(4096, 1024, 4), (2048, 256, 1)]:
            with self.subTest(n=n, k=k, packing=packing):
                case = make_case(2, n, k, 2050, packing)
                args, expected = self.prepare(case, [1025, 1025], 2050)
                cutlass_w4a8_moe_mm(*args, 2)
                self.check(args, expected)

    def test_three_dimensional_input(self):
        case = make_case(2, 2048, 4096, 32, packing=1)
        args, per_channel, rows = case
        args[0] = args[0].view(2, 16, 2048)
        args[1] = args[1].view(2, 16, 4096)
        args[0].fill_(123)
        args[5].zero_()
        args[6].copy_(
            torch.tensor(
                [[2048, 1, 4096], [2048, 16, 4096]], device="cuda", dtype=torch.int32
            )
        )
        cutlass_w4a8_moe_mm(*args, 1)
        for e, count in enumerate((1, 16)):
            expected = (per_channel[e] * rows[e * 16 : e * 16 + count, None]).to(
                args[0].dtype
            )
            torch.testing.assert_close(args[0][e, :count], expected, rtol=0, atol=0)
            self.assertTrue(bool((args[0][e, count:] == 123).all()))


if __name__ == "__main__":
    unittest.main()
