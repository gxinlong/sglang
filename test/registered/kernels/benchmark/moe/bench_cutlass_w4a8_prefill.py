"""Complete W4A8 gate/up GEMM calls with cold L2, matching eager prefill."""

import torch
from sgl_kernel import cutlass_w4a8_moe_mm

from sglang.kernels.jit.benchmark import marker
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


@marker.parametrize("tokens", [32, 1024, 1025, 2048, 4096, 8192], [4096])
@marker.benchmark("provider", ["cutlass_w4a8"])
def benchmark(tokens, provider):
    experts, n, k, topk = 512, 2048, 4096, 10
    a = torch.randn(tokens * topk, k, device="cuda", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    b = torch.randint(-128, 128, (experts, n, k // 2), device="cuda", dtype=torch.int8)
    scales = torch.rand(experts, k // 512, n * 4, device="cuda", dtype=torch.bfloat16)
    d = torch.empty(tokens * topk, n, device="cuda", dtype=torch.bfloat16)
    counts = torch.bincount(
        torch.randint(experts, (tokens * topk,), device="cuda"), minlength=experts
    )
    offsets = (counts.cumsum(0) - counts).int()
    sizes = torch.stack(
        (torch.full_like(counts, n), counts, torch.full_like(counts, k)), dim=1
    ).int()
    ast = torch.full((experts, 3), k, device="cuda", dtype=torch.int64)
    dst = torch.full((experts, 3), n, device="cuda", dtype=torch.int64)
    args = (
        d,
        a,
        b,
        torch.tensor([0.25], device="cuda"),
        scales,
        offsets,
        sizes,
        ast,
        ast,
        dst,
        dst,
        128,
        topk,
    )
    return marker.do_bench(
        cutlass_w4a8_moe_mm,
        input_args=args,
        use_cuda_graph=False,
        replay_iters=30,
        estimated_time_ms=None,
        memory_output=None,
    )


if __name__ == "__main__":
    benchmark.run()
