import gzip
import json
import tempfile
import unittest
from pathlib import Path

from sglang.srt.observability.kernel_shape_merge import publish_rank_trace
from sglang.srt.observability.kernel_shape_trace import (
    SCOPE_PREFIX,
    annotate_kernel_shapes,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


def event(name, cat, ts, dur, **args):
    return dict(name=name, cat=cat, ph="X", ts=ts, dur=dur, pid=7, tid=1, args=args)


class TestKernelShapeTrace(CustomTestCase):
    def test_async_launch_source_and_nested_inputs(self):
        # Both kernels execute after the CPU scope has returned. Only one of
        # them is the Triton entry point; the other is an auxiliary launch.
        tensors = {"x": {"shape": [7, 8], "dtype": "torch.float16"}}
        records = {"1": dict(kind="triton", name="copy_rows", inputs=tensors)}
        cpu = event(
            "aten::reshape",
            "cpu_op",
            0,
            100,
            **{"External id": 42, "Input Dims": [[56]], "Input type": ["c10::Half"]},
        )
        marker = event(SCOPE_PREFIX + "1", "user_annotation", 1, 90)
        kernels = []
        launches = []
        for i, name in enumerate(("copy_rows", "aux")):
            launches.append(
                event("cuLaunchKernel", "cuda_driver", 10 + i, 1, correlation=i + 10)
            )
            kernels.append(event(name, "kernel", 500 + i, 1, correlation=i + 10))
        annotate_kernel_shapes(
            [cpu, marker, *kernels, *launches], records, {"pp_rank": 1}
        )
        exact, outer = [e["args"]["sglang_shape"] for e in kernels]
        self.assertEqual(json.loads(exact["input_shapes"]), {"x": [7, 8]})
        self.assertEqual(json.loads(exact["input_types"]), {"x": "torch.float16"})
        self.assertEqual(exact["parent_operator"], "aten::reshape")
        self.assertEqual(outer["shape_source_op"], "aten::reshape")
        self.assertEqual(json.loads(outer["input_shapes"]), [[56]])
        self.assertEqual(outer["shape_provenance"], "enclosing_operator_input")

    def test_graph_replay_and_missing_links(self):
        cpu = event(
            "aten::mm",
            "cpu_op",
            1,
            12,
            **{"External id": 3, "Input Dims": [[8, 8]], "Input type": ["float"]},
        )
        launch = event("cudaGraphLaunch", "cuda_runtime", 2, 8, correlation=9)
        graph = event("gemm", "kernel", 100, 7, correlation=9, **{"External id": 3})
        unseen = event("aux", "kernel", 101, 7, correlation=2)
        annotate_kernel_shapes([cpu, launch, graph, unseen], {}, {})
        for kernel in (graph, unseen):
            ann = kernel["args"]["sglang_shape"]
            self.assertEqual(ann["shape_provenance"], "unresolved")
            self.assertNotIn("input_shapes", ann)

    def test_last_rank_publishes_and_namespaces_flow_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "merged.trace.json.gz"
            for rank, base in enumerate((1000, 8000)):
                f = root / f"trace-TP-0-PP-{rank}.trace.json.gz"
                flow = dict(name="forward", ph="s", pid=8, tid=1, ts=9, id=17)
                with gzip.open(f, "wt") as out:
                    json.dump({"baseTimeNanoseconds": base, "traceEvents": [flow]}, out)
                publish_rank_trace(f, "current", 2, dest.name)
                self.assertEqual(dest.exists(), rank == 1)
            with gzip.open(dest, "rt") as src:
                first, second = json.load(src)["traceEvents"]
            self.assertEqual(second["ts"] - first["ts"], 7)
            self.assertNotEqual(first["id"], second["id"])
            self.assertNotEqual(first["pid"], second["pid"])


if __name__ == "__main__":
    unittest.main()
