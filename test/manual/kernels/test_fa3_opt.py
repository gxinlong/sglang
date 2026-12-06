"""Validate and time the in-tree standalone FA3 entrypoint against installed FA3.

This reproduces the user's continuous-Graph protocol. The target's effective
Q/K/V/O traffic is 162.8 MiB, exceeding the device's L2; reuse is intentional
and matches the supplied baseline. All live KV packing remains inside replay.
No fixture, source, library, or helper is imported from agent_space.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import random
import statistics
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pynvml as nv
import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache as reference

from sglang.kernels.ops.attention import flash_attention_v3_opt as opt
from sglang.kernels.ops.attention.flash_attention_v3_opt.build import artifact_path


def make_inputs(seed, length, layout="sequential", values="normal"):
    torch.manual_seed(seed)
    q = torch.randn((4096, 32, 256), device="cuda", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    caches = []
    for _ in range(2):
        cache = torch.empty(
            (20073, 64, 2, 256), device="cuda", dtype=torch.float8_e4m3fn
        )
        for first in range(0, 20073, 256):
            chunk = cache[first : first + 256]
            chunk.copy_(torch.randn(chunk.shape, device="cuda", dtype=torch.bfloat16))
        caches.append(cache)
    pages = list(range(20073 if layout == "scattered" else 1069))
    if layout != "sequential":
        random.Random(seed).shuffle(pages)
    pages = pages[:1069]
    pages[math.ceil(length / 64) :] = [-1] * (1069 - math.ceil(length / 64))
    x = dict(
        q=q,
        k_cache=caches[0],
        v_cache=caches[1],
        page_table=torch.tensor([pages], device="cuda", dtype=torch.int32),
        cache_seqlens=torch.tensor([length], device="cuda", dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 4096], device="cuda", dtype=torch.int32),
        cu_seqlens_k_new=torch.tensor([0, length], device="cuda", dtype=torch.int32),
        max_seqlen_q=4096,
        softmax_scale=0.0625,
        causal=True,
        window_size=(-1, -1),
        softcap=0.0,
        return_softmax_lse=False,
        num_splits=0,
        ver=3,
    )
    if values == "zero_qk":
        q.zero_()
        caches[0].zero_()
    elif values == "amplified_qk":
        q.copy_(q.float() * 3)
        for first in range(0, 20073, 256):
            chunk = caches[0][first : first + 256]
            chunk.copy_(chunk.float() * 3)
    return x


def equal(actual, expected):
    torch.cuda.synchronize()
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def validate(variant, full):
    cases = [(20261206, 68416, "sequential", "normal")]
    if full:
        cases += [
            (7, 68416, "shuffled", "normal"),
            (20261208, 68416, "scattered", "normal"),
            (19, 68415, "scattered", "normal"),
            (23, 64320, "shuffled", "normal"),
            (31, 4096, "scattered", "normal"),
            (37, 129, "shuffled", "normal"),
            (41, 64, "scattered", "normal"),
            (43, 1, "scattered", "normal"),
            (47, 68416, "scattered", "zero_qk"),
            (53, 68416, "shuffled", "amplified_qk"),
        ]
    results = []
    for seed, length, layout, values in cases:
        x = make_inputs(seed, length, layout, values)
        ref = reference(**x)
        prepared = opt.PreparedFA3(variant=variant, **x)
        equal(prepared(), ref)
        first = opt.flash_attn_with_kvcache(variant=variant, **x)
        second = opt.flash_attn_with_kvcache(variant=variant, **x)
        assert (
            first.data_ptr() != second.data_ptr()
        ), "Drop-in calls must return independently owned output"
        equal(first, ref)
        equal(second, ref)
        out = torch.empty_like(ref)
        assert opt.flash_attn_with_kvcache(variant=variant, out=out, **x) is out
        equal(out, ref)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = opt.flash_attn_with_kvcache(variant=variant, **x)
        captured.fill_(float("nan"))
        graph.replay()
        equal(captured, ref)
        # Same storage, new Q values after capture: stale inputs must not pass.
        x["q"].zero_()
        changed = reference(**x)
        graph.replay()
        equal(captured, changed)
        row = dict(
            seed=seed, kv_len=length, layout=layout, values=values, bitwise_checks=6
        )
        results.append(row)
        print("CHECK", json.dumps(row), flush=True)
        del graph, captured, prepared, first, second, out, ref, changed, x
        gc.collect()
        torch.cuda.empty_cache()
    # Prove both metadata and actual cache contents remain live after capture.
    x = make_inputs(20261206, 68416)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = opt.flash_attn_with_kvcache(variant=variant, **x)
    g.replay()
    before = out.clone()
    x["page_table"].copy_(x["page_table"].flip(-1))
    g.replay()
    equal(out, reference(**x))
    assert not torch.equal(before, out)
    # The producer must reload the live length on every Graph replay.
    for length in (129, 68416):
        x["cache_seqlens"].fill_(length)
        g.replay()
        equal(out, reference(**x))
    x["v_cache"][:1069].zero_()
    g.replay()
    equal(out, reference(**x))
    x["k_cache"][:1069].zero_()
    x["v_cache"][:1069].copy_(torch.ones_like(x["v_cache"][:1069], dtype=torch.float32))
    g.replay()
    equal(out, reference(**x))
    return dict(
        cases=results,
        live_metadata_cache_checks=5,
        total_bitwise_checks=len(cases) * 6 + 5,
    )


class Occupancy:
    def __init__(self):
        nv.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        self.handle = nv.nvmlDeviceGetHandleByUUID(
            uuid if uuid.startswith("GPU-") else "GPU-" + uuid
        )
        self.foreign = []
        self.errors = []
        self.samples = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def check(self):
        pids = [
            p.pid
            for p in nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
            if p.pid != os.getpid()
        ]
        if pids:
            self.foreign.append(pids)
        self.samples += 1

    def loop(self):
        while not self.stop.wait(0.05):
            try:
                self.check()
            except Exception as e:
                self.errors.append(repr(e))

    def __enter__(self):
        self.check()
        if self.foreign:
            raise RuntimeError(f"GPU0 busy: {self.foreign}")
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        nv.nvmlShutdown()


def bench(variant, rounds):
    x = make_inputs(20261206, 68416)
    functions = {
        "baseline": lambda: reference(**x),
        "candidate": lambda: opt.flash_attn_with_kvcache(variant=variant, **x),
    }
    graphs = {}
    for name, fn in functions.items():
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn()
        g.replay()
        equal(out, reference(**x))
        graphs[name] = g
    records = []
    with Occupancy() as guard:
        for i in range(rounds):
            for name in ["baseline", "candidate", "candidate", "baseline"]:
                g = graphs[name]
                for _ in range(10):
                    g.replay()
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                t = time.perf_counter()
                start.record()
                for _ in range(100):
                    g.replay()
                end.record()
                end.synchronize()
                records.append(
                    dict(
                        round=i,
                        backend=name,
                        event_ms=start.elapsed_time(end) / 100,
                        wall_ms=(time.perf_counter() - t) * 10,
                    )
                )
                print("TIMING", json.dumps(records[-1]), flush=True)
    return dict(
        records=records,
        occupancy=dict(
            samples=guard.samples, foreign=guard.foreign, errors=guard.errors
        ),
        summary={
            name: dict(
                event_ms=statistics.mean(
                    r["event_ms"] for r in records if r["backend"] == name
                ),
                wall_ms=statistics.mean(
                    r["wall_ms"] for r in records if r["backend"] == name
                ),
            )
            for name in functions
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="default")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--bench-rounds", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    with Occupancy(), patch.object(
        opt, "_fallback", side_effect=AssertionError("Target unexpectedly fell back")
    ):
        result = dict(variant=a.variant, correctness=validate(a.variant, a.full))
    library = artifact_path(a.variant)
    result["library"] = str(library)
    result["binary_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
    if a.bench_rounds:
        result["benchmark"] = bench(a.variant, a.bench_rounds)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    if a.bench_rounds:
        g = result["benchmark"]["occupancy"]
        assert not g["foreign"] and not g["errors"], "Reject contaminated benchmark"
    print(
        "RESULT",
        json.dumps(result.get("benchmark", {}).get("summary", result["correctness"])),
        flush=True,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
