# Standalone FA3 SM90 FP8 optimization

This opt-in implementation sits beside `flash_attention_v3.py`. Its edited CUDA
headers and launcher are versioned here; unchanged dependencies use exactly the
sgl-attn and CUTLASS revisions pinned by `kernels/aot/CMakeLists.txt`. It is based
on the installed SGLang FA3 baseline (original NCU none: 8.107067 ms; aligned
rebuild: 8.107829 ms, bitwise output). The accumulation build flag matches that
reference. This is not an approximation or a new attention implementation.

The commit history separates baseline packaging from each accepted optimization.
The initial commit is the aligned baseline. Subsequent commits update native
kernel code and `config.json`; source hashes give each version a separate build
cache. Existing FA3 libraries and dispatch are not overwritten.

## Build only this kernel

```bash
source /opt/sglang-cu130/bin/activate
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/opt/sglang-cu130/compat-package/usr/local/cuda-13.0/compat
cd /gxl-workspace/sglang
python python/sglang/kernels/ops/attention/flash_attention_v3_opt/build.py
```

The build downloads hash-verified source archives into the user cache and invokes
nvcc for only `launch.cu` and the original scheduler preparation. It does not run
the sgl-kernel wheel build or install anything. An existing pinned source checkout
can be supplied with `--deps-dir PATH`; `--cuda-path PATH` selects nvcc. Source
checkouts supplied explicitly are trusted. `--output PATH` creates an isolated
library for a prepared call. Existing libraries are never overwritten. The
normal import uses the default content-addressed cache; `--print-path` prints it.
Build once before any CUDA Graph capture. Runtime never downloads or compiles.

## Replace a call

```python
# Replace the existing flash_attn_with_kvcache import with this one:
from sglang.kernels.ops.attention.flash_attention_v3_opt import flash_attn_with_kvcache
out = flash_attn_with_kvcache(**inputs)
# Explicit output storage is supported:
flash_attn_with_kvcache(**inputs, out=out)
```

The signature accepts the existing SGLang attention wrapper arguments, including
`ver=3`. Validated SM90/132-SM calls use this kernel; other shapes, dtypes and
options delegate to the original wrapper. No process-wide monkeypatch is needed.
Every eager call returns independently owned output unless `out` is supplied.
Temporary buffers are allocated with PyTorch on the current CUDA stream; Graph
capture retains their storage. K/V packing and scheduler preparation execute on
every replay, so in-place K/V or page-table changes are visible.

The specialization covers one sequence, contiguous E4M3FN Q `[4096,32,256]`,
contiguous K/V `[pool_pages,64,2,256]`, int32 page table `[1,1069]`, causal scale
0.0625, BF16 output, no appends/window/softcap/splits/descale/LSE. Metadata must
remain valid: `cu_seqlens_q=[0,4096]`, KV length 1..68416, and in-range active page
indices. These are caller preconditions as for FA3, not host synchronizations
inserted into Graph capture. This is a fixed-workload path, not an all-shape speed
claim. The extra packed-KV workspace is 66.8125 MiB in the dense stages.

For allocation-free repeated eager calls, use `PreparedFA3(**inputs)`; it checks
metadata values once and owns reusable scratch. Its output is borrowed storage;
clone to retain it. Use a separate prepared instance for each concurrent stream.
The ordinary drop-in function does not have this borrowed-output restriction.

## Validate and measure

```bash
python test/manual/kernels/test_fa3_opt.py --full --bench-rounds 6 \
  --output /tmp/fa3-opt-validation.json
python -m pytest test/registered/unit/kernels/test_fa3_opt_dispatch.py
```

The self-contained GPU script compares against the installed FA3, including
out ownership, explicit `out`, eager execution, CUDA Graph replay, short causal
boundaries, arbitrary pages, and live input/cache/metadata updates. It imports
nothing from agent_space. Timing follows the supplied 10-warmup, 100-continuous-
replay protocol, with preparation inside Graph and paired ABBA blocks. It checks
GPU occupancy and rejects observed concurrent compute processes. The target's
162.8 MiB effective input/output traffic exceeds L2; this repeated-input protocol
is deliberate for comparison with the established benchmark, not a general
serving latency measurement.

Only kernel/profile gains supported by saved measurements are carried forward.
The separate NCU metric is Tensor-pipeline active cycles, not logical-FLOP MFU.
No 90% or sub-5-ms claim is made. Upstream copyright/license text is retained in
`native/`; full source snapshots, compiler commands and binary hashes accompany
cache builds.

## NCU-oriented scheduler variant

The default retains the scheduler barrier and is the sustained-throughput choice.
The `ncu` variant disables it: the original measured Tensor activity was 85.25%,
but the direct continuous-Graph comparison was 0.86% slower than the default.
Keep this algorithmic result distinct from an end-to-end performance win.

```bash
python python/sglang/kernels/ops/attention/flash_attention_v3_opt/build.py --variant ncu
python test/manual/kernels/test_fa3_opt.py --variant ncu --full --bench-rounds 2 \
  --output /tmp/fa3-opt-ncu-variant.json
```

Use `flash_attn_with_kvcache(**inputs, variant="ncu")`, or pass `variant="ncu"`
to `PreparedFA3`. Both variants have separate content-addressed native libraries.
Neither rebuilds or replaces the installed sgl-kernel wheel.

## Producer spill elimination

Stage 07 removes producer metadata spills while preserving the existing 24/240
register budgets and live Q/K lengths. Rebuild both source-keyed variants after
updating. Both variants now pass 71 bitwise checks, including length changes
inside a captured graph. NCU local loads/stores are zero; sustained throughput
is effectively unchanged and Tensor activity remains about 85.2%. This stage
does not claim 90% Tensor activity or a new end-to-end speedup. Detailed evidence
is in `STAGES.md` and `validation/07-producer-spill.json`.
