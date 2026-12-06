# Versioned optimization stages

## 01 — Aligned baseline and standalone API

Pinned sgl-attn 141fa063d57c27d77af3aa8adf1b69330dc2bc10 and CUTLASS 57e3cfb47a2d9e0d46eb6335c3dc411498efa198 match the current AOT CMake manifest. The direct FP8 accumulation flag matches installed SGLang. The launcher can compile the existing paged FA3 path independently; dense packing is disabled in this stage.

The in-tree entrypoint passed 9 bitwise GPU checks, including output ownership, explicit out, Graph capture and live Q/K/V/page updates. CPU dispatch and namespace checks: 111 passed plus 2 subtests. Paired 100-replay Graph results are preserved in validation/01-baseline.json. Baseline alignment was established before optimization; timing differences in the migration check are not claimed as a new kernel gain.
