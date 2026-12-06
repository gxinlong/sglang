# Versioned optimization stages

## 01 — Aligned baseline and standalone API

Pinned sgl-attn 141fa063d57c27d77af3aa8adf1b69330dc2bc10 and CUTLASS 57e3cfb47a2d9e0d46eb6335c3dc411498efa198 match the current AOT CMake manifest. The direct FP8 accumulation flag matches installed SGLang. The launcher can compile the existing paged FA3 path independently; dense packing is disabled in this stage.

The in-tree entrypoint passed 9 bitwise GPU checks, including output ownership, explicit out, Graph capture and live Q/K/V/page updates. CPU dispatch and namespace checks: 111 passed plus 2 subtests. Paired 100-replay Graph results are preserved in validation/01-baseline.json. Baseline alignment was established before optimization; timing differences in the migration check are not claimed as a new kernel gain.

## 02 — Dense K/V preparation and overlapped TMA mainloop

Gather current paged K and column-major V on every call, enable the existing M128/N128 two-stage overlapped mainloop, and disable GQA packing. The three V-column-major stride-type repairs are included. Inactive KV slots are zeroed without reading invalid inactive pages. Historical screen: 7.634 ms versus 9.067 ms installed; no benchmark preparation is cached across replays.

Migrated build: 9 bitwise checks passed. Complete-call Graph Event time: installed 9.148868 ms, candidate 7.783210 ms (14.93% less time in this paired window). Build hash and block records: `validation/02-dense.json`.

## 03 — Warp-wide exact identity rescale skip

When every row in a warp has scale exactly one, skip the output-accumulator multiplication. Retain the original rescale for every other value; no approximation threshold is introduced. This historical intermediate reached about 79.52% Tensor activity.

Migrated build: 9 bitwise checks passed. Complete-call Graph Event time: installed 9.168109 ms, candidate 7.318562 ms (20.17% less time in this paired window). Build hash and block records: `validation/03-warp-rescale.json`.

## 04 — Per-row exact identity rescale skip

Replace the warp-wide early exit with a per-row scale-equals-one branch. This preserves the original multiplication for every changing scale and avoids an unnecessary warp vote. The original accepted version reached 80.50% Tensor activity and passed 33 boundary checks; this commit records the freshly rebuilt in-tree entrypoint.

Migrated build: 9 bitwise checks passed. Complete-call Graph Event time: installed 9.182637 ms, candidate 7.260205 ms (20.94% less time in this paired window). Build hash and block records: `validation/04-row-rescale.json`.

## 05 — Shared-memory P with 16-bit writes

Switch PV from register/shared to shared/shared, use UniversalCopy<uint16_t> for P, and omit the RS-only FP8 register permutation. Keep the async-proxy fence and synchronization. This is the sustained-throughput choice; historical full NCU Tensor activity was 83.89%. The rebuilt in-tree API is checked on all 11 cases, including arbitrary pages and causal boundaries.

Migrated build: 69 bitwise checks passed. Complete-call Graph Event time: installed 9.152071 ms, candidate 7.000094 ms (23.51% less time in this paired window). Build hash and block records: `validation/05-shared-p.json`.
