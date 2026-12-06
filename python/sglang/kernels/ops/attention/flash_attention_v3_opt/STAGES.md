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

## 06 — Optional scheduler-free NCU variant

Keep the sustained-throughput choice as default and expose `variant="ncu"` to disable the scheduler barrier. The native header uses a compile-time switch, with distinct source-keyed libraries. This preserves the highest Tensor-activity result without silently selecting it for every call. The historical direct comparison found it 0.86% slower in continuous Graph timing; the separate migration windows below must not be used to infer a direct ranking.

The migrated ncu variant passed 69 bitwise checks. Its paired 100-replay screen recorded 7.002436 ms versus installed 9.204494 ms. See validation/06-ncu-variant.json; fresh NCU data is in validation/06-ncu-base.json.

## Final packaging checks

The final default and ncu libraries both build using only the standard source cache, without agent_space paths in the compiler commands. CPU dispatch/namespace checks: 112 passed and 2 subtests. isort, Black, registered-test checks, package-test placement, indirect imports and git whitespace checks passed. Full pre-commit was attempted but its GitHub isort hook fetch failed with a GnuTLS connection error; it is not reported as passed. Native files retain the upstream formatting and license.

The final default passed 69 bitwise checks and six ABBA rounds of 100-replay Graph timing: 7.027728 ms versus installed 9.172583 ms. See validation/06-default-final.json.

Fresh in-tree five-metric NCU base checks (three main-kernel samples each, cache-control none): default 83.860% Tensor activity / 6.886773 ms; ncu variant 85.248% / 6.694880 ms. Both profile windows passed bitwise and occupancy checks. These are single-pass diagnostic samples, not the older full-profile 85.25% measurement.
