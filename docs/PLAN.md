# Gungnir v2 Plan: Standalone C++/HIP Megakernel Engine for `gfx1151`

[Documentation index](README.md) · [Current tasks](#3-current-qwen4-tasks) · [Experiment test tiers](#experiment-test-tiers)

## 1. Mission & Guiding Principles

Gungnir is a **standalone, from-scratch C++/HIP inference engine for AMD Strix Halo (`gfx1151`, RDNA 3.5)** built around persistent megakernels and hardware-native scheduling—**not** a `llama.cpp` fork, **not** a Python runtime, and **not** a custom job scheduler.

Core design rules:
1. **Zero `llama.cpp` / `ggml` dependency:** Own the GGUF mmap loader, BPE tokenizer, prefill stack, decode megakernels, speculative decoding, and C++ server.
2. **Zero Python in the inference or benchmark hot path:** Single CMake/Ninja project producing pure C++/HIP binaries (`gungnir-bench`, `gungnir-serve`, and `ctest` GPU operator tests).
3. **No reinvented Slurm:** GPU exclusivity and cleanup use standard Linux primitives (`flock` + `systemd-run --user --scope`). Provenance is `git rev-parse HEAD`, compiler version, and model path.
4. **KernelForge / GEAK-style closed optimization loop:**
   `git worktree` → edit `.hip` → incremental `ninja` → `ctest` (SNR / max-abs-error / finiteness) + frozen-oracle KLD/greedy check → interleaved ABBA `gungnir-bench` + `rocprofv3` hardware counters (achieved GB/s, VALU/WMMA/VMEM wait ratios, VGPR/LDS occupancy) → keep or revert.
5. **Sane numerical gates, not `-0.0/+0.0` dogma:** Separate **lossless-target verification** (SNR, bounded ULP/max-abs-error, KL-divergence, greedy token agreement) from deliberate **memory-traffic tradeoffs** (`Q8_0` KV cache, 4-bit dense/head repacking).
6. **Attack physics first:** Canonical `Qwen3.6-35B-A3B-UD-Q4_K_XL` reads ~2.75 GB/token on ~210–230 GB/s sustainable LPDDR5X-8000 (~76–85 tok/s AR ceiling). Prioritize architecture-level multipliers (dispatch elimination, multi-token parallel verify, fused GDN, RDNA3.5 WMMA FA, DFlash / Draft Vocab Shortlist, and lower-byte layouts) over sub-1% isolated micro-fusions.

---

## 2. Target Repository Layout

```text
CMakeLists.txt           # Single clean standalone HIP/C++ build (no 13-flag matrix, no llama.cpp)
src/
  common/                # Shared tensor/matrix/quant types and HIP error helpers
  runtime/               # HIP allocator, stream/cooperative launch helpers, C API
  gguf/                  # [Phase 2] mmap GGUF loader, load-time repacker, chat template (+ actual-computer/toks)
  prefill/               # Standalone prefill: RDNA3.5 WMMA D=256 FA, tiled GEMM/MoE, chunked GDN
  decode/                # M3 cooperative megakernel, M4 trunk, unified persistent task-graph megakernel
  quantization/          # Native Q4_K/Q5_K/Q6_K/Q8_0/WMMA kernels, wave32 union, staged down, paired GU
  mtp/                   # Speculative decoding: MTP (+ Draft Vocab Shortlist) and DFlash block drafter
  engine/                # [Phase 2] Pure C++ inference runtime, KV/GDN state, HTTP/SSE server
tests/
  gpu/                   # Standalone HIP operator & kernel ctest binaries (SNR / error / boundary checks)
  e2e/                   # [Phase 2] Frozen-reference logit KLD + greedy token check
bench/
  m1.hip                 # Microbenchmarks & ISA probes
  gungnir_bench.cpp      # [Phase 2] Standalone ABBA benchmark driver emitting compact JSON
scripts/
  run_gpu.sh             # flock + systemd-run --user --scope wrapper + optional rocprofv3 PMC capture
docs/
  README.md              # Documentation index
  PLAN.md                # This roadmap
  architecture/          # Hardware, kernel design and continuous batching
  qwen4/                 # Qwen4 measurements, drafting and reference checks
  benchmarks/            # Earlier comparisons, replay studies and prompt files
  audits/                # Loom 0.3.0 analysis against the early Gungnir baseline
  history/               # Archived experiments and decisions
```

---

## 3. Current Qwen4 tasks

Track work individually under GUNG-557. See the [Qwen4 experiment history](qwen4/README.md)
for decisions since Phase 43. Compare on the same device with
the original model, FP16 KV and automatic drafting. The [combined build
`bc68b54`](qwen4/comparison/integrated.md#combined-forecast-and-fallback-checks-at-bc68b54)
includes full-vocabulary fallback and wider numeric and repeated-fragment
forecasts. Integration commit `96b9a24` has the same code and tests.
The [fixed-work panel](qwen4/comparison/integrated.md#fixed-work-in-gllg-order-at-bc68b54)
pools both complete orders by elapsed decode time, including the leg
with heavy storage reads. Four streams retain the compact MTP head.

| Task | Baseline | Goal |
|---|---|---|
| [GUNG-571: first text](qwen4/latency/matched-streams.md#streaming-in-both-orders-at-bc68b54) | 31.835 vs 32.776 s across 138 identical answers | Complete: faster in all four pairs |
| [GUNG-557: original 50](qwen4/comparison/integrated.md#fixed-work-in-gllg-order-at-bc68b54) | 113.59 vs 105.99 tok/s | Met: four legs above 112 |
| [GUNG-559: coding](qwen4/comparison/integrated.md#warm-coding-in-both-orders-at-bc68b54) | Warmed 136.175 vs 135.460 tok/s; mixed panel 134.980 vs 134.215 | Complete: won four warmed pairs and three of four mixed pairs |
| [GUNG-560: tables](qwen4/comparison/integrated.md#fixed-work-in-gllg-order-at-bc68b54) | 208.39 vs 204.02 tok/s | Complete: ahead in all four pairs |
| [GUNG-562: four streams](qwen4/concurrency/overlap.md#four-stream-http-with-the-combined-solo-forecasts-bc68b54) | 221.79 tok/s (219.21–223.89) | At least 230 tok/s mean on changing essays |

[Streaming at `bc68b54`](qwen4/latency/matched-streams.md#streaming-in-both-orders-at-bc68b54)
finished those 138 identical answers in 46.485 vs 47.255 s (−1.63%),
ahead in all four pairs across both orders. The interval after
first text took 14.651 vs 14.479 s. The 33 identical streamed C++
answers took 2.44% longer to complete.
[Non-streaming answers at `bc68b54`](qwen4/comparison/integrated.md#non-streaming-completion-in-both-orders-at-bc68b54)
took 96.618 vs 101.886 s on the frozen 200 with 568 fewer output tokens
and 46.273 vs 47.112 s on the 138 identical answers (−1.78%).
All four pairs across both orders favored Gungnir on the identical
set. All 138 passed the storage check. The 33 identical C++ answers
still took 2.44% longer. Preserve the
[paired quality gate](history/34-43-serving/phase41.md#natural-answers-gung-563).
The [independent FP32 check](history/34-43-serving/phase40.md) remains open under GUNG-558.

At the [current yield](qwen4/concurrency/overlap.md#four-stream-http-with-the-combined-solo-forecasts-bc68b54)
reaching 230 requires saving roughly 1.07 ms per step. Keep these
experiments separate from the qualified build:

- [Adjacent Q4_K loads](qwen4/concurrency/expert-layout.md#independently-changing-http-prompts-at-777cc09)
  gained 0.30% on changing essays and passed focused solo controls.
- The [broader scan](qwen4/concurrency/verification-width.md#combined-four-slot-http-check-at-746376c)
  split pairs. The [two-bit shortlist](qwen4/concurrency/shortlist.md#changing-http-essays-at-c423c9f)
  gained 1.57%, with one essay event discrepancy and a 2.31% loss
  on additional code. [Conditional selection](qwen4/concurrency/conditional-shortlist.md#conditional-shortlist-at-8fc38e2)
  restored all 41 wide passes in that group's native replay. Its
  [changing HTTP comparison](qwen4/concurrency/conditional-shortlist.md#changing-http-essays-at-8fc38e2)
  split pairs at 221.36 vs 221.03 tok/s.
- [Intermediate scores and interleaved buckets](qwen4/concurrency/shortlist.md#test-intermediate-scores-on-the-two-bit-shortlist)
  gave too little benefit to pursue.
- [Longer fixed essays](qwen4/concurrency/late-cycles.md#why-the-later-lighthouse-cycles-take-longer)
  spend 1.14 ms more per late cycle on routed experts. Adjacent groups
  already reuse most repeated weights: omitting the second groups in an
  [invalid timing control](qwen4/concurrency/late-cycles.md#how-much-do-second-expert-groups-cost)
  saved only 0.11 ms. [Staggering gate and up addresses](qwen4/concurrency/late-cycles.md#stagger-gate-and-up-weight-addresses)
  saved 0.069 ms in operator replay. Keep the contiguous weight bank.
- [Three-round shortlisting with faster routing and exact screening](qwen4/concurrency/late-cycles.md#measure-the-combined-width-costs-at-6f58c51)
  cut twelve-row lighthouse cycles from 38.71 to 35.60 ms. Eight rows
  still won on that essay. Replaying automatic width selection with
  the measured costs gave at most +1.79% there after assumed selection
  and KV costs. Keep the current scheduler.

### Experiment test tiers

Prioritize four-stream essays while they have the largest remaining
throughput gap. Before running a candidate, record which requests exercise
the change, the primary metric and a control that could expose a regression.
The time estimates below exclude builds and lock waits. They guide workload
selection; never truncate a comparison to meet them.

1. **Focused native test (about 2–5 minutes).** Run the affected CTests,
   the frozen greedy/KL oracle for engine changes, and checks for the
   specific failure modes the change introduces. Then compare warmed
   A/B/B/A on the affected shapes. Check token IDs and account for any
   changes in proposal, acceptance and pass counts. Stop on incorrect
   results or a clear regression. Investigate split pairs or storage
   interference before advancing.
2. **Targeted HTTP confirmation (about 4–8 minutes).** For a repeatable
   native gain, compare both builds on the same affected requests and
   held-out examples. Check every response, usage, stop and stream
   integrity as applicable. Require gains in both pairs before combining
   changes. Report the subset explicitly. Only the full panel can establish
   an overall throughput result.
3. **Integrated qualification.** Run the complete CTest suite, oracle,
   prefix, prefill, long-context, rollback, cancellation, reuse and
   mixed-slot tests on the combined build. Preserve the frozen 200-answer
   [quality gate](history/34-43-serving/phase41.md#natural-answers-gung-563), matched streaming
   and non-streaming completion checks, both orders of the fixed-work
   [Loom comparison](qwen4/comparison.md), and changing four-stream HTTP
   windows with structured controls. Share one 56-prompt panel across
   original-50, code, tables and held-out reporting.

For a four-slot width-eight change, start with `qwen4-kernels`,
`qwen4-depth` and the relevant head or scheduler tests. Run
`gungnir-verify-width MODEL.gguf 96 --width 8 --tokens` on each build;
add `--essay lighthouse` for the second history. Compare the greedy
prefixes across builds, discard repetition zero and measure commits per
second. Confirm over HTTP using changing timestamps and the arithmetic
mean of the individual `agg_tps` windows. For a solo forecast, exercise
the affected code or table prompts, a partial rejection, cancellation
and reuse. Use `gungnir-concurrent --loom diverse` with a fixed prompt
file and `--output-tokens 512` for the corresponding HTTP panel.

Run each check once per build and configuration. Reuse unchanged control
correctness results when the binary, libraries, fixtures and settings
match. Always time both arms afresh. Bring forward any broader checks
affected by the change, especially for shared kernels, memory layout,
state lifetime or context boundaries. Use the [GPU and build wrappers](../AGENTS.md#engineering-rules)
and submit the next tier only after reviewing the previous one.

For the first [focused table retry](qwen4/proposals/extensions.md#focused-table-confirmation-of-neural-extensions),
the three intervals between completion of the four timed native legs
averaged 26 s, down from 56 s for the earlier 16-request run. HTTP
averaged 30 s per interval versus 259 s on the earlier 56-request
comparison. These are file timestamps including process restarts,
rounded to seconds. The panels and builds differ. The reduction
measures the cost of narrowing the panel; it does not estimate total
experiment time including builds, correctness checks or integration.

### Retrieval, verification and scheduling changes

`b69babb` includes [early callback delivery](qwen4/latency/first-token.md#integrated-streaming-checks-2819403),
the [two draft network changes](qwen4/proposals/draft-network.md#eight-row-q8-projections-in-the-draft-network)
and three further retrieval improvements. Against `2819403`, measured
separately on 20 retrieval requests in ABBA order:

| Change | HTTP completion time | Faster in both pairs |
|---|---:|---:|
| [Defer sparse MTP setup](qwen4/latency/packed-state.md#defer-mtp-prompt-projections-beyond-the-dense-attention-window) | −1.63% | 20/20 |
| [Keep GDN inputs packed](qwen4/latency/packed-state.md#keep-packed-hc-output-on-layers-without-draft-taps) | −0.21% | 15/20 |
| [Reuse packed router inputs](qwen4/latency/packed-state.md#reuse-packed-activations-for-the-router-and-shared-expert) | −1.01% | 20/20 |

All 240 responses reproduced the frozen content, stop and token counts.
Deferred MTP setup affects completion after the first callback. The
matched streaming comparison above includes all three changes.

`0738177` adds [overlap of layer zero and PLE reads](qwen4/proposals/switching.md#overlap-solo-verification-with-ple-reads)
for dense solo verification. Against `2819403`, all 16 fixed code
and table prompts improved in both HTTP pairs (+0.80% pooled).
`bef330f` also reserves GDN ring entries by verification span on
multi-slot requests. Essay throughput rose from 219.61 to 220.78
tok/s in the isolated comparison. The two table groups lost 0.43%
and 0.30%. Integrated against `0738177`, essays averaged 220.51
vs 221.15 tok/s with opposite results in the two pairs. All 208
timed streams completed. At that yield the remaining gap was 3.85%
of the time per cycle.

The isolated [dense-capacity trial](qwen4/concurrency/short-context.md#four-stream-http-at-dense-capacities)
(`d341fe6` against `bef330f`) skips sparse-attention indexing when
the configured context cannot reach 2,052 tokens. Essay throughput
rose from 219.82 to 221.17 tok/s, ahead in both pairs. Additional
tables lost 0.42%. All 12 checkpoint cases passed in each build.
The [reverse check](qwen4/concurrency/short-context.md#reverse-order-check-of-dense-only-capacities)
at `7b47acc` against `ee52fac` lost 0.48% on essays. Leave it out.

`4c665ee` extends the [BF16 gate/up decoder](qwen4/latency/short-kernels.md#reuse-the-long-gateup-decoder-on-short-expert-tiles)
to short expert tiles. In a warmed comparison against `2819403`,
the 128 affected requests improved 0.53% to first text and 0.45%
to completion. All 552 timed responses matched. This comparison
isolates the decoder change. The combined timings are above.

`4b7df7d` adds [padded FP16 value transposes](qwen4/latency/attention.md#retrieval-with-padding)
for dense attention. Retrieval completion fell 0.73% against `187e2b8`,
with 18 of 20 requests faster in both pairs and all 80 replies matching.

`9e0fdba` uses the [decode wave reduction in the short GDN scan](qwen4/latency/short-kernels.md#short-fp32-gdn-scan).
Against `2819403`, the 73 affected requests improved 1.36% to first
text and 0.86% to completion. All 552 measured streams matched.

`42448f6` skips [unused predictor updates at the end of generation](qwen4/proposals/recent-tokens.md#skip-unused-predictor-fills-at-a-verified-stop).
Against `b69babb`, warmed decode time fell 2.11% and completion
time fell 0.27% on 67 one-pass answers. All 268 responses and
per-request proposal counts matched.

`cac46ef` extends [short Q8 projections to 2,048 input channels](qwen4/latency/short-kernels.md#warmed-streaming-with-2048-input-channels).
Against `187e2b8`, the 73 affected prompts improved 1.77% to first
text and 1.32% to completion. All 552 measured streams matched.

`15f2974` adds [recent token IDs to sequential MTP fallback](qwen4/proposals/recent-tokens.md#warmed-http-comparison-of-recent-ids).
Against `0738177`, the original 50 improved from 110.57 to 111.01
tok/s, saving 52 verification passes per leg. Coding improved
0.37% and tables were flat. All 224 timed replies matched.

`ee52fac` shares [packed HC inputs across FFN projections](qwen4/latency/matched-streams.md#one-packed-input-for-all-ffn-projections)
from 1,024 rows on compatible layers. Against `2095fea`, warmed
retrieval completion fell 0.39% with 14 of 20 prompts faster in
both pairs. All 80 timed replies matched.

`8c5f4a2` requires [0.9 joint confidence for the third compact MTP step](qwen4/proposals/confidence.md#warmed-http-comparison-of-third-step-confidence)
in dense adaptive fallback. The isolated comparison against `15f2974`
improved the original 50 from 111.10 to 111.56 tok/s. Coding lost
0.06% and tables were flat. All 224 timed responses matched, as did
the standalone, paired, explicit-floor and sparse controls.

`f15bd14` adds [six-bit DFlash2 FFNs](qwen4/proposals/six-bit.md#six-bit-weights-for-the-dflash2-feed-forward-layers).
Only draft precision changes. At `93561b5` all 200 frozen answers,
stops and token counts matched. Warming both builds on the 138 shared
answers before timing gave 0.14% faster streamed completion than
`ee52fac`. The fixed-work results above include the third-step change.

`ee9a762` restricts the [full integer encoder dot](qwen4/latency/draft-encoder.md#reverse-order-retrieval-with-full-ring-encoding)
to complete batches on full-ring refreshes. Retrieval completion
improved 0.23% in the reverse comparison against `8c5f4a2`.

`e99f041` adds [strict numeric forecasting](qwen4/proposals/numeric-rows.md#strict-forecasts-with-six-bit-drafting-over-http)
and [formatted numbers](qwen4/proposals/formatted-numbers.md#warmed-http-results-for-grouped-integers-and-rounded-decimals)
to adaptive seven-token drafting. Each stage improved the five original
tables in both warmed pairs. The formatted build reached 112.45 tok/s
on the original 50 before combining with the encoder and third-step
policy. `88933ff` extends [forecasts across a newline](qwen4/proposals/formatted-numbers.md#warmed-http-results-for-forecasts-across-a-newline).
The five original tables improved 198.77→200.24 tok/s in the isolated
HTTP comparison. Both pairs improved on tables; the original 50 split
by pair.

`96b9a24` integrates [wider verification](qwen4/proposals/wide-verification.md#integrated-wider-verification)
and [full-vocabulary fallback](qwen4/proposals/inactive-ranges.md#http-confirmation-of-full-fallback-with-wider-forecasts).
For a seven-token neural draft with joint confidence of at least 0.9,
the engine checks whether the final three tokens agree with a numeric
forecast. A match lets it verify [four or eight more](qwen4/proposals/extensions.md#focused-table-confirmation-of-neural-extensions)
in the same pass. If the forecast cannot extend the draft, it checks
for a [repeated fragment](qwen4/proposals/extensions.md#repeated-fragments-with-automatic-fallback).
Every proposed token still requires greedy target verification. The
larger statistics arrays require rebuilding clients with matching
headers and libraries.

## Historical phases

### Phase 1 — Teardown & Clean Standalone Build (Done in Place)
- [x] Archive pre-rewrite state locally before resetting to the standalone C++/HIP v2 tree.
- [x] Promote the 5 qualified headers out of `src/experimental/` into core `src/` (`m4_router.hpp`, `m4_paired_gu.hpp`, `m4_staged_down.hpp`, `mtp_selection.hpp`, `mtp_paired_pv.hpp`).
- [x] Delete in place: `tools/` (including the 26.8k-LOC `tools/optimization/` Slurm/queue stack), `src/experimental/` (17.8k LOC), `tests/unit/` harness mocks (34.3k LOC), `cmake/` llama-bridge scripts, `stock_*` `llama.cpp` bridge files, and historical campaign reports.
- [x] Simplify `CMakeLists.txt`: remove the 13+ experimental compile-flag matrix and `llama.cpp` dependencies; make proven wins (`q8_wmma_4096`, `parallel_union`, `staged_expert_down`, `grouped_generation_pv`, `head_blocked_gdn`, Q4_K shared metadata) clean defaults.
- [x] Add `scripts/run_gpu.sh` (`flock` + `systemd-run --user --scope` + optional `rocprofv3` counters) and update `AGENTS.md` / `README.md` / `.opencode/skills/profiling-loop/`.
- [x] Verify clean configure + build + `ctest` on the `gfx1151` GPU host (22/22 GPU tests passed in 18.19s; note: gitignored `results/` remains untouched on disk until the user chooses to move or delete it).

### Phase 2 — Standalone C++ Loader, `toks` Tokenizer, Engine & Frozen Oracle
- [x] **GGUF mmap loader (`src/gguf/gguf.cpp`):** Parse GGUF v2/v3 headers, metadata KV pairs, and tensor descriptors directly via `mmap`; validate shapes/types and upload one canonical weight bank to GPU (`32 GiB` cap / `2 GiB` reserve on unified memory).
- [x] **Tokenizer (`actual-computer/toks` + C++ chat formatter):** Linked `libtoks` v0.4.2 (`include/toks.h`, Apache-2.0 plain C + AVX2 asm — verified `TOKS_TIER_AVX2` on Strix Halo) with both `--tokenizer tokenizer.json` and direct GGUF metadata synthesis via `toks_load_mem_copy()`, plus canonical Qwen3.5/3.6 chat formatting and streaming UTF-8 decode.
- [x] **Pure C++ Runtime, Benchmark Driver & Server (`src/engine/`, `bench/gungnir_bench.cpp`):** Standalone C++/HIP engine (`libgungnir_engine.so`), `gungnir-bench` (M3 & M4 + JSON output + oracle dump/check), and `gungnir-serve` (OpenAI-compatible `/health`, `/v1/models`, `/v1/chat/completions` streaming & non-streaming).
- [x] **Frozen Reference Oracle (`--dump-oracle` / `--check-oracle`):** Verified 0.0 KLD, 0.0 max-abs-diff, and 64/64 exact greedy-token parity between standalone M3 and M4 (with and without draft shortlist) on `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`.
  - *Baseline measured on `gfx1151` (23-tok prompt, 128 out):* M3 **62.7 tok/s** decode / **158 tok/s** standalone prefill; M4 (`depth=3`) **78.0 tok/s** decode (65.1% accept). Note: naive `0..N` prefix shortlists hurt acceptance (46.5% at 32K) because common BPE IDs sit above 32K—Phase 5 will use frequency-ranked shortlists / DFlash instead.

### Phase 3 — Standalone `gfx1151` Prefill Stack & Split-KV Decode Attention (Complete)
- [x] **RDNA 3.5 WMMA Flash Attention (`D=256`, `src/prefill/flash_attention.hip`):** Replaced scalar FA with fused `norm_rope_kv_fused` + GQA-grouped reverse-causal FP16 WMMA `BQ=32, BKV=32` (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, 28.5 KiB LDS → 2 CTAs/CU) with direct BF16 output: `attn` dropped `18.1 ms → 4.2 ms` at `pp512` and `~200 ms → 46.2 ms` at `pp2048`.
- [x] **Tiled Quantized Prefill GEMM & Routed MoE (`src/prefill/prefill_wmma.hpp`, `src/prefill/prefill.hip`):** Upgraded microbatching to `ub = 4096`; hardware probe confirmed `gfx1151` WMMA peaks at **57.3 TFLOPS** across BF16, FP16, and INT8 alike. Replaced per-K=32 INT8 rescaling with `128×128` 2D MALL/L2-swizzled BF16 WMMA (`35–38 TFLOPS` peak on `Q8_0`, fused residual & shared-gate epilogues), 256-elem superblock `uint4`-aligned split-wave fused `Gate+Up+SiLU` (`64×64, BK=64`), `128×64, BK=64` BF16 `ExpertDown` + vectorized `combine_bf16_vec_kernel`, dedicated `SharedRouter` dot kernel, and vectorized `float4` RMSNorm.
- [x] **Single-Wave Fused WY-Chunked WMMA GDN Prefill (`src/prefill/prefill_gdn.hip`):** Fused `conv_norm_parallel` (eliminating the separate Q/K normalize pass) + 1-CTA-per-head `scan_and_gate_v128_c16` (`32 CTAs <= 40 CUs`, 512 threads, direct `H16` LDS loads, fused 128-dim RMSNorm + `nw * SiLU(z)` + direct BF16 output — zero intermediate `raw` buffer or `gate` launch): `gdn` dropped `68.4 ms → 17.5 ms` at `pp512` and `200.9 ms → 71.6 ms` at `pp2048`.
- [x] **In-Megakernel Split-KV GQA Decode Attention (`src/decode/megakernel.hip`):** Added single-launch split-KV 8:1 GQA online-softmax attention for `pos >= 256` (`max_abs <= 4.7e-6`, `51.3 us` at `pos=2047`), lifting M3 decode from `54.1 → 61.0 tok/s` at 2K and `54.8 tok/s` at 8K.
- *Measured on `gfx1151` (100W PPT, `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, F16 KV, 24/24 `ctest` pass, `KLD = 1.19e-4` vs exact FP32/INT8 oracle; same-box `strix-llama.cpp` Vulkan reference: `pp512 = 1,731`, `pp2048 = 2,194`, `pp4096 = 2,121 tok/s`):*
  - **`pp512`:** `75.2 → 2,248 tok/s` (`228 ms`, `2,334 tok/s` GPU — **+29.9% vs `strix-llama.cpp` Vulkan**)
  - **`pp2048`:** `77.3 → 3,012 tok/s` (`680 ms`, `3,053 tok/s` GPU — **+37.3% vs `strix-llama.cpp` Vulkan**)
  - **`pp4096`:** **`2,919 tok/s`** median (`2,987` peak / `3,005 tok/s` GPU, `1.36 s` — **+37.6% vs `strix-llama.cpp` Vulkan**)
  - **`pp8192`:** **`2,571 tok/s`** (`3.19 s`, `2,694 tok/s` GPU — **+63% faster than upstream ROCm `5.19 s`**)
  - **M3 decode:** `62.9` (short) / `62.6` (512) / `61.0` (2K) / `58.6` (4K) / `54.8 tok/s` (8K).
  - **Note on further prefill headroom (4,000+ tok/s target):** `3,012 tok/s` (`pp2048`, `671 ms`) / `2,987 tok/s` (`pp4096`, `1,363 ms`) is **not** a hardware ceiling on `gfx1151` (`57.3 TFLOPS` peak WMMA; `4,000 tok/s` needs `~512 ms` at 2K / `~1,024 ms` at 4K). Prefill can definitely be optimized further by: (1) software-pipelining VMEM/dequant with WMMA in the dense (`~21–28 TFLOPS`) and routed MoE (`~16–19 TFLOPS`) K-loops instead of serializing behind two barriers per K-step, (2) load-time weight repacking for coalesced `Q4_K`/`Q5_K`/`Q8_0` tile loads (reused in Phase 6), and (3) speeding up `attn` (`160 ms`), `shared` (`114 ms`), and `route` (`46 ms`) at `pp4096`.

### Phase 4 — Unified Persistent Megakernel & Low-Overhead Dispatch (Complete)
Goal: eliminate M4's 1,407 per-step kernel launches and ~4.9 ms dispatch gap while preserving M3's cooperative decode advantage.
- [x] **Persistent Multi-Row Cooperative Megakernel (`src/decode/m4_megakernel.hpp`, `mk4_set_persistent`):** Implemented a single-launch `hipLaunchCooperativeKernel` multi-row (`T=1..4`) cooperative megakernel with lock-free GPU-scope grid barriers, in-kernel GDN replay, batched Split-KV GQA attention, sibling projections, and LM head/argmax (`KLD = 1.19e-4`). Benchmarking revealed the monolithic `249`-VGPR / `48B`-spill occupancy cliff (`16 waves/CU` vs `56–64 waves/CU` per specialized kernel), motivating the hybrid Retained-PM4 default below.
- [x] **Retained-PM4 HIP Graph Path (`src/decode/m4_trunk.hip`, `mk4_set_graph_mode` — Default in `Engine`):** Parameterized `base`, `rows`, `previous`, `accepted`, and `old_bank` through a 20-byte device `CycleState` struct so one captured `hipGraphExec_t` replays across all context positions (`0..capacity`) and replay outcomes (`accepted = 0..3`, `old_bank = 0..1`) in a single `hipGraphLaunch`—eliminating host dispatch latency while keeping every specialized kernel (`m4_wmma`, `m4_paired_gu`, `m4_staged_down`, Split-KV GQA, 2-kernel GDN) at `35–91` VGPRs / `56–64 waves/CU` occupancy.

### Phase 5 — High-Impact Decode Fusions & Modern Speculation (Complete)
Goal: break past the ~85 tok/s single-token AR bandwidth wall to **90–110+ tok/s** lossless on canonical `Q4_K_XL`.
- [x] **Fused 2-Kernel Gated DeltaNet Decode (`replay_conv_norm_2k` + `replay_recur_gatednorm_quant_2k` in `src/decode/m4_trunk.hip`):** Collapsed 5 per-layer GDN decode kernels (`conv`, `norm`, `recur`, `gatednorm`, `quant`) into 2 device-parameterized kernels with LDS-cached Q/K/V/journal reuse and direct `Q8_1` output (eliminating `b->raw` and `b->mixed` DRAM round-trips).
- [x] **Sibling & Post-Mixer Fusions + Batched Split-KV GQA (`src/decode/m4_trunk.hip`, `src/decode/m4_attention.hip`):** Added fused `SharedGate+SharedUp+SiLU` (`shared_gu_silu_batch_kernel`), fused `ResidualAdd+RMSNorm+Q8_1` (`residual_norm_q8_kernel`), batched `combine_experts_batch_kernel`, and 3-launch Batched Split-KV GQA online-softmax attention (`attention_batch_splitkv_dev`) sharing a single KV DRAM read across all `4 rows × 8 GQA heads` (32× KV reuse), lifting 8K M4 decode from `52.7 → 116.2 tok/s`.
- [x] **Opt-In `Q8_0` KV Cache (`--kv-q8`, `flash_attention.hip`, `megakernel.hip`, `m4_attention.hip`, `m4_trunk.hip`, `engine.hip`):** End-to-end 34-byte/32-dim `Q8_0` KV cache (`272 B/tok/head` vs `512 B` FP16 — **47% KV VRAM reduction**), verified at `KLD = 1.25e-4` (`+5e-6` vs FP16 KV) and `116.4 tok/s` M4 decode at 8K context.
- [x] **Cache-Only Batched MTP Startup Prefill & Graphed Direct-Argmax Shortlist (`src/mtp/mtp.hip`):** Added `mtp_prefill_kv_cache` (computing only `eh_proj -> K, V -> KeyNorm + RoPE -> KV cache` via BF16 WMMA, cutting 8K M4 TTFT from **`6.76 s → 3.13 s`**, **2.16× faster**), HIP-graphed `mtp_step_device`, fused 1-kernel MTP Q/K norm+RoPE+KV + Split-KV GQA, and direct compact shortlist argmax (skipping 248K logit expansion).
- [x] **DFlash Parallel Block Speculation (`src/mtp/dflash.hpp`, `src/mtp/dflash.hip`, `tests/gpu/mtp/dflash_test.hip`):** Standalone C++/HIP parallel block-diffusion drafter with in-place device target feature projection, bidirectional GQA block attention (`block_size = 4..16`), BF16 WMMA MLP + shared LM head, and parallel slot argmax (`ctest` #24 `dflash` passing at `47.7–48.3 dB` SNR with 100% greedy draft match).
- *Measured on `gfx1151` (100W PPT, `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, 25/25 `ctest` pass, 100% lossless full-248K target verification at `KLD = 1.19e-4`):*
  - **Natural prose (`depth=3`, `--draft-vocab 65536`, `65.1%` accept):** `77.5 →` **`96.9 tok/s`** (`29.8 ms/cycle`)
  - **`pp512` M4 decode (`--draft-vocab 65536`):** `99.7 →` **`127.8 tok/s`** (`ttft = 256 ms` vs `401 ms`)
  - **`pp2048` M4 decode (`--draft-vocab 65536`):** `86.8 →` **`124.5 tok/s`** (`ttft = 736 ms` vs `1,379 ms`)
  - **`pp8192` M4 decode (`--draft-vocab 65536`):** `52.7 →` **`116.2 tok/s`** (**2.21× faster**; `ttft = 3.14 s` vs `6.76 s`; **8K+64 total: `3.68 s` vs `7.96 s`**; `--kv-q8`: **`116.4 tok/s`**)

### Phase 6 — Breaking Past the 2.75 GB/Token Bandwidth Ceiling (Complete)
- [x] **Load-Time Weight Repacking & 4-Bit Dense/Head Formats (`src/quantization/repack.hpp`, `--repack none|rq8|mq4-dense|mq4`):** Implemented GPU load-time repacking of `Q8_0` dense/shared/head matrices into 16-byte aligned contiguous 256-element superblocks: `TypeRQ8 = 101` (`272 B/256`, 100% lossless: `0.00e+00` max error in `repack-test`, `KLD = 7.85e-5`) and `TypeMQ4 = 100` (`144 B/256`, 1.89× smaller than `Q8_0`, shrinking active decode weight payload from `2.75 → 1.79 GB/tok`, `23.4–23.6 dB` SNR, `KLD = 3.88e-3` `mq4-dense` / `5.20e-3` `mq4`). Wired across M3 cooperative megakernel (`dot_mq4`/`dot_rq8` with 3-op SWAR signed-int8 unpack and compile-time `DenseMode` dispatch eliminating dead branches/spills), M4 multi-row INT8 WMMA (`wmma_repacked_kernel<100/101>`), M4 fused `SharedGU+SiLU`, prefill BF16 WMMA, `gungnir-bench`, and `gungnir-serve`.
- [x] **Targeted RDNA 3.5 ISA / Software-Pipelined Scheduling (`src/quantization/m4_wmma.hpp`, `src/prefill/prefill_wmma.hpp`, `src/quantization/m4_quant.hip`):** Added 1-superblock-ahead VMEM prefetching + `__builtin_amdgcn_sched_barrier(0)` interleaving in `wmma_repacked_kernel<100/101>` and `wmma_q8_kernel`, extended `wmma_shape` to cover `K`/`V` (`2048×512`) and `SharedDown` (`512×2048`), and added double-buffered `40 KiB` LDS pipelining + `__builtin_amdgcn_sched_barrier(0)` in `dense_bf16_wmma_128x128` (plus `sched_barrier` in `moe_gate_up_silu_bf16_64` and `moe_down_bf16_128_bk64`), cutting barriers/K-step in half and reaching `3,020 tok/s` peak `pp2048` with `mq4`.
- [x] **Strix Halo XDNA2 NPU Offload Foundation (`src/npu/xdna_npu.hpp`, `src/npu/xdna_npu.cpp`, `tests/cpu/xdna_npu_test.cpp`):** Native Linux `amdxdna` DRM (`/dev/accel/accel0`) C++ driver interface with hardware discovery, coherent `AMDXDNA_BO_SHARE` buffer allocation/`mmap`/`DRM_IOCTL_AMDXDNA_SYNC_BO`, and prefill GEMM offload planning with clean GPU fallback. Verified live on Strix Halo (`AIE v1.1 8×6`, `core=4 mem=1 shim=1`, `FW 1.1.2.65`, `MP-NPU=1267 MHz`, `HCLK=1800 MHz`, `58 TOPS`, `ctest` #25 `xdna-npu` passing).
- *Measured on `gfx1151` (100W PPT, `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, 3-rep medians, 27/27 `ctest` pass):*
  - **Autoregressive M3 (pure single-token, no speculation):** `63.41` (`none`) → **`75.42 tok/s`** (`mq4-dense`, **+18.9%**) → **`80.52 tok/s`** (`mq4`, **+27.0%**, **+25.4% over on-box `strix-llama.cpp` Vulkan `64.2 tok/s`**)
  - **Speculative M4 (`--depth 3 --draft-vocab 65536`):**
    - **Natural prose:** `87.50` (`none`) → **`89.03 tok/s`** (`rq8`, lossless) → **`94.88 tok/s`** (`mq4`, **+8.4%**, `25.7 ms/cycle` vs `29.6 ms/cycle`)
    - **`pp512`:** `127.20` (`none`) → **`145.14 tok/s`** (`mq4`, peak `145.49`, **+14.1%**, `pp = 2,317 tok/s`)
    - **`pp2048`:** `123.94` (`none`) → **`141.97 tok/s`** (`mq4`, peak `142.18`, **+14.5%**, `pp = 2,910 tok/s`, **2.28× faster decode than `strix-llama.cpp` Vulkan `62.3 tok/s`**)
    - **`pp4096`:** `120.31` (`none`) → **`136.88 tok/s`** (`mq4`, **+13.8%**, `pp = 2,892 tok/s`)
    - **`pp8192`:** `113.46` (`none`) → **`127.58 tok/s`** (`mq4`, **+12.5%**, `pp = 2,625 tok/s`); with `--kv-q8` (`8K+64`): **`130.19 tok/s`** (**`3.65 s` total** vs `5.29 s` Vulkan)

### Qwen 4 (`qwen4exp` — `Qwen4-35B-A3B`) Standalone Kernels & Engine (Complete)
Built dedicated native C++/HIP kernels and engine (`src/qwen4/qwen4_kernels.hpp`, `src/qwen4/qwen4_engine.{hpp,hip}`, `tests/gpu/qwen4/qwen4_kernels_test.hip`) auto-dispatched by `Engine` when `general.architecture == "qwen4exp"`:
- [x] **Multi-Shard GGUF & `IQ4_NL` (`src/gguf/gguf.{hpp,cpp}`):** Automatic multi-shard GGUF loading (`-00001-of-00002.gguf` + `-00002-of-00002.gguf`) keeping shard 0 (~21.3 GiB) on GPU and shard 1's 11.5 GiB `per_layer_token_embd.weight` (`IQ4_NL`) lazily `mmap`'d in host RAM (0 GPU VRAM).
- [x] **Fused Hyper-Connections (`hc=4`, `low_rank=256`):** `embed_init_kernel<true>` (`IQ4_NL` + 4-stream init), `hc_grouped_norm_quant_kernel`, 4-way Split-K LDS-reduced `hc_down_splitk_kernel` (`K=8192 -> N=260`, 26 waves/CU saturation), zero-DRAM fused `hc_up_collapse_decode_kernel` (`Q8_0`/`RQ8`/`MQ4`/`Q5_K`/`Q4_K`), and fused `hc_combine_norm_quant_kernel`.
- [x] **PLE / Engram N-Gram Module (`blk.1`):** Parallel host n-gram hashing + `madvise(MADV_WILLNEED)` + `IQ4_NL` gather, `BF16` WMMA/coalesced `uint4` projections, fused `ple_gate_norm_kernel` (signed-sqrt sigmoid gate + grouped RMSNorm), and `ple_dilated_conv_add_kernel` (`kernel=4, dilation=3, hist=9` with O(1) MTP rollback snapshots).
- [x] **Qwen 4 GDN (`sigmoid(z)` Gate) & QSA Sparse Attention (`compress_ratio=4, top_k=2048`):** Added `sigmoid_gate` support to `prefill_gdn_ordered`, fused 2-kernel `qwen4_gdn_conv_norm_kernel` + `qwen4_gdn_recur_sigmoid_quant_kernel`, and full QSA lightning indexer (`qsa_store_k`, `qsa_pool_norm_rope`, `qsa_norm_rope_q`, `qsa_score_blocks`, parallel binary-search `qsa_select_topk`, and 8×-GQA-reuse tiled `qsa_sparse_gqa_kernel`).
- [x] **In-File `blk.40` MTP Speculation + Retained-PM4 HIP Graphs + `--repack mq4` (`Q8_0`/`Q5_K`/`Q6_K -> MQ4`):** Captured HIP graphs for both trunk (`T=1..4`) and `blk.40` MTP draft steps with O(1) zero-replay state-snapshot rollback, fused 1-launch `qwen4_shared_gu_silu_quant_kernel` across all 41 layers, and GPU load-time `Q8_0`/`Q5_K`/`Q6_K → MQ4` repacking across all 40 layers' dense/HC/GDN/attention/shared weights, `blk.40` MTP (`Q5_K → MQ4`), and the 248K `Q6_K` LM head (enabling INT8 WMMA `wmma_repacked_kernel<100>` on the trunk LM head).
- *Measured on `gfx1151` (100W PPT, `Qwen4-35B-A3B-UD-Q4_K_XL`, 3-rep medians, 28/28 `ctest` pass):*
  - **Prefill (`--repack mq4`):** `pp512 =` **`1,732 tok/s`** (peak `1,770`), `pp2048 =` **`1,862 tok/s`** (peak `1,891`), `pp4096 =` **`1,509 tok/s`** (QSA sparse active past 2,051 tokens)
  - **Autoregressive (`m3`):** `39.31` (`none`) → `51.54` (`mq4-dense`) → **`53.56 tok/s`** (`mq4`, peak `54.05`, **+36.3%**)
  - **Speculative M4 (`blk.40`, `depth=3`, `--draft-vocab 65536`):** `78.90 tok/s` (`none`, lossless, `81.1%` accept) → `84.32 tok/s` (`mq4-dense`) → **`92.57 tok/s`** (`mq4`, `36.5 ms/cycle`, `79.3%` accept; 1,024-token PDE solver: **`78.47 tok/s`**)

---

### Phase 7 — [Continuous batching for agent workloads](architecture/continuous-batching.md) (Implemented, opt-in)

Both models support 1–16 independent slots, chunked prefill, streaming,
cancellation and opt-in per-slot M4 predictors. Shared AR is the default at
two or more clients. The 16-client short workload reached 166.5 tok/s on
Qwen 3.6 and 158.9 tok/s on Qwen 4 with MQ4. Qwen 4 burst first-text p95
was 1.512 s against a 1.5 s target. See the linked measurements for
precision, tail latency, the unresolved frozen-oracle discrepancy and limits.

### Phase 13 — [Qwen4 cooperative megakernels and floating-point WMMA](history/11-13-verification/phase13.md) (Complete)

Fused expert selection with grouping and combined both GDN input
projections. Warm essay decode gained 0.87% over [Phase 12](history/11-13-verification/phase12.md).
Floating-point WMMA and cooperative HC trials missed promotion gates.
Loom throughput, CPU parity and first-use paging remain open.

### Phase 14 — [Qwen4 decode, residency and prefill](history/14-16-kernels/phase14-qualification.md) (Complete)

Retained the seven Tier 1 changes with a deferred GDN synchronization fix,
the compact MTP draft head and reduced QSA prefill changes. Full-vocabulary
target verification remains enabled. Short HTTP decode reached 78.01 tok/s.
Four-stream throughput, prefill, CPU accuracy and [Loom](audits/loom-audit-summary.md)
parity remain open.

### Phase 15 — [Qwen4 residual performance gaps](history/14-16-kernels/phase15.md) (Complete)

Concurrent PLE reads, wide routed decode and BF16 register-streaming prefill
cleared the four HTTP throughput milestones. Bounded narrow greedy screening
remains opt-in. Loom throughput and independent CPU parity remain open.

### Phase 16 — [Component comparisons and repeated decode costs](history/14-16-kernels/phase16.md) (Complete)

Selective routed register reuse gained 0.90% on the warm native essay.
Queue and Qwen3.6 fixes passed integration. Chunk consistency and independent
CPU parity remain open.

### Phase 17 — [Qwen4 throughput experiments](history/17-18-decode/phase17.md) (Complete)

Completed 36 experiments across nine areas. HTTP short decode improved
79.14 → 82.03 tok/s and four-stream overlap 170.13 → 182.73 tok/s.
8K prefill was flat within variation (2,721.77 → 2,717.96 tok/s).
The 90/200/3,100 goals and independent accuracy discrepancies remain open.

### Phase 18 — [Qwen4 execution cost investigation](history/17-18-decode/phase18.md) (Investigation complete)

The [combined comparison](history/17-18-decode/phase18.md#combined-result-gung-426) reached
85.16 native solo tok/s, 181.87 changing-prompt HTTP C4 and 2,724 native
8K prefill. The three retained changes improve narrow decode. Wider
verification, prefill and independent numerical parity remain open.

### Phase 19 — [Qwen4 hyperconnections](history/19-21-projections/phase19.md) (Investigation complete)

Against `00ca131`, native solo improved 85.21 → 87.39 tok/s, changing-prompt
HTTP C4 182.21 → 184.14 and native 8K prefill 2,731 → 2,782. Retain FP32
residuals and the existing reduction order. The 90/200/3,100 goals remain open.

### Phase 20 — [Qwen4 projections](history/19-21-projections/phase20.md) (Investigation complete)

Against `562beee`, native solo improved 87.46 → 92.21 tok/s, changing-prompt
HTTP C4 183.95 → 188.21 and native 8K prefill 2,776 → 2,867. Keep native
weights and existing arithmetic. Solo cleared 90; C4 and prefill still
fall short of 200 and 3,100.

### Phase 21 — [Qwen4 performance parity with Loom 0.3.0](history/19-21-projections/phase21.md) (In progress)

Qualified `77879fc` against Phase 20. Paired changing-prompt HTTP C4
186.65 → 201.71 tok/s, native 8K 2,869 → 3,038, native 32K 2,517 → 2,715,
solo flat at 92.2. The C4 checkpoint passed. Native 3,100 at 8K and
Loom parity remain open. See the [HTTP panel](history/19-21-projections/phase21.md#http-comparison-and-remaining-gaps).

### Phase 22 — [Qwen4 throughput and kernel fusion](history/22-23-fusion/phase22.md) (In progress)

Qualified `68e875a` against Phase 21. Native solo 92.19 → 95.33 tok/s,
changing-prompt HTTP C4 201.27 → 205.68, native 8K 3,037 → 3,099
and 32K 2,717 → 2,793. Native 8K narrowly missed 3,100. Loom leads
all six [matched HTTP medians](history/22-23-fusion/phase22.md#http-comparison).

### Phase 23 — [Qwen4 throughput and rejected experiments](history/22-23-fusion/phase23.md) (In progress)

Qualified `8c12c2b` against `1102832`. Paired solo 95.35 → 96.03 tok/s,
HTTP C4 206.32 → 214.57, native 8K 3,096 → 3,214 and 32K 2,795 → 2,926.
The native 3,100 checkpoint passed. [Matched HTTP](history/22-23-fusion/phase23.md#matched-http-panel)
C4 was effectively tied; Loom led the other five medians. Parity remains
open. See [rejected experiments](history/22-23-fusion/phase23.md#rejection-log) before retesting.

### Phase 24 — [Qwen4 performance, residency and accuracy](history/24-26-accuracy/phase24.md) (In progress)

Qualified `097ebdc` against `e003093`. Native prefill rose from 3,208 to
3,466 tok/s at 8K and 2,925 to 3,138 at 32K. [Matched HTTP prefill](history/24-26-accuracy/phase24.md#matched-http-results)
reached Loom's rates at both lengths. Default solo and C4 stayed flat.
The 32+1 rain lesson now matches across slots. Overall decode and
numerical parity remain open. See the [rejection log](history/24-26-accuracy/phase24.md#rejection-log).

### Phase 25 — [Qwen4 decode parity](history/24-26-accuracy/phase25.md) (Qualified)

`5e16c0f` improved native solo from 96.09 to 97.85 tok/s against
`23a1a95` with flat prefill. [Matched HTTP results](history/24-26-accuracy/phase25.md#integrated-qualification-gung-515)
put 2K, 32K essay and C4 medians above Loom 0.3.0. Short remains
0.39% behind. Numerical parity and sustained leads remain open.

### Phase 26 — [Fidelity and workload coverage](history/24-26-accuracy/phase26.md) (Investigations complete)

Across six varied prompts, default aggregate throughput trailed Loom
by 5.43%. Optional sequential confidence gained 3.76% in a separate
paired comparison. Investigate deeper speculation on high-acceptance
spans and activation differences before the first expert split.
Independent numerical parity and sustained 230 tok/s C4 remain open.

### Phase 27 — [Adaptive deep speculation](history/27-33-drafting/phase27.md) (Investigations complete)

Optional adaptive DFlash2 improved aggregate throughput by 8.40% over
the previous hybrid and tied sequential MTP. Keep the default unchanged.
Recursive MTP lost on C++. Scheduling remains behind Loom. The target
was already shortlisted at 189/247 first rejections across C++ and
scheduling; evaluate ranking changes against existing hits as well.

### Phase 28 — [DFlash2 proposal selection](history/27-33-drafting/phase28.md) (Investigations complete)

Keep the Phase 27 selector. First-position MTP assistance recovered
370 hits for 111 lost in replay but gained only 0.01% on the original
native panel. Scheduling stayed in DFlash2 longer and slowed by 1.7%.
Evaluate fallback using cost per committed token before adding work.

### Phase 29 — [Cost per committed token](history/27-33-drafting/phase29.md) (Investigations complete)

Optional `GUNGNIR_ADAPTIVE_DFLASH2=2` adds MTP-assisted selection and
timed fallback. HTTP C++ and scheduling gained 2.71% and 1.03% over
option 1. Aggregate throughput tied sequential MTP. Keep defaults.

### Phase 30 — [Decode and prefill profile](history/27-33-drafting/phase30.md)

C++ needs cheaper proposals; scheduling needs more tokens per pass.
Fresh HTTP counters give 138 versus 152 passes on C++ and 183 versus
122 on scheduling for assisted Gungnir versus automatic Loom. Test a
compact draft projection separately from target verification.

### Phase 31 — [DFlash2 investigation](history/27-33-drafting/phase31.md)

Separate prediction quality, proposal cost and the handoff to MTP.
Keep the Phase 30 implementation priorities in this order:

| Priority | Work | Measure |
|---|---|---|
| P0 | Compact draft head with Q6_K rescoring | C++ ms/pass and accepted prefix retention |
| P0 | Structured-output speculation and drafter selection | Scheduling passes and wall time |
| P1 | DFlash2 mask-network fusion and weight traffic | Device time and end-to-end C++ gain |
| P1 | Width-four dense and routed projections | Sequential MTP on both focus requests |
| P1 | Width-eight routed experts | Changing-prompt C4 toward 230 tok/s |
| P2 | Sparse attention KV reuse | 8K and 32K prompt throughput and first text |

### Phase 32 — [Qwen4 implementation and measurements](history/27-33-drafting/phase32.md)

Two independent, opt-in DFlash2 experiments: compact draft projection
with Q6_K rescoring and relative fallback based on MTP coverage.
The width-eight and sparse KV candidates were reverted.

### Phase 33 — [Automatic DFlash2 settings and scheduling sensitivity](history/27-33-drafting/phase33.md)

`--dflash2 PATH` selects the single-stream assisted configuration.
The compact head and relative fallback are automatic when eligible.

### Phase 34 — [Matched continuations and serving reliability](history/34-43-serving/phase34.md)

Investigate response-dependent speculation, Qwen4 chat formatting,
recovery after switching to MTP and repeatability on one live server.

### Phase 35 — [Qwen4 chat and delayed fallback](history/34-43-serving/phase35.md)

Use model-specific text chat formatting. Compare automatic and delayed
DFlash2 fallback on 16 HTTP prompts and check longer answers and resets.

### Phase 36 — [Fidelity and workload coverage](history/34-43-serving/phase36.md)

Track reference margins and expert routing, exercise 50 fixed prompts
and measure concurrent decoding and recovery after client disconnects.

Before selecting a new experiment, check the [Qwen4 optimization history
and decisions](history/optimization-history.md). It supersedes the Phase 31
priority list for planning and records the Phase 36 Hindi tokenizer finding.

### Phase 37 — [Tokenizer, expert routing and repeated prefill](history/34-43-serving/phase37.md)

Use Qwen4's model-specific Unicode split, trace the first expert mismatch
on fixed prefixes and measure the cost of repeated conversation history.

### Phase 38 — [Single-slot conversation checkpoint](history/34-43-serving/phase38.md)

Test exact cold versus restored logits, generated IDs and live first-text
latency. Keep the independent FP32 fidelity gate open.

### Phase 39 — [Outstanding Qwen4 goals](history/34-43-serving/phase39.md)

Track GUNG-557 through GUNG-563 separately: independent FP32 replay,
coding and table decode, short-prefix reuse, four-stream throughput
and answer quality. Record measured shortfalls alongside improvements.

### Phase 40 — [One-token decode fidelity](history/34-43-serving/phase40.md)

Measure how activation rounding before GDN and HC projections affects
forced distributions and free generation on the same FP32 fixtures.

### Phase 41 — [Quality and serving comparison](history/34-43-serving/phase41.md)

Pair natural answers and fixed-work throughput on the same hardware.
Measure speculative verification, short single-slot checkpoints, and
concurrent serving separately before qualifying changes together.

### Phase 42 — [Table, code and four-stream throughput](history/34-43-serving/phase42.md)

Measure routed Q4_K verification cost and test how many tokens
four independent assisted drafts can commit under the 16-row cap.

### Phase 43 — [Verification and proposal traffic](history/34-43-serving/phase43.md)

Keep adaptive DFlash2 vocabulary coverage and 16-row expert streaming.
Repeat fixed-work decode and natural-answer comparisons with Loom.
Use packed Q8 projections and fused HC updates from 2,048 prefill rows.

### Follow-up experiments by task

The [Qwen4 experiment history](qwen4/README.md) continues with first-text
latency, code and table throughput, and four simultaneous streams.
See [current tasks](#3-current-qwen4-tasks) for the remaining targets.

## 4. Strix Halo (`gfx1151`) Hardware Invariants & Notes

- **Memory:** Unified LPDDR5X-8000 (~256 GB/s theoretical, ~210–230 GB/s sustained); respect the `32 GiB` cap / `2 GiB` reserve policy unless explicitly configured otherwise.
- **Never set `GGML_CUDA_ENABLE_UNIFIED_MEMORY` / `hipMallocManaged` blindly:** `gfx1151` reports `XNACK: 0`; use explicit device/pinned allocations.
- **Wavefront & LDS:** Native `wave32`, RDNA 3.5 WMMA (`16×16×16`), 64 KiB LDS per CU (cap occupancy calculations at 64 KiB on newer ROCm runtimes that report 128 KiB/WGP).
- **Primary benchmark model:** `Qwen3.6-35B-A3B-UD-Q4_K_XL` (40 layers = 30 GDN + 10 attention; 256 experts, top-8 routed + 1 shared; `vocab = 248320`, `head_dim = 256`).
