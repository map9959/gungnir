# Qwen 4 Long-Context MTP/QSA & 16-Client Batching Plan

**Branch base:** `main` (`1ce3f93`) · **Hardware:** AMD Strix Halo (`gfx1151`, 40 CUs, LPDDR5X-8000, 100W PPT)  
**Comparison baselines:** upstream `llama.cpp` ROCm (`8fc9d4a`), `strix-llama.cpp` Vulkan (`0d74e79`), Gungnir `main` (`645f036`)

## 1. Baseline Gaps

### Qwen 4 single-stream (`Qwen4-35B-A3B-UD-Q4_K_XL`, `512 / 2,048 / 4,096` input, 64 output)

| Metric | Upstream ROCm | Strix Vulkan | Gungnir original | Gungnir MQ4 |
| :--- | ---: | ---: | ---: | ---: |
| AR first text (ms) | 428 / 1,624 / 3,195 | 306 / 1,087 / 2,080 | 301 / 1,091 / 2,729 | 304 / 1,089 / 2,726 |
| AR decode (tok/s) | 46.3 / 45.7 / 44.8 | 53.9 / 51.2 / 51.8 | 42.4 / 28.9 / 28.4 | 59.1 / 35.8 / 34.6 |
| MTP decode (tok/s) | 62.1 / 61.2 / 50.0 | 67.6 / 47.6 / 52.7 | 47.5 / 45.2 / 41.9 | 56.1 / 44.5 / 44.0 |

### 16-client continuous batching (33-token prompts, 64 output, 16 slots × 512 ctx)

| Model | Server | Steady 16-row step | Steady tok/s | TTFT p50 / p95 (ms) | Burst / Sustained (tok/s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen 3.6 | Upstream ROCm (AR) | 66.2 ms | 241.7 | 630 / 638 | 218.4 / 214.5 |
| Qwen 3.6 | Gungnir M3 original | 81.1 ms | 197.3 | 717 / 1,384 | 160.6 / 162.5 |
| Qwen 3.6 | Gungnir M4 MQ4 | 78.2 ms | 204.6 | 718 / 1,387 | 166.4 / 167.3 |
| Qwen 4 | Upstream ROCm (AR) | 71.9 ms | 222.5 | 746 / 1,278 | 195.4 / 169.9 |
| Qwen 4 | Gungnir M3 original | 101.8 ms | 157.2 | 826 / 1,588 | 130.9 / 131.6 |
| Qwen 4 | Gungnir M4 MQ4 | 80.5 ms | 198.8 | 787 / 1,513 | 159.0 / 159.7 |

## 2. Root Causes

### Track A — Qwen 4 single-stream AR & MTP
1. **Unprefilled MTP KV cache & full-acceptance KV hole (`src/qwen4/qwen4_engine.hip`):**
   - `generate_mtp()` resets `seq.mtp_pos = 0` after prefill (`line 2157`) and never runs `blk.40` over the prompt hidden states, leaving the MTP attention layer blind to the prompt.
   - On full acceptance (`accepted == depth`), `generate_mtp()` advances `seq.mtp_pos` by `depth + 1` without running the `kv_only` catch-up step (`batch_speculate()` already has this fix at `line 2052`), leaving an uninitialized KV slot. On rejection, `generate_mtp()` also omits clamping `state.pooled_blks`.
   - `run_mtp_step()` performs a D2H copy + `hipStreamSynchronize()` on every draft token (3 round-trips per cycle), and `kv_only` runs outside a HIP Graph. `restore_snapshot()` issues 30 separate 2 MiB D2D `hipMemcpyAsync` calls per rejection.
2. **QSA `> 2,051`-token cliff (`59.1 → 35.8` tok/s AR MQ4):**
   - HIP Graphs are disabled above `2,051` tokens for both trunk decode (`line 1751`) and MTP drafting (`line 1813`) because QSA kernels take scalar host positions instead of device pointers.
   - `qsa_sparse_gqa_kernel` launches only `dim3(2, n_tokens)` = 2 CTAs on a 40-CU GPU (5% CU occupancy), followed by an unfused FP32 DRAM round-trip in `qwen4_attn_gate_quant_kernel`.
   - `qsa_select_topk_kernel` executes 31 serial bit-by-bit passes + 2 emission passes per layer.
   - Prefill above `2,051` tokens drops off FlashAttention WMMA onto scalar `qsa_sparse_gqa_kernel` (`4,096` TTFT `2,729` vs Strix `2,080 ms`).
3. **Uncoalesced, spilling single-stream GDN (`src/qwen4/qwen4_kernels.hpp`):**
   - Single-stream AR/MTP runs the untransposed `[h, v, k]` GDN kernel (`184 B` scratch, `65` VGPR spills/thread, 512-byte strided reads).

### Track B — 16-client continuous batching & sustained throughput
1. **Sequential single-slot prefill (`src/engine/batch.cpp:241–275`):**
   - `BatchScheduler` prefills one slot at a time (≤3/turn), reading the entire ~22–25 GB model 16 times for 16 × 33-token arrivals (`~1.35 s` total vs upstream's single ~528-token batched prefill pass). Causes the 2× TTFT p95 gap and ~20–25 tok/s burst/sustained loss.
2. **Routed MoE at 16 rows (`~31–45 ms`, ~50% of step time):**
   - Qwen 3.6 (`src/decode/m4_trunk.hip:1082`) still tiles MoE in 4-row groups (up to 4× redundant expert reads).
   - Qwen 4 groups across 16 rows, but runs Gate and Up separately (extra `d_eg`/`d_eu` DRAM round-trips), writes `d_eo` (`40 MiB/step`), and uses scalar 1–4 consumer `row_task` instead of a multi-token WMMA/vectorized expert kernel.
3. **`wmma_wide_kernel` occupancy & WMMA efficiency (`src/quantization/m4_wmma.hpp:253`):**
   - Uses 176 VGPRs + 32 KiB LDS (`1 CTA/CU`), 4 half-padded WMMA ops per Q8 group instead of 2 full ops, and unaligned 2-byte `Q8_0` loads without prefetching.
4. **Qwen 4 16-row host/HC/GDN overhead:**
   - Single-threaded synchronous CPU `IQ4_NL` PLE dequant into pageable `std::vector<float>` before each graph launch.
   - 4-row HC down/up tiling re-reading weights 4× across 16 rows (`7.4 ms`).
   - 44 B scratch spill in Qwen 4 GDN (`6.69 ms`).

## 3. Execution Phases

### Phase 1 — Qwen 4 MTP Prompt Prefill, Correctness, & Chained Graph Drafting (`GUNG-252`, Complete)
- **Files:** `src/qwen4/qwen4_engine.hip`, `src/qwen4/qwen4_kernels.hpp`, `tests/gpu/qwen4/qwen4_kernels_test.hip`
- Prefilled `blk.40` KV + QSA indexer cache from shifted trunk hidden states `(h_{p-1}, token_p)` during `prefill_chunk` with zero extra GPU VRAM.
- Fixed `generate_mtp()` full-acceptance KV catch-up (graphed KV-only fill skipping Q/attention/Wo/FFN/head) and QSA `pooled_blks` rollback clamp; unified with `batch_speculate()`.
- Chained MTP draft steps in a single device-driven HIP Graph (`1` sync/cycle instead of `3`) and replaced 61 snapshot `hipMemcpyAsync` calls with one batched `float4` restore kernel.
- **Measured:** `gungnir-bench` `pp512` MTP jumped `55.8 → 98.9` (native) / `65.2 → 118.4` (MQ4); `pp2048` jumped `40.4 → 72.2` (native) / `50.2 → 83.0` (MQ4); `M4` vs `M3` lossless oracle matched `64/64` greedy tokens with `KLD = 0`.

### Phase 2 — Qwen 4 Long-Context QSA Split-KV, Graphed QSA, & 0-Spill Cooperative GDN (`GUNG-253`, Complete)
- **Files:** `src/qwen4/qwen4_kernels.hpp`, `src/qwen4/qwen4_engine.hip`, `tests/gpu/qwen4/qwen4_kernels_test.hip`
- Replaced Qwen 4's register-spilling GDN kernel with a 0-spill 512-thread `float4`-coalesced cooperative kernel (`57` VGPRs, `0 B` scratch, `0` spills) separating pure-read burst → register compute → pure-write burst natively on `[h, v, k]` (removing `transpose_gdn_state` ping-pong; 16-row GDN `6.40 ms/step` vs `6.69 ms` baseline).
- Replaced 2-CTA `qsa_sparse_gqa_kernel` decode with Split-KV sparse attention (`20×2` CTAs + fused `sigmoid(gate)` + Q8_1 quantize) and 4-pass 8-bit LDS radix `qsa_select_topk` (`17` VGPRs, `0` spills, bit-exact tie-breaking).
- Device-parameterized QSA kernels (`d_attn_base`) to keep HIP Graphs active above `2,051` tokens for both trunk (`T=1..4`) and `blk.40` (`depth=1..3`), and fixed `run_prefill_all`/`eval_last_logits` for prompts with `n % prefill_ub` in `2..4`.
- Added block-grouped RDNA3.5 FP16 WMMA QSA prefill (`qsa_group_union_kernel` + `qsa_sparse_grouped_wmma_prefill`, 16 query tokens × 2 Q heads sharing 1 KV head, exact per-query causal+selection mask), cutting 4K QSA prefill attention from `545.8 ms` to `143.7 ms` (`3.8×`).
- **Measured (single-stream `512 / 2,048 / 4,096`):**
  - AR first text: `301 / 1,115 / 2,317 ms` (`-412 ms` at 4K vs `main`).
  - AR decode: native `42.8 / 40.6 / 40.5` (`+40% / +43%` at 2K/4K), MQ4 `59.9 / 55.8 / 55.6` (`+56% / +61%`).
  - MTP decode: native `66.0 / 50.5 / 54.1` (`+39% / +12% / +29%`), MQ4 `62.1 / 56.9 / 60.4` (`+11% / +28% / +37%`).
  - MTP total wall time: native `1.266 / 2.374 / 3.520 s` (beating upstream ROCm at all three lengths and Strix at 512/2048); MQ4 `1.324 / 2.233 / 3.388 s` (beating both at all three lengths).
  - 16-client Qwen 4 M4 MQ4 ABBA: `157.8–159.5` vs `155.4–158.2` baseline (`TTFT p95 1.461 s`).
  - **Profiler note for Phase 4:** Native `T=1` AR decode spends `39.4%` (`10.0 ms/tok`) in `wmma_q8_kernel`'s `T!=4` scalar fallback (`~145 GB/s`, `72` VGPRs, `uint16_t` loads in `Fragment<8>`). Optimizing `Q8_0` loads/occupancy in Phase 4 will lift both single-stream native AR (`42.8 → ~48+ tok/s`) and 16-row native batching.

### Phase 2C / P8.6 — Qwen 4 `T=1..4` SOTA Decode & 4K HC Prefill (`GUNG-257`, Complete)
- **Files:** `src/qwen4/qwen4_kernels.hpp`, `src/qwen4/qwen4_engine.hip`, `tests/gpu/qwen4/qwen4_kernels_test.hip`
- Added dedicated `qwen4_q8_gemv_kernel<1..4>` (`20–40` VGPRs, `0 B` LDS, 64-bit `global_load_dwordx2` + `sudot4`), replacing `wmma_q8_kernel`'s `145 GB/s` scalar fallback and hitting `~208+ GB/s` on native `Q8_0` decode (`T=1..4`).
- Added fused Routed MoE `qwen4_moe_gu_silu_quant_kernel` (`T=1`, `T=2..4`, and `T=5..16`) + fused `T=1` `qwen4_moe_down_combine_t1_kernel` (eliminating `d_eg`/`d_eu`/`d_eo` DRAM round-trips and 160 launches/tok at `T=1`).
- Fused `qwen4_quant_f32_kernel` directly into `hc_up_collapse_decode_kernel` (`dim3(64, tiles)`, eliminating 81 launches/step) and upgraded `qsa_sparse_splitkv_pass1_dev` to 16-token FP16 LDS tiles with `uint4` 128-bit loads.
- Enabled `128×128` WMMA for `w.rows >= 256` (`hc_down_inject=260`, `router=256`) and vectorized `hc_pre_gated_kernel` + prefill `hc_combine_norm_quant_kernel` with `float4`.
- **Measured (`512 / 2,048 / 4,096` single-stream, 64 output):**
  - AR first text: `316 / 1,038 / 2,172 ms` (`-557 ms` at 4K vs `main`; beats Strix at 2K and upstream ROCm by `>1.0 s` at 4K).
  - AR decode: native `50.1 / 48.1 / 47.9` (`+66% / +69%` at 2K/4K; beats upstream ROCm at all three lengths), MQ4 `61.6 / 58.5 / 58.4` (`4K` total wall `3.259 s`, faster than Strix `3.295 s`).
  - MTP decode: native `55.3–66.1 / 54.9 / 52.5`, wall `1.280–1.465 / 2.203 / 3.398 s` (beats both upstream ROCm and Strix at 2K & 4K!); MQ4 `63.4 / 53.9 / 59.2`, wall `1.315 / 2.227 / 3.265 s` (beats both at all three lengths!).
  - 16-client Qwen 4 bonus win: native M3 `130.9 → 136.1 tok/s`, M4 MQ4 `159.0 → 166.8 tok/s` (`+7.8 tok/s`, matching Qwen 3.6 M4 MQ4).

### Phase 2D / P8.7 — Adaptive MTP Depth, Fast `Q6_K` `lm_head`, Pinned/GPU PLE, & Fused `float4` Router (`GUNG-258`, Complete)
- **Files:** `src/qwen4/qwen4_kernels.hpp`, `src/qwen4/qwen4_engine.hip`, `tests/gpu/qwen4/qwen4_kernels_test.hip`
- Added adaptive MTP draft depth (`cur_depth ∈ [1..draft_depth]`) in `generate_mtp` keeping single-launch chained HIP Graphs (`draft_chain[cur_depth - 1]`).
- Added dedicated `qwen4_q6k_gemv_kernel<1..4>` (`39` VGPRs, `0 B` LDS, 32-bit `memcpy` loads + `sudot4`) for `Q6_K` `lm_head` (`T=1..4` and `blk.40` drafting).
- Replaced pageable CPU PLE `IQ4_NL` dequant + per-step decode `madvise` syscalls with double-buffered `hipHostMalloc` pinned staging (`7×` smaller H2D DMA aliased onto `d_qkv_gate`, zero extra GPU VRAM) + GPU `qwen4_ple_dequant_iq4nl_kernel` (`9` VGPRs).
- Replaced `f32_kernel` + `qwen4_shared_router_kernel` with fused `float4` `qwen4_router_shared_f32_kernel` (`257` CTAs, `24` VGPRs).
- **Measured (`512 / 2,048 / 4,096` single-stream, 64 output):**
  - `gungnir-bench` high-acceptance MTP: native `107.8 / 102.4 tok/s` (`pp512 / pp2048`), MQ4 `122.4 / 116.0 tok/s`.
  - README prose MTP native: `64.1 / 58.2 / 58.8 tok/s` (wall `1.312 / 2.141 / 3.279 s` — beats both upstream ROCm and Strix at 2K & 4K, beats upstream ROCm at 512!).
  - README prose MTP MQ4: `61.7 / 58.9 / 68.5 tok/s` (wall `1.347 / 2.123 / 3.129 s` — `360 ms` faster than Strix and `1.29 s` faster than upstream ROCm at 4K!).
  - Warm 16-client Qwen 4: native M3 `139.7 tok/s`, M4 MQ4 `170.1 tok/s` (`+11.1 tok/s` vs `main`).

### Phase 3 — Multi-Sequence Batched Prefill (`GUNG-254`, Complete)
- **Files:** `src/engine/engine.hpp`, `src/engine/engine.hip`, `src/engine/batch.cpp`, `src/prefill/prefill.hpp`, `src/prefill/prefill.hip`, `src/qwen4/qwen4_engine.hpp`, `src/qwen4/qwen4_engine.hip`
- Added `PrefillSpan` + `batch_prefill_multi` across `Engine`, `PrefillHandle` (`prefill_run_multi`), and `Qwen4Engine` (`gather_ple_upload_multi` + shared dense/HC/MoE prefill with per-slot GDN/attention/PLE conv and batched final `head` projection).
- Updated `BatchScheduler` to pack all waiting short prompts (`≤ 64` tokens, up to `1,024` tokens total) into one shared prefill pass while keeping long prompts chunked at `prefill_chunk`.
- **Measured (16 clients, 33-token prompts, 64 output, 16 slots × 512 ctx):**
  - Qwen 3.6 M3 native: `160.6 → 189.1` burst / `190.1` sustained (`+28.5 / +27.6 tok/s`, beats Strix `182.3`), TTFT p50/p95 **`341 / 343 ms`** (vs `717 / 1,384 ms` before, and `1.9×` faster than upstream ROCm `638 ms`).
  - Qwen 3.6 M4 MQ4: `166.4 → 196.5` burst / `196.8` sustained, TTFT p50/p95 **`337 / 345 ms`**.
  - Qwen 4 M3 native: `130.9 → 177.0` warm burst / **`177.5`** sustained (beats upstream ROCm sustained `169.9` on original weights!), TTFT p50/p95 **`457 / 458 ms`** (`2.8×` faster than upstream ROCm `1,278 ms`).
  - Qwen 4 M4 MQ4: `159.0 → 204.3` warm burst / **`204.0`** sustained (beats upstream ROCm on both burst and sustained!), TTFT p50/p95 **`442 / 444 ms`**.
  - `4` and `8` clients also jumped: Qwen 3.6 M3 `118.1 / 159.3`, M4 MQ4 `130.1 / 167.3`; Qwen 4 M3 `101.3 / 138.5`, M4 MQ4 `108.6 / 154.7`.

### Phase 4 — Steady-State 16-Row Decode Kernel Overhaul (`GUNG-255`, Complete)
- **Files:** `src/quantization/m4_wmma.hpp`, `src/decode/m4_router.hpp`, `src/decode/m4_trunk.hip`, `src/qwen4/qwen4_kernels.hpp`, `src/qwen4/qwen4_engine.hip`, `tests/gpu/qwen4/qwen4_kernels_test.hip`
- `wmma_wide_kernel`: switched `Q8_0` loads to 64-bit `memcpy` and shrank LDS `partial` from `32 KiB` to `8 KiB` (`4×` CTA occupancy) while remaining bit-exact (`max KLD 0`).
- Qwen 4 16-row decode (`71.14 → 57.28 ms` GPU/step, `-13.86 ms/step`):
  - Added WMMA `16×16×16` INT8 `qwen4_q6k_wmma_kernel` (`94` VGPRs, `0` spills, `8 KiB` LDS), cutting `Q6_K` `lm_head` from `11.73 ms` to `3.31 ms` (`3.54×`, `140.9 dB` SNR).
  - Added bit-exact WMMA `hc_up_collapse_wmma_kernel` (`50–56` VGPRs, `0` spills, `10 KiB` LDS), cutting `hc_up` from `7.21 ms` to `1.99 ms` (`3.6×`).
  - Added 16-row single-read `hc_down_splitk_kernel<Type, 16>`, `qwen4_router_shared_f32_kernel<16>`, `bf16_matvec_kernel<16>`, and wide WMMA `sh_gate`/`sh_up`.
- Qwen 3.6 16-row decode:
  - Ported 0-spill 512-thread `float4` pure-read/compute/pure-write burst `replay_recur_gatednorm_quant_wide_2k` (`58` VGPRs, `0` spills, `2 KiB` LDS).
  - Added cross-batch `trunk_group_experts_kernel` + fused `trunk_moe_gu_silu_quant_kernel<12/13/14>` + `trunk_grouped_down_kernel<12/13/14>` (`0` spills), reading each unique active expert once across all 16 tokens instead of 4× per-tile.
  - Added 16-row single-read `float4` `trunk_f32_wide_kernel`, fused `trunk_router_shared_f32_kernel`, zero-spill `router_rows<8>`, and wide WMMA `SharedGate`/`SharedUp` + fused `trunk_silu_mul_quant_kernel`.
- **Measured (3-rep medians, 33-token prompts, 64 output, 16 slots × 512 ctx — beats upstream ROCm `8fc9d4a` on BOTH models even on original unrepacked weights!):**
  - Qwen 3.6 M3 native (`repack none`, `max KLD 0`, `SNR inf dB`): `1/2/4/8/16` = `59.9 / 71.5 / 130.3 / 182.2 / 235.3` burst, **`235.0`** sustained (beats upstream ROCm `218.4 / 214.5` by `+16.9 / +20.5 tok/s`; TTFT `348 / 349 ms` vs `630 / 638 ms`).
  - Qwen 3.6 M4 MQ4 (`max KLD 0`, `SNR inf dB`): `1/2/4/8/16` = `88.3 / 96.3 / 152.1 / 199.1 / 248.0` burst, **`248.0`** sustained (`+29.6 / +33.5 tok/s` vs ROCm; TTFT `344 / 341 ms`).
  - Qwen 4 M3 native (`repack none`, `max KLD 4.37e-13`, `SNR 137.9 dB`): `1/2/4/8/16` = `47.1 / 69.8 / 104.4 / 156.1 / 205.5` burst, **`205.6`** sustained (beats upstream ROCm `195.4 / 169.9` by `+10.1 / +35.7 tok/s`; TTFT `452 / 451 ms` vs `746 / 1,278 ms`).
  - Qwen 4 M4 MQ4 (`max KLD 0`, `SNR inf dB`): `1/2/4/8/16` = `65.3 / 78.1 / 115.3 / 170.7 / 216.0` burst, **`216.5`** sustained (`+20.6 / +46.6 tok/s` vs ROCm; TTFT `449 / 443 ms`).
  - All 28/28 CTests and `gungnir-batch-test --wide --mtp --long --scheduler` gates passed.

### Phase 5 — Batched Multi-Slot Speculation (`GUNG-256`, Complete)
- **Files:** `src/decode/m4_trunk.hpp`, `src/decode/m4_trunk.hip`, `src/qwen4/qwen4_engine.hpp`, `src/qwen4/qwen4_engine.hip`, `src/engine/engine.hpp`, `src/engine/engine.hip`, `src/engine/batch.cpp`, `src/engine/server.cpp`
- Added shared multi-slot speculative verification (`Engine::batch_speculate_multi`, `mk4_verify_multi` with 0-spill `float4` `replay_recur_gatednorm_quant_multi_2k` + `replay_conv_norm_multi_2k`, and `Qwen4Engine::batch_speculate_multi` with shared multi-slot snapshot pooling & `TileGraph` caching).
- Updated `BatchScheduler` to pack `2..4` speculative slots into one shared verification pass (`multi_cap`: up to `2` drafts/slot at `n=2`, `1` draft/slot at `n=3..4`, zero overhead on `n=1` or pure AR at `n=8..16`) and defaulted `gungnir-serve --mode m4 --parallel > 1` to `--speculative-slots min(4, parallel)`.
- **Measured (3-rep medians, `33 → 64`, `16 × 512`, `--speculative-slots 4`):**
  - Qwen 3.6 `M4 none`: `n=2` `71.5 → 92.5` (`+29.4%`), `n=4` `130.3 → 141.5` (`+8.6%`), `n=16` `235.3 / 235.0` (unchanged).
  - Qwen 3.6 `M4 mq4`: `n=1` `88.3`, `n=2` `96.3 → 115.0` (`+19.4%`, `2.23×` upstream ROCm), `n=4` `152.1 → 154.3` (`1.92×` upstream ROCm), `n=8` `199.1`, `n=16` `248.0 / 248.0` (unchanged).
  - Qwen 4 `M4 none`: `n=1` `50.3`, `n=2` `69.8 → 73.4` (`+5.2%`), `n=4` `104.4 → 109.2` (`+4.6%`), `n=8` `155.7`, `n=16` `205.7 / 205.3` (unchanged).
  - Qwen 4 `M4 mq4`: `n=1` `65.3`, `n=2` `78.1 → 87.7` (`+12.3%`, `1.28×` upstream ROCm), `n=4` `115.3 → 120.2` (`+4.2%`, `1.80×` upstream ROCm), `n=8` `169.5`, `n=16` `216.0 / 216.2` (unchanged).
  - Parity gates: `gungnir-batch-test --wide --mtp --scheduler` passed on both Qwen 3.6 and Qwen 4 (`AR max KLD 0`, `transition KLD=0` on Qwen 4 and `<= 1.55e-4` on Qwen 3.6).

## 4. Verification Protocol
- Build serialized via `scripts/run_build.sh -- cmake --build build -j8`.
- Correctness tests via `scripts/run_gpu.sh -- ctest --test-dir build --output-on-failure` and `gungnir-batch-test`.
- Benchmarks & profiling via `scripts/run_gpu.sh --bench` (or `--profile`) with warm interleaved ABBA against saved `main` (`1ce3f93`) and upstream ROCm `8fc9d4a`.
