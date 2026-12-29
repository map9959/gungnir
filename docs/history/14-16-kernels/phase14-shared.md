# Phase 14 Tier 1.2: 128-CTA Shared Expert Gate/Up + Atomic-Epilogue Quantization (GUNG-345)

Exact (0-ULP) shared-expert gate/up + SiLU + Q8\_1 quantization kernel for
`Qwen4-35B-A3B` (`K = 2048`, `N = 512`, `T = 1..16`, weight types `Q8_0`,
`RQ8`, `MQ4`) on `gfx1151` (`map9959`), benchmarked against the Phase 13
baseline (`5cc2676`).

## Root Cause & Hypothesis

In the Phase 13 baseline (`src/qwen4/qwen4_engine.hip`), shared expert
gate/up projection took three separate decode paths, all under-utilizing the
40-CU `gfx1151` GPU or incurring extra launches:

1. **`T = 2..4` (MTP-3 / MTP-4):** `qwen4_shared_gu_silu_quant_kernel<Type>`
   launched `dim3(16, 1) × 256` threads — only **16 CTAs on 40 CUs**, leaving
   **60% of CUs idle** so each CTA could own one 32-row Q8\_1 group (`30.28 µs`
   avg/layer = `1.211 ms` per 40-layer pass, ~74 GB/s on 89.13 MB/pass).
2. **`T = 5..16` (C4 / DFlash2 width 8..16):** Fell back to three unfused
   launches (`wmma_wide_kernel` on `sh_gate` at only **32 CTAs < 40 CUs**,
   `wmma_wide_kernel` on `sh_up` at 32 CTAs reading activations a second time,
   and `qwen4_silu_mul_quant_kernel`), totaling `30.25–31.94 µs` avg/layer
   (`1.210–1.278 ms` per 40-layer pass, 120 dispatches/pass).
3. **`T = 1` (AR / MTP draft):** Already used 128-CTA
   `qwen4_shared_gu_silu_t1_kernel`, but required a second
   `qwen4_quant_f32_kernel` launch (`12.31 + 1.94 = 14.25 µs` avg/layer + 40
   extra dispatches/pass).

## Design (`qwen4_shared_gu_silu_128cta_kernel`)

Implemented in `src/qwen4/qwen4_kernels.hpp` and wired into
`Qwen4Engine::Impl::run_ffn_tile` (`src/qwen4/qwen4_engine.hip`):

- **Full-GPU 128-CTA geometry:** `128 CTAs × 128 threads` (4 wave32s/CTA,
  1 output row per wave = 512 rows, 3.2 CTAs/CU). Covers all `T = 1..16` and
  all three shared-expert weight formats (`Type = 8` Q8\_0, `100` MQ4, `101`
  RQ8) with identical `sudot4` + `q4_wave_sum` reduction order to the existing
  `T = 1..4` path (**0-ULP bit-exact** across `T = 1..16`, restoring full
  batch-invariance with `T = 1`).
- **Single-launch self-resetting atomic epilogue:** Each CTA writes its 4 F32
  SiLU×up outputs into the existing `d_sg[t * 512 + row]` scratch (2–32 KiB,
  L2-resident), issues `__scoped_atomic_thread_fence(__ATOMIC_RELEASE,
  __HIP_MEMORY_SCOPE_AGENT)` (`s_waitcnt_vscnt 0`) + `__syncthreads()`, and
  atomically increments `d_sh_done[grp]` (`16 × int` = 64 B, zero-initialized
  once at startup, HIP-graph-safe). The 8th CTA to finish a 32-row Q8\_1 group
  resets `d_sh_done[grp] = 0` and immediately quantizes the 32 L2-hot values
  via `glc` loads (`__hip_atomic_load(..., __ATOMIC_RELAXED,
  __HIP_MEMORY_SCOPE_AGENT)`) directly into `(d_sa_q8, d_sa_d)` in the same
  launch — eliminating 40 dispatches/pass at `T = 1` and 80 dispatches/pass at
  `T = 5..16`.
- **Avoiding the `gfx1151` VGPR load-serialization cliff:** ISA inspection
  showed that `#pragma unroll 2` on the outer `blk` loop pushed `T >= 8` over
  the 64-VGPR budget, causing LLVM to serialize every activation load with
  `s_waitcnt vmcnt(0)` (`1.06 ms` → `0.58 ms` at `T = 8`, `1.37 ms` → `0.64 ms`
  at `T = 12` once changed to `#pragma unroll 1`). For `MaxT = 16`, splitting
  the token accumulation into two 8-token chunks separated by
  `__builtin_amdgcn_sched_barrier(0)` cut isolated `T = 16` time from
  `1.283 ms` to `0.759 ms`.

## Correctness Gates

All gates ran on `map9959` (`gfx1151`):

- **Unit test (`gungnir-qwen4-kernels-test`):** Added
  `test_shared_gu_silu_128cta()` verifying:
  - `T = 1..16` across `Q8_0`, `RQ8`, and `MQ4` (including an all-zero token
    edge case) are **bit-exact (0-ULP)** against
    `qwen4_shared_gu_silu_quant_kernel` on every `out_q8` byte and `out_d`
    float, with all 16 arrival counters returning strictly to `0`.
  - 40 back-to-back launches with alternating gate/up matrices pass bit-exact
    (zero stale-L0 / counter race).
  - F32 SiLU×up cross-check vs unfused `m4::project_wide`: `223.4 dB` (`T=8`),
    `219.1 dB` (`T=12`), `220.2 dB` (`T=16`).
- **Full `ctest` suite:** `36/36` passed.
- **Frozen M4 oracles:**
  - Essay MTP depth 3 (`ar.gnor`): `300/300` greedy match, `topk_kld = 0`,
    `max_abs_diff = 0`.
  - Essay Hybrid DFlash2 depth 7 / width 8 (`ar.gnor`): `300/300` greedy match,
    `topk_kld = 0`, `max_abs_diff = 0`.
  - MQ4 code (`code-mq4.gnor`, MTP + Hybrid): `128/128` greedy match,
    `topk_kld = 0`, `max_abs_diff = 0`.
- **Batch integration (`gungnir-batch-test`):**
  - `--mtp --wide`: PASS (`8 predictors, 16 verification rows`,
    `AR max KLD 0`, `SNR 138.80 dB`).
  - `--mtp --four`: PASS (`max KLD 0`, `SNR inf dB`).
  - `--mtp --wide --repack mq4`: PASS (`max KLD 0`, `SNR inf dB`).

## Performance Results (`map9959`, vs Phase 13 `5cc2676`)

### 1. Isolated 40-layer Q8\_0 microbenchmark (89.13 MB weights, warm, 30 iters)

| Width `T` | Baseline (ms / 40L) | `128cta` atomic (ms / 40L) | Speedup / Δ | Achieved BW |
|---:|---:|---:|---:|---:|
| 1 | 0.589 (`t1` + `quant`) | **0.511** | −0.078 ms (1.15×) | 174.5 GB/s |
| 2 | 0.975 (16-CTA) | **0.517** | −0.458 ms (1.89×) | 172.4 GB/s |
| 3 | 1.065 (16-CTA) | **0.521** | −0.544 ms (2.04×) | 171.1 GB/s |
| 4 | 1.174 (16-CTA) | **0.530** | −0.644 ms (2.22×) | 168.2 GB/s |
| 8 | 1.020 (`2×wmma`+`silu`) | **0.581** | −0.439 ms (1.76×) | 153.5 GB/s |
| 12 | 1.011 (`2×wmma`+`silu`) | **0.636** | −0.375 ms (1.59×) | 140.2 GB/s |
| 16 | 1.035 (`2×wmma`+`silu`) | **0.759** | −0.276 ms (1.36×) | 117.4 GB/s |

### 2. Full-model `rocprofv3` shared gate/up kernel time (per 40-layer pass)

| Workload / Width | Baseline kernel(s) | Baseline avg (p50) | Candidate `128cta` avg (p50) | Δ avg / 40L |
|---|---|---:|---:|---:|
| MTP-3 essay (`T=3`) | `shared_gu_silu_quant<8>` (16-CTA) | 1.211 ms (1.050 ms) | **0.544 ms (0.504 ms)** | **−0.667 ms** (2.23×) |
| AR (`T=1`, `verify-width`) | `shared_gu_silu_t1` + `quant_f32` | 0.582 ms (0.515 ms) | **0.538 ms (0.480 ms)** | **−0.044 ms** (−40 launches) |
| Hybrid width 8 (`T=8`) | `2×wmma_wide` + `silu_mul_quant` | 1.210 ms (1.077 ms) | **0.871 ms (0.904 ms; 0.568 ms Attn)** | **−0.339 ms** (−80 launches) |
| `verify-width` (`T=12`) | `2×wmma_wide` + `silu_mul_quant` | 1.278 ms (1.128 ms) | **1.090 ms (1.059 ms; 0.616 ms Attn)** | **−0.188 ms** (−80 launches) |
| `verify-width` (`T=16`) | `2×wmma_wide` + `silu_mul_quant` | 1.278 ms (1.128 ms) | **1.173 ms (1.144 ms; 0.736 ms Attn)** | **−0.105 ms** (−80 launches) |

Note: At `T = 8..16`, `rocprofv3` trace analysis showed that clean attention
layers (`i % 4 == 3`) run at `14.2 / 15.4 / 18.4 µs` (matching the isolated
microbenchmark), while the 30 GDN layers incur `+8–10 µs` of concurrent dirty
MALL writeback traffic from the 8–16 MB of `gdn_state` + `gdn_state_bak`
snapshots written immediately prior.

### 3. Paired 8-leg ABBA/BAAB (`A1 B1 B2 A2 B3 A3 A4 B4`) — `gungnir-verify-width 24`

All 112 timed observations had `unique_counts = 1`, `major_faults = 0`, and
`read_bytes = 0`. Median `ms/cycle` (with `[min, max]`):

| Width | Arm A: Phase 13 (`ms/cycle`) | Arm B: `p14-345` (`ms/cycle`) | Δ (`ms/cycle`) | Gain |
|---:|---:|---:|---:|---:|
| 1 | 18.600 `[18.580, 19.274]` | **18.487** `[18.471, 18.502]` | **−0.114 ms** | +0.62% |
| 2 | 23.862 `[23.830, 24.005]` | **23.403** `[23.373, 29.291]` | **−0.459 ms** | +1.96% |
| 3 | 28.182 `[28.168, 28.361]` | **27.655** `[27.623, 27.762]` | **−0.527 ms** | +1.91% |
| 4 | 32.377 `[32.344, 32.599]` | **31.685** `[31.656, 32.910]` | **−0.692 ms** | +2.18% |
| 8 | 42.525 `[42.322, 43.038]` | **42.125** `[42.079, 42.304]` | **−0.400 ms** | +0.95% |
| 12 | 54.123 `[54.038, 55.380]` | **53.945** `[53.862, 54.075]` | **−0.179 ms** | +0.33% |
| 16 | 65.748 `[65.457, 66.271]` | **65.538** `[65.366, 66.022]` | **−0.210 ms** | +0.32% |

### 4. Paired 8-leg ABBA/BAAB — Native 300-token Essay (`gungnir-bench`, 3 reps/leg)

| Mode | Arm A: Phase 13 (tok/s) | Arm B: `p14-345` (tok/s) | Δ (tok/s) | Gain |
|---|---:|---:|---:|---:|
| MTP-3 (`--depth 3 --draft-vocab 65536`) | 69.961 `[69.907, 70.044]` | **71.336** `[71.319, 71.360]` | **+1.375** | **+1.97%** |
| Hybrid DFlash2 (`--depth 7`) | 68.913 `[68.907, 68.943]` | **70.158** `[69.874, 70.191]` | **+1.245** | **+1.81%** |

Every Arm B leg beat every Arm A leg with zero overlap in both modes.
