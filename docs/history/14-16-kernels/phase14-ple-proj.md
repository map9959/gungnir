# GUNG-349 (Tier 1.6): Coalesced Split-K8 LDS-Staged BF16 Projections for PLE & QSA Indexer

Branch `p14-349` from `5cc2676` (`phase14-qwen4`), built with ROCm Clang 22.0.0
(`Release`, `-O3`, `gfx1151` on `map9959`). Baseline for all paired ABBA/BAAB
and `rocprofv3` measurements is the Phase 13 release build (`~/gung-p13-final/build`).

## Problem & Root Cause

In the Phase 13 baseline (`docs/audits/loom-audit-dense.md`), the decode-path BF16
projections `ple_key` (`8192 × 2048`, 33.55 MB), `ple_value` (`2048 × 2048`,
8.39 MB), `idx_k_proj` (`128 × 2048`, 0.52 MB × 10–15/pass), and `idx_q_proj`
(`512 × 2048`, 2.10 MB) all dispatched to the scalar `bf16_matvec_kernel<MaxT>`:

- Each wave independently strided across `k = lane * 8; k < 2048; k += 256` on a
  single row while neighboring waves accessed rows 4 KiB apart, collapsing
  sustained DRAM bandwidth to **88–91 GB/s** on `ple_key` at MTP width 3 and
  **34–44 GB/s** at C4 widths 8–16.
- A runtime `for (int t = 0; t < n_tokens; ++t)` loop inside the K loop
  prevented static unrolling and weight-load pipelining, causing `ple_key` +
  `ple_value` + `idx_k` to consume **0.655 ms/pass** at width 3, **1.143 ms/pass**
  at width 8, and **1.527 ms/pass** at width 16.

## Kernel Design (`bf16_lds_exact_kernel`)

We evaluated three candidate architectures on `gfx1151` before selecting the
final kernel:

1. **Coalesced Split-K=8 BF16 WMMA (Loom `@qsa_index_dot_coal_dyn` topology):**
   - Pure BF16-input 1-barrier WMMA hits 211–215 GB/s on `ple_key` across
     widths 1–16, while inline FP32→BF16 conversion adds overhead (177–190 GB/s
     single-pass, 145–152 GB/s dual-BF16 `hi+lo` split).
   - Rounding FP32 decode activations (`d_ple_emb`, `d_mixed`) to BF16 or using
     different reduction trees between narrow (`T = 1..4`) and wide (`T = 5..16`)
     paths perturbs layer-1 MoE routing boundaries (failing the strict 0-KL
     frozen M4 essay and `gungnir-batch-test --mtp --wide` parity gates).
2. **Coalesced Split-K=8 direct-register FP32×BF16 reduction:**
   - Hits 215–223 GB/s at `T = 1..4` and 200 GB/s at `T = 8`, but changes FP32
     summation associativity by ~1–2 ULP relative to `bf16_matvec_kernel`,
     causing a borderline token flip at token 31 of the frozen M4 essay.
3. **Coalesced Split-K=8 LDS-staged exact BF16→FP32 (`bf16_lds_exact_kernel<T, RowsPerWG>`) — selected:**
   - **Phase 1 (cooperative coalesced 4 KiB/row DRAM bursts):** All waves in the
     workgroup cooperatively stream `RowsPerWG` full 2048-element BF16 rows into
     LDS via 100%-coalesced 512 B `uint4` bursts (`RowsPerWG = 4`, 128 threads,
     16 KiB LDS, 4 WGs/CU for `T = 1..8`; `RowsPerWG = 8`, 256 threads,
     32 KiB LDS, 2 WGs/CU for `T = 9..16`).
   - **Phase 2 (0-ULP exact reduction & L1D activation broadcast):** After one
     `__syncthreads()`, each wave owns one row from LDS and executes the exact
     `k = sl * 256 + lane * 8` FP32 FMA sequence and `q4_wave_sum` butterfly as
     `bf16_matvec_kernel`. All waves in the workgroup read identical `x[t, k]`
     slices simultaneously (4×–8× L1D broadcast reuse). Static width dispatch
     `T ∈ {1..16}` eliminates runtime `t < n_tokens` branches; `sl` is unrolled
     for `T ≤ 3` (overlapping LDS/L1 loads without spilling) and kept
     `#pragma unroll 1` for `T ≥ 4` to cap VGPR usage.
   - Preserves **0-ULP bitwise identity** with `bf16_matvec_kernel` across every
     width `1..16` (and multi-tile `> 16`) with zero extra workspace or cast
     launches and full HIP graph compatibility.

## Implementation Summary

- `src/qwen4/qwen4_kernels.hpp`: Added `bf16_lds_exact_kernel<T, RowsPerWG>`,
  `launch_bf16_lds_exact<T>`, and `dispatch_bf16_projection` (keeping
  `bf16_matvec_kernel` as the scalar fallback for `w.cols != 2048` and unit-test
  reference).
- `src/qwen4/qwen4_engine.hip`: Routed `project_bf16` through
  `dispatch_bf16_projection` for `ple_key`, `ple_value`, `idx_k_proj`, and
  `idx_q_proj`.
- `tests/gpu/qwen4/qwen4_kernels_test.hip`: Added `test_bf16_splitk8_projections`
  verifying 0-ULP exactness and finiteness against `bf16_matvec_kernel` at
  widths `1..17` across shapes `{128, 131, 512, 2048, 8192} × 2048`.

## Correctness Gates

All gates passed on `map9959` (`gfx1151`):

- **GPU operator unit test (`gungnir-qwen4-kernels-test`):**
  `bf16_lds_exact (widths 1..17): worst SNR=120.0 dB max_err=0.00e+00` (0 diffs
  across all widths 1..17 and all 5 row counts including unaligned tail 131).
- **Full CTest suite (`ctest --test-dir build --output-on-failure`):**
  **36/36 passed (100%)**.
- **Frozen M4 essay oracle (`ar.gnor`, `--mode m4 --draft-vocab 65536`):**
  `{"oracle_check":true,"topk_kld":0,"max_abs_diff":0,"greedy_match":300,"greedy_total":300}`.
- **Wide batch parity (`gungnir-batch-test --mtp --wide`):**
  `PASS: isolated greedy parity` (`max KLD 7.57e-13`, `max abs error 2.86e-06`,
  `SNR 138.80 dB`), `transition depth=0..3 KLD=0 greedy=1`,
  `PASS: 8 predictors, 16 verification rows`,
  `PASS: mixed MTP slots, 2 rejected spans, AR max KLD 0`.

## Performance Results (`map9959`, `gfx1151`, 100 W PPT)

### 1. `rocprofv3` Per-Width Kernel Trace (`gungnir-verify-width 4`, ROCm 7.2.1 profiling runtime)

Median per-pass kernel durations and achieved weight-read bandwidth across the 8
timed cycles per width (A = Phase 13 baseline `bf16_matvec_kernel`, B =
`bf16_lds_exact_kernel`):

| Width | A `ple_key` (µs / GB/s) | B `ple_key` (µs / GB/s) | A `ple_val` (µs / GB/s) | B `ple_val` (µs / GB/s) | A `idx_k` sum (µs) | B `idx_k` sum (µs) | A Total (µs) | B Total (µs) | Δ (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 277.9 (120.7) | **153.7 (218.3)** | 98.9 (84.8) | **38.1 (220.4)** | 112.2 (11×) | **48.9 (11×)** | 490.1 | **246.4** | **−243.7** |
| 2 | 335.7 (100.0) | **148.1 (226.5)** | 127.7 (65.7) | **39.0 (215.2)** | 116.3 (11×) | **54.4 (11×)** | 575.6 | **240.4** | **−335.2** |
| 3 (MTP) | 380.8 (88.1) | **144.0 (233.1)** | 132.2 (63.4) | **39.7 (211.2)** | 136.9 (12×) | **62.9 (12×)** | 655.1 | **247.1** | **−408.0** |
| 4 | 426.9 (78.6) | **152.3 (220.3)** | 158.5 (52.9) | **46.0 (182.3)** | 160.3 (13×) | **73.5 (13×)** | 736.6 | **274.5** | **−462.1** |
| 8 (C4) | 766.8 (43.8) | **169.4 (198.1)** | 208.8 (40.2) | **57.8 (145.2)** | 174.7 (13×) | **71.7 (13×)** | 1,143.4 | **302.6** | **−840.8** |
| 12 | 922.2 (36.4) | **194.1 (172.9)** | 231.7 (36.2) | **73.8 (113.6)** | 228.7 (14×) | **94.3 (14×)** | 1,370.5 | **361.0** | **−1,009.5** |
| 16 | 991.1 (33.9) | **246.0 (136.4)** | 258.1 (32.5) | **91.3 (91.9)** | 287.2 (15×) | **109.8 (15×)** | 1,527.3 | **444.3** | **−1,083.0** |

### 2. `rocprofv3` Native M4 Essay Trace (300 tokens, warmup + 1 rep, 4,354 dispatches)

| Projection | Calls | A Total (ms) | A Median (µs / GB/s) | B Total (ms) | B Median (µs / GB/s) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `ple_key` (`8192×2048`) | 302 | 112.424 | 367.3 (91.4) | **44.709** | **147.2 (228.0)** | **2.51×** |
| `ple_value` (`2048×2048`) | 302 | 41.276 | 135.4 (61.9) | **12.459** | **40.0 (209.5)** | **3.31×** |
| `idx_k` (`128×2048`) | 3,750 | 41.775 | 9.9 (53.1) | **19.198** | **4.6 (114.0)** | **2.18×** |
| **Total BF16 projections** | **4,354** | **195.475** | — | **76.366** | — | **2.56× (−119.1 ms)** |

### 3. Paired 8-Leg ABBA/BAAB End-to-End Benchmarks (`A1 B1 B2 A2 B3 A3 A4 B4`)

#### `gungnir-verify-width 24` (0 major faults, 0 read bytes, identical token counts across all 8 legs)

| Width | A median ms/cycle (min–max) | B median ms/cycle (min–max) | Δ ms/cycle | Δ % |
|---:|---:|---:|---:|---:|
| 1 | 18.592 (18.582–18.596) | **18.348** (18.335–18.387) | **−0.243** | −1.31% |
| 2 | 23.837 (23.713–23.894) | **23.742** (23.486–30.874) | **−0.095** | −0.40% |
| 3 (MTP) | 28.194 (28.171–42.654) | **27.811** (27.769–27.866) | **−0.383** | −1.36% |
| 4 | 32.377 (32.359–32.655) | **31.909** (31.876–32.395) | **−0.468** | −1.45% |
| 8 (C4) | 42.528 (42.253–43.094) | **41.882** (41.624–42.911) | **−0.646** | −1.52% |
| 12 | 54.248 (53.972–54.475) | **53.231** (53.124–53.416) | **−1.017** | −1.87% |
| 16 | 65.730 (65.508–66.108) | **64.783** (64.448–64.828) | **−0.946** | −1.44% |

#### Native M4 Essay (`--mode m4 --depth 3 --draft-vocab 65536 --warmup 1 --reps 3`, 300 tokens, 151 cycles)

- **Arm A (Phase 13 baseline):** median **69.60 tok/s** (leg medians `69.123, 69.340, 69.860, 69.916`), `total_ms` median **4,371.94 ms**.
- **Arm B (`p14-349`):** median **70.84 tok/s** (leg medians `70.719, 70.820, 70.850, 70.903`), `total_ms` median **4,297.25 ms**.
- **Net gain:** **+1.24 tok/s (+1.78%)**, **−74.7 ms** total (**−0.49 ms/cycle** median, non-overlapping across all 8 legs).

## Target Check

- **MTP target (−0.25 to −0.35 ms):** Exceeded — **−0.408 ms** in `rocprofv3` at width 3, **−0.383 ms** end-to-end on `gungnir-verify-width 24` width 3, and **+1.24 tok/s** on native M4 essay.
- **C4 target (−0.70 to −0.80 ms):** Met/exceeded in kernel time — **−0.841 ms** in `rocprofv3` at width 8 (**−0.646 ms** end-to-end at width 8, **−1.017 ms** at width 12, **−0.946 ms** at width 16).
- **Accuracy:** 0-ULP bitwise exact to the scalar reference across widths 1–17; zero logit drift.
