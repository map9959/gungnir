# Phase 14 Tier 1.4 (`GUNG-347`): 1-Barrier 4-Wave-per-Stream C4 HC Up

Replaces the 65-barrier 8-wave split-K `hc_up_collapse_wmma_kernel<Type>`
(`5,265` workgroup barriers per 81-call C4 pass) with a **1-barrier,
4-wave-per-stream** block-diagonal INT8 WMMA kernel on `gfx1151` (`map9959`),
preserving **0-ULP bitwise identity** with `hc_post_up_q8_kernel` and
`hc_up_collapse_decode_kernel` across all widths `1..16` and weight formats
(`Q8_0`, `RQ8`, `MQ4`) as well as all `d_mixed` + `d_mixed_q8`/`d_mixed_d`
outputs.

Baseline commit: `5cc2676` (Phase 13 final release build on `map9959`).

## Root Cause & Design

In `5cc2676`, `hc_up_collapse_wmma_kernel<Type>` split `K = 256` across 8
waves and placed two `__syncthreads()` inside the `half (2) × stream (4) × h
(4)` loop (`65` barriers/call × `81` calls = `5,265` barriers/pass) while using
only half of each `16×16×16` INT8 WMMA's K dimension (`K = 8`) to match the
4×8-element sub-dot FP32 reduction tree of `hc_post_up_q8_kernel<1..4>`.

### 1-Barrier Block-Diagonal 4-Wave-per-Stream Kernel (`src/qwen4/qwen4_kernels.hpp`)

- **Grid & Wave Mapping:** `64` CTAs (`kDim / 32 = 64` Q8_1 output groups,
  reading `w_up` **once** from DRAM/MALL) × `256` threads (`2` half-CTAs × `4`
  waves; **1 wave per HC stream** owning `16` output features and full `K =
  256`).
- **Block-Diagonal `16×16×16` INT8 WMMA Packing (`MaxT = 8` for `T = 5..8`):**
  Packs `8` tokens × `2` 8-element sub-blocks (`h = 0, 1` in pass `hh = 0`; `h
  = 2, 3` in pass `hh = 1`) block-diagonally into a single full-K
  `v_wmma_i32_16x16x16_iu8` (`rows 0..7` hold `lo_q8[t, 0..7]` with zeros in
  `8..15`; `rows 8..15` hold zeros in `0..7` with `lo_q8[t, 8..15]`). This cuts
  WMMAs from `32 → 16` per wave, eliminates all weight shuffles (`5`
  `ds_bpermute_b32` total, solely for epilogue Q8_1 `q4_wave_max`), uses `4 KiB`
  bank-conflict-free XOR-swizzled LDS (`s_sig[4][8][32]`), `131` VGPRs, `0`
  spills, and **1 `__syncthreads()`** per call (`5,265 → 81` barriers/pass).
- **Single-Read Register-Reuse Path (`MaxT = 16` for `T = 9..16`):**
  Uses zero-duplicate half-wave weight loads (`plane = 0` loads `hh = 0`,
  `plane = 1` loads `hh = 1`) once into `w[0..7]` (`1×` DRAM traffic, avoiding
  MALL thrashing) and reuses those register-resident weights across both
  8-token halves (`8 KiB` XOR-swizzled LDS, `172` VGPRs, `0` spills, **1
  `__syncthreads()`**).
- **Exact 0-ULP Arithmetic & Fused Outputs:** Evaluates the exact 32-leaf
  XOR-tree `((t0+t4)+(t2+t6)) + ((t1+t5)+(t3+t7))` with
  `#pragma clang fp contract(off)` and collapses all 4 streams in the epilogue
  via coalesced 128 B `xn` loads and `fmaf(xn, sig, sum)`, writing `mixed`
  (optional) and fused `mixed_q8` / `mixed_d` (optional) in a single launch.

## Cold-MALL Microbenchmark Tradeoff Study (81× `8192×256` Q8_0)

Standalone cold-MALL (20 rotating weight buffers > 32 MiB MALL) timings on
`map9959`:

| Variant | Arithmetic vs `hc_post_up_q8` | VGPRs (`T=8`/`T=16`) | Barriers | `T=8` (81×) | `T=12` (81×) | `T=16` (81×) |
|---|---|---:|---:|---:|---:|---:|
| Baseline `hc_up_collapse_wmma_kernel<8>` | 0-ULP | 70 / 70 | 65 | 1.568 ms | 1.573 ms | 1.590 ms |
| **Kept: V13 (`MaxT=8` / `MaxT=16`, 64 CTAs)** | **0-ULP exact** | **131 / 172** | **1** | **1.193 ms (−0.375)** | **1.550 ms (−0.023)** | **1.556 ms (−0.034)** |
| Rejected: V12 `dim3(2,64)` for `T=9..16` | 0-ULP exact | 131 / 175 | 1 | 1.193 ms | 1.330 ms *(+0.20 ms e2e MALL thrash)* | 1.408 ms *(+0.46 ms e2e MALL thrash)* |
| Rejected: 1×32-int32-dot 16-WMMA (`79/96` VGPRs) | 147.8 dB (1 ULP) | 79 / 96 | 1 | 1.091 ms (−0.477) | 1.167 ms (−0.406) | 1.200 ms (−0.390) |

**Why the 1×32-int32-dot variant was rejected in Tier 1.4:** Although its
`13.47 µs/call` (`1.091 ms`) beats Loom's `@hc_up_s4_16f_100` (`14.03 µs/call`)
even with FP32 `xn`/`mixed` and fused Q8_1 quantization, its 1-ULP (`2.98e-8`)
difference from unchanged `hc_post_up_q8_kernel<1..4>` flipped a near-tie
router expert on `gungnir-batch-test --mtp --wide` (`KLD = 0.001227 > 1e-3`).
Keeping 0-ULP identity preserves `ar.gnor` (`300/300`, `0` KL, `0` diff) and
width-invariance (`KLD = 7.57e-13`). The remaining `~0.10–0.15 ms` (`T=8`) /
`~0.35 ms` (`T=12/16`) upside becomes directly unlockable in Tier 2 when the
unified BF16 trunk activation contract replaces the 4×8-element Q8 sub-dot
path across all widths.

## Correctness Gates

All gates executed on `map9959` (ROCm Clang 22.0.0, `gfx1151`):

- **GPU unit test (`gungnir-qwen4-kernels-test`, `test_hc_up_collapse_wmma_wide`):**
  Widths `1..16`, both `MaxT=8` (`1..8`) and `MaxT=16` (`1..16`), plus
  null-`mixed` and null-`mixed_q8` paths across `Q8_0`, `RQ8`, and `MQ4`:
  - `hc_up_collapse_wmma[Q8_0] widths 1..16`: `min_snr = 200.00 dB`, `max_err = 0.000e+00`, exact Q8 bytes (`mixed_q8`, `mixed_d`)
  - `hc_up_collapse_wmma[RQ8] widths 1..16`: `min_snr = 200.00 dB`, `max_err = 0.000e+00`, exact Q8 bytes
  - `hc_up_collapse_wmma[MQ4] widths 1..16`: `min_snr = 200.00 dB`, `max_err = 0.000e+00`, exact Q8 bytes
- **`ctest --test-dir build --output-on-failure`:** **36/36 passed** (`20.77 s`).
- **Frozen M4 essay oracle (`ar.gnor`, `--mode m4 --depth 3 --draft-vocab 65536`):**
  `{"oracle_check":true,"topk_kld":0,"max_abs_diff":0,"greedy_match":300,"greedy_total":300}`.
- **`gungnir-batch-test MODEL --mtp --wide`:**
  **PASS** (`max KLD 7.57085442e-13`, `max abs error 2.861e-06`, `SNR 138.80 dB`,
  all transitions `KLD=0`, `8 predictors, 16 verification rows`, `AR max KLD 0`).

## Performance Results (`map9959`)

### `rocprofv3` Isolated `hc_up_collapse_wmma_kernel` (`gungnir-verify-width 4`, warm reps 1–2 = 648 calls/width)

| Width | Baseline (`5cc2676`, 65 barriers) | Candidate (1 barrier, 0-ULP) | Δ 81× Median | Δ 81× Mean |
|---:|---:|---:|---:|---:|
| **8** | `19.80 µs` (`1.604 ms`) med / `21.99 µs` (`1.781 ms`) mean | **`15.36 µs` (`1.244 ms`) med / `16.84 µs` (`1.364 ms`) mean** | **`−0.360 ms` (−22.4%)** | **`−0.417 ms` (−23.4%)** |
| **12** | `20.40 µs` (`1.652 ms`) med / `25.23 µs` (`2.043 ms`) mean | **`19.32 µs` (`1.565 ms`) med / `25.13 µs` (`2.035 ms`) mean** | **`−0.087 ms` (−5.3%)** | **`−0.008 ms` (−0.4%)** |
| **16** | `21.12 µs` (`1.711 ms`) med / `24.18 µs` (`1.959 ms`) mean | **`19.52 µs` (`1.581 ms`) med / `24.43 µs` (`1.979 ms`) mean** | **`−0.130 ms` (−7.6%)** | `+0.020 ms` (+1.0%) |

Note: On quiet `verify-width`, baseline `hc_up_collapse_wmma_kernel<8>` runs at
`1.604 ms` median (`1.781 ms` mean) versus the `1.900 ms` audited in
`docs/audits/loom-audit-dense.md` under 85 W C4 HTTP load. Against the physical 2.57 MB
/ 220 GB/s DRAM roofline (`0.946 ms` for 81 calls), the `1.244 ms` median
reaches `167 GB/s` effective throughput while preserving FP32 `xn`/`mixed`,
fused Q8_1 quantization, and strict 0-ULP exactness.

### 8-Leg ABBA/BAAB (`A1 B1 B2 A2 B3 A3 A4 B4`) on `gungnir-verify-width 24`

All 8 legs × 2 warm reps (`16` warm measurements per width) produced identical
token commit counts (`unique_counts == 1`) at every width `1..16`.

| Width | Arm A (`5cc2676`, ms/cycle `[min, med, max]`) | Arm B (`p14-347`, ms/cycle `[min, med, max]`) | Median Δ |
|---:|---:|---:|---:|
| 1 | `[18.575, 18.592, 20.129]` | `[18.581, 18.600, 19.867]` | +0.008 ms (+0.04%) |
| 2 | `[23.803, 23.833, 23.866]` | `[23.811, 23.828, 23.865]` | −0.004 ms (−0.02%) |
| 3 | `[28.178, 28.211, 28.482]` | `[28.179, 28.201, 29.523]` | −0.011 ms (−0.04%) |
| 4 | `[32.370, 32.423, 32.679]` | `[32.344, 32.369, 32.416]` | −0.054 ms (−0.17%) |
| **8** | **`[42.304, 42.561, 43.010]`** | **`[42.005, 42.120, 42.364]`** | **`−0.441 ms` (−1.04%)** |
| 12 | `[53.830, 54.186, 54.328]` | `[54.186, 54.223, 54.971]` | +0.036 ms (+0.07%) |
| 16 | `[65.570, 65.763, 71.342]` | `[65.668, 65.917, 67.285]` | +0.154 ms (+0.23%) |

At C4 width 8, every Arm B leg outperformed Arm A's median (`42.005–42.364 ms`
vs `42.304–43.010 ms`; fault-free medians `42.456 → 42.110 ms`, `−0.346 ms`),
matching the `−0.360 ms` median / `−0.417 ms` mean `rocprofv3` kernel win with
zero narrow regression.
