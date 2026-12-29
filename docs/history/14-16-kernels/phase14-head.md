# GUNG-348: Tier 1.5 Exact 2-Wave Cooperative LDS Q6_K Wide Target Head

Base `5cc2676` (control build from Phase 13 release `c4480aa`), branch `p14-348`,
ROCm Clang 22.0.0, Release `-O3`, `gfx1151` (`map9959`).

## Summary

Replaced the 8-wave split-K `qwen4_q6k_wmma_kernel` (3.267 ms at width 8,
127.7 GB/s) with a **2-wave/WG (64 threads, 32 vocab rows/WG, zero split-K)
double-buffered cooperative 4-lane/row LDS-staged Q6_K INT8 WMMA** kernel for
wide batches (`rows >= 5`), while keeping the fast 0-LDS narrow Q6_K GEMV
(`qwen4_q6k_gemv_kernel<1..4>`) unchanged at widths 1–4.

- **In-engine `rocprofv3` head time (warm median, full 248,320 × 2,048 = 417.18 MB):**
  - Width 8: **3.267 → 1.906 ms** (**−1.361 ms**, −41.7%, **218.9 GB/s**)
  - Width 12: **3.287 → 1.948 ms** (**−1.339 ms**, −40.7%, **214.2 GB/s**)
  - Width 16: **3.394 → 1.991 ms** (**−1.403 ms**, −41.3%, **209.5 GB/s**)
  - Widths 1–4 (narrow GEMV): **1.768 / 1.785 / 1.814 / 1.818 ms** (0.000 ms delta; zero narrow regression)
- **End-to-end ABBA/BAAB `gungnir-verify-width 24` (8 warm samples/arm, 0 faults, 0 reads):**
  - Width 8: **42.530 → 41.256 ms/cycle** (**−1.274 ms**, **163.61 → 168.66 tok/s**, +3.09%)
  - Width 12: **54.212 → 52.778 ms/cycle** (**−1.435 ms**, **152.18 → 156.32 tok/s**, +2.72%)
  - Width 16: **65.723 → 64.255 ms/cycle** (**−1.468 ms**, **143.91 → 147.20 tok/s**, +2.28%)
  - Widths 1–4: −0.010 / −0.006 / −0.037 / −0.062 ms/cycle (no narrow regression)
- **Exactness & arithmetic parity:** Preserves exact full-vocabulary Q8_1 target
  arithmetic across all widths 1–16+ (zero arithmetic shift between narrow GEMV
  and wide WMMA, zero extra FP32→BF16 cast launch, zero change to cached width-1
  M3 / held-out FP32 KL).

## Hypothesis & Design Comparison

In [the forensic audit](../../audits/loom-audit-dense.md#14-why-looms-unscreened-exact-q6_k-head-still-beats-gungnir-by-133-ms-in-c4),
the production 8-wave split-K `qwen4_q6k_wmma_kernel` (15,520 WGs × 256 threads)
reached only 127.7 GB/s (3.267 ms) on the 417.18 MB Q6_K `output.weight` because:
1. Each lane loaded its own row with 1,680 B stride and reloaded `ql` twice per
   half-superblock (`pl4` loop).
2. Cross-lane `a`/`b` and `x_d` shuffles added ~1,600 `__shfl` instructions per
   row (1,032.5 VALU/wave).
3. Eight waves per WG split K across 8 superblocks with an 8 KiB reduction LDS
   and barrier.

Following the 2-wave/WG (64 threads, 32 vocab rows/WG, 16 rows/wave, zero
split-K) cooperative 4-lane/row LDS-staging topology from `@head_q6_k_wmma_m16`,
each wave owns 16 vocabulary rows across full `K = 2,048` in two 8-row passes:
4 lanes per row issue coalesced 8-byte `global_load_b64` bursts for `ql0`,
`ql1`, and `qh` (reading each byte exactly once per half-superblock), unpack
the 6-bit codes in packed 32-bit words, and stage them into bank-conflict-free
padded LDS (`stride % 32 == 4` dwords for 16-byte `ds_read_b128` WMMA loads).

We screened three 2-wave cooperative 4-lane/row LDS implementations head-to-head
on the full 248,320 × 2,048 shape (isolated warm median of 4 interleaved runs,
ms/projection):

| Width | Baseline (Q8 GEMV / 8w split-K) | 2w LDS BF16 WMMA (+cast) | 2w LDS INT8 WMMA (1-buf) | **2w LDS INT8 WMMA (2-buf, kept)** |
|---:|---:|---:|---:|---:|
| 1 | 1.782 | 2.027 | 1.999 | 1.836 |
| 2 | 1.813 | 2.053 | 2.013 | 1.855 |
| 3 | 1.820 | 2.049 | 2.017 | 1.855 |
| 4 | 1.876 | 2.052 | 2.026 | 1.868 |
| 5 | 2.935 | 2.055 | 2.035 | **1.874** |
| 6 | 2.946 | 2.060 | 2.047 | **1.885** |
| 8 | 2.980 | 2.081 | 2.061 | **1.911** |
| 12 | 3.023 | 2.141 | 2.087 | **1.948** |
| 16 | 3.062 | 2.171 | 2.119 | **1.981** |

*(Note: an unspecialized single-buffer BF16 variant with overlapped `p0`/`p1`
loads reached 1.984 ms at width 8 / 2.051 ms at width 16 at 105 VGPRs, still
0.073 ms behind the double-buffered INT8 variant.)*

Why the **double-buffered 2-wave cooperative LDS INT8 WMMA** kernel won on both
speed and exactness:

1. **Half LDS footprint enables double-buffering at high occupancy:** Unpacked
   `int8_t` codes (`q6 - 32` in `[-32, +31]`, 3 integer bit-ops per 4 weights)
   use `32 × 144 B = 4,608 B` per half-SB buffer versus `8,704 B` for BF16.
   Double-buffering `lds_b[2][32][144]`, `lds_sc[2][32][9]`, and
   `lds_xd[2][16][5]` totals **12,160 B** (5 WGs/CU = 10 waves/CU on 64 KiB
   LDS/CU), cutting barriers in half (1 `__syncthreads()` per half-SB instead
   of 2) and overlapping the next half-SB's global weight loads directly with
   the current half-SB's WMMA loop (peeled loop with zero branches).
2. **2× WMMA throughput & half L1 activation/LDS read traffic:**
   `v_wmma_i32_16x16x16_iu8` runs at twice the issue rate of BF16 WMMA on
   `gfx1151`, reads 16 B per fragment instead of 32 B, and pairs each two
   16-element sub-blocks per 32-element Q8_1 scale `x_d` staged conflict-free
   in `lds_xd`. Specializing `Wide16 = false` (`rows <= 8`, 4 accumulators) vs
   `Wide16 = true` (`rows >= 9`, 8 accumulators) cuts epilogue VALU in half at
   width 8.
3. **Zero arithmetic shift & drop-in dispatch:** Consumes the existing Q8_1
   activations `(x_q8, x_d)` directly with zero cast launch, matching narrow
   `qwen4_q6k_gemv_kernel<1..4>` to **135.3 dB SNR** across all 248,320 rows.
   `project_dense` dispatches `dispatch_q6k_wmma` for any `w.type == 14 && rows > 4`
   (including `rows > 16` via `grid.y = (n_tokens + 15) / 16`), accelerating both
   `target_head` and wide Q6_K draft heads without altering width-1 cached M3 or
   held-out FP32 KL.

### Code Object Metadata (`libgungnir_qwen4.so`)

Extracted via `llvm-readobj --notes` on the `gfx1151` code object:

| Kernel | WG size | LDS (B) | VGPRs | SGPRs | Spills / Private B |
|---|---:|---:|---:|---:|---:|
| Baseline `qwen4_q6k_wmma_kernel` | 256 (8w) | 8,192 | 94 | 23 | 0 / 0 |
| New `qwen4_q6k_wmma_kernel<false>` (`rows <= 8`) | 64 (2w) | 12,160 | 85 | 23 | 0 / 0 |
| New `qwen4_q6k_wmma_kernel<true>` (`rows >= 9`) | 64 (2w) | 12,160 | 93 | 23 | 0 / 0 |

## Correctness Gates

1. **Dedicated GPU operator test (`ctest -R qwen4-q6k-head`):**
   Tests shapes `19 × 256` (partial tile + 1-ULP half-scale near-tie), `37 × 256`
   (partial tile), and full `248,320 × 2,048` across widths `1..17` (including
   zero query and second `grid.y` tile at 17) against an independent scalar
   Q6_K `double` reference and narrow `qwen4_q6k_gemv_kernel`:
   - `19 × 256`: `2w LDS WMMA vs Q6_K double` rel L2 `5.86e-8`, **SNR 144.649 dB**, max `2.92e-7`; vs narrow GEMV **141.063 dB**
   - `37 × 256`: `2w LDS WMMA vs Q6_K double` rel L2 `6.00e-8`, **SNR 144.436 dB**, max `3.49e-7`; vs narrow GEMV **140.795 dB**
   - `248,320 × 2,048`: `2w LDS WMMA vs Q6_K double` rel L2 `1.48e-7`, **SNR 136.621 dB**, max `6.79e-6`; vs narrow GEMV rel L2 `1.71e-7`, **SNR 135.319 dB**, max `6.68e-6`
   - 100% bit-exact width consistency (`n = 1` vs `n = 2..17`) and 100% argmax match across every width and shape.
2. **Full CTest suite:** **37/37 passed** (including `qwen4-kernels` and `qwen4-q6k-head`).
3. **Frozen M4 essay oracle (300 tokens):**
   `{"oracle_check":true,"topk_kld":0,"max_abs_diff":0,"greedy_match":300,"greedy_total":300}`.
4. **`gungnir-batch-test --mtp --wide`:**
   `PASS: isolated greedy parity` (`max KLD 2.29e-12`, `max abs error 4.77e-6`,
   `SNR 136.44 dB`), `transition depth=0..3 KLD=0 greedy=1`,
   `PASS: 8 predictors, 16 verification rows`,
   `PASS: mixed MTP slots, 2 rejected spans, AR max KLD 0`.
5. **Held-out FP32 KL:** Narrow width-1/AR path (`qwen4_q6k_gemv_kernel<1>`) is
   completely unchanged and wide Q8_1 arithmetic matches narrow GEMV to 135.3 dB
   SNR; cached width-1 M3 scores are invariant.

## End-to-End & Profiled Benchmarks

### ABBA / BAAB `gungnir-verify-width 24`

Interleaved 8-leg sweep (`A1 B1 B2 A2 B3 A3 A4 B4`) under a single
`scripts/run_gpu.sh --bench` lock on Qwen4-35B-A3B-UD-Q4_K_XL (4 predictors,
capacity 1024, 65,536 draft shortlist). Discard rep 0 per leg; 8 warm samples
per width per arm. **Zero major page faults and zero read bytes** across all
112 warm observations; **100% identical commit sequences** (`24 / 42 / 48 / 52 /
167 / 198 / 227`) across all 8 legs and all 7 widths.

| Width | A: Baseline ms/cycle [min–max] | B: Tier 1.5 ms/cycle [min–max] | Delta | A → B tok/s (median) |
|---:|---:|---:|---:|---:|
| 1 | 18.589 [18.575–18.602] | 18.579 [18.561–19.079] | −0.010 ms | 53.80 → 53.82 |
| 2 | 23.844 [23.743–23.854] | 23.838 [23.819–23.865] | −0.006 ms | 73.39 → 73.41 |
| 3 | 28.219 [28.166–28.529] | 28.182 [28.175–28.201] | −0.037 ms | 70.87 → 70.97 |
| 4 | 32.384 [32.346–32.545] | 32.322 [32.309–32.338] | −0.062 ms | 66.91 → 67.03 |
| **8** | **42.530** [42.283–43.033] | **41.256** [41.124–41.960] | **−1.274 ms** | **163.61 → 168.66 (+3.09%)** |
| **12** | **54.212** [54.142–56.800] | **52.778** [52.713–52.926] | **−1.435 ms** | **152.18 → 156.32 (+2.72%)** |
| **16** | **65.723** [65.581–66.181] | **64.255** [64.057–67.635] | **−1.468 ms** | **143.91 → 147.20 (+2.28%)** |

### `rocprofv3` Kernel Trace (`gungnir-verify-width 8`, 16 warm calls/width)

Collected with ROCm 7.2.1 profiling runtime (`rocprofv3 --kernel-trace --stats`).
Full-vocabulary (`248,320 × 2,048`, 417.18 MB) head projection times:

| Width | Kernel | A: Baseline med [min–max] | B: Tier 1.5 med [min–max] | Delta | Achieved BW |
|---:|---|---:|---:|---:|---:|
| 1 | `qwen4_q6k_gemv_kernel<1>` | 1.768 [1.766–1.826] ms | 1.768 [1.767–1.884] ms | 0.000 ms | 235.9 GB/s |
| 2 | `qwen4_q6k_gemv_kernel<2>` | 1.786 [1.783–1.801] ms | 1.785 [1.782–1.802] ms | −0.001 ms | 233.7 GB/s |
| 3 | `qwen4_q6k_gemv_kernel<3>` | 1.815 [1.798–1.819] ms | 1.814 [1.798–1.836] ms | −0.001 ms | 229.9 GB/s |
| 4 | `qwen4_q6k_gemv_kernel<4>` | 1.818 [1.816–1.820] ms | 1.818 [1.817–1.820] ms | 0.000 ms | 229.5 GB/s |
| **8** | `qwen4_q6k_wmma_kernel<false>` | **3.267** [2.786–3.300] ms | **1.906** [1.899–1.918] ms | **−1.361 ms** | **218.9 GB/s** |
| **12** | `qwen4_q6k_wmma_kernel<true>` | **3.287** [2.875–3.315] ms | **1.948** [1.944–1.991] ms | **−1.339 ms** | **214.2 GB/s** |
| **16** | `qwen4_q6k_wmma_kernel<true>` | **3.394** [3.008–3.412] ms | **1.991** [1.984–1.998] ms | **−1.403 ms** | **209.5 GB/s** |

## Reproduction

```sh
scripts/run_build.sh -- cmake --build build -j
scripts/run_build.sh -- cmake --build build --target gungnir-verify-width -j
scripts/run_gpu.sh -- ctest --test-dir build --output-on-failure
scripts/run_gpu.sh -- build/gungnir-bench --model "$MODEL" --mode m4 \
  --draft-vocab 65536 --check-oracle "$ESSAY_ORACLE"
scripts/run_gpu.sh -- build/gungnir-batch-test "$MODEL" --mtp --wide
scripts/run_gpu.sh --bench -- bash -ec '
  for leg in A1 B1 B2 A2 B3 A3 A4 B4; do
    bin=build; [[ $leg == A* ]] && bin=$1
    LD_LIBRARY_PATH="$bin" "$bin/gungnir-verify-width" "$2" 24 > "width-$leg.json"
  done' _ "$BASE" "$MODEL"
```
