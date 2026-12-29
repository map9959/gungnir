# Phase 14 — Tier 1.3: BF16-Exact In-Place Router Pack & Fused Top-8/Grouping (GUNG-346)

Zero-ULP exact router optimization on AMD Strix Halo (`gfx1151`, `map9959`, 40 CUs,
100 W PPT, ROCm Clang 22.0.0) against baseline `5cc2676` (`~/gung-p13-final/build`).

## Summary

- **Load-time BF16-exact verification & in-place packing (`0-ULP`):** Every layer's
  `ffn_gate_inp.weight` (`256 × 2048` F32) and `ffn_gate_inp_shexp.weight`
  (`1 × 2048` F32) is verified on host at load time to confirm every element has zero
  low 16 mantissa bits (`(bits & 0xFFFFu) == 0u`). When both tensors in a layer are
  BF16-exact (all 82/82 tensors in Qwen4-35B-A3B-UD-Q4_K_XL and all 80/80 F32 + 2/2
  native BF16 tensors in Qwen3.6-35B-A3B-UD-Q4_K_XL), they are packed in-place inside
  the existing shard-0 GPU weight bank to `GGML_TYPE_BF16` (`30`) with zero extra GPU
  memory, halving router weight traffic from **83.9 MB → 41.9 MB/pass**. If any
  element has a non-zero low 16 bit, packing is skipped and the layer falls back
  safely to F32.
- **Fused 0-ULP BF16 router + shared gate + top-8 + grouping (`qwen4_router_bf16_fused_kernel`):**
  - Issues all four coalesced 256 B/wave `uint2` weight loads (`1,024 B/wave` = full
    4 KiB row) back-to-back up front in pure VGPRs (`0` scratch bytes, `36–99` VGPRs
    across `M = 1..16`), unpacks bit-exact to FP32 via `w << 16` / `w & 0xFFFF0000u`,
    and accumulates against full FP32 activations in the exact same 128-thread FMA +
    `q4_wave_sum` + `(s0+s1)+(s2+s3)` reduction tree as
    `qwen4_router_shared_f32_kernel`.
  - Uses an agent-scoped release fence + `ACQ_REL` self-resetting atomic arrival
    counter (HIP-graph safe) so the last-arriving workgroup immediately executes
    bit-exact `route_wave_impl<true>` (coherent L2 reads) and `group_rows_with_scratch`
    in LDS (`BlockThreads = 256`, `129` WGs for `M = 1..8`; `BlockThreads = 512`, `65`
    WGs for `M = 9..16` — 1-pass wave-parallel top-8 across all `M = 1..16`).
  - Eliminates 40 separate `route_and_group` / `qwen4_route_kernel` dispatches per
    pass at `M = 1..8` and 80 separate `qwen4_route_kernel` + `group_experts`
    dispatches per pass at `M = 9..16`.
- **Prefill parity & bandwidth cut:** `lw.router` automatically routes through
  `narrow_prefill<30>` / `dense_bf16_wmma_*<30>`, and `lw.shared_router` dispatches
  bit-exact `prefill_fast::shared_router_dot_bf16_kernel`.

## Correctness Gates

All correctness gates passed with bit-exact / zero-KL parity:

1. **GPU unit test (`gungnir-qwen4-kernels-test`):**
   - Widths `1..16` (both `DoGroup = false` and `DoGroup = true`, alternating
     back-to-back inputs `x1` / `x2` to verify counter reset and GL0/GL2 coherency):
     **0-ULP bit-exact (`std::memcmp == 0`)** logits, shared gate, top-8 IDs, and
     normalized weights vs. F32 control, plus complete `ExpertGroups` validation.
   - Non-BF16-exact fallback test: single corrupted low bit in either `ffn_gate_inp`
     (`0x0001u`) or `ffn_gate_inp_shexp` (`0x8000u`) refuses packing, preserves
     `type == GGML_TYPE_F32`, and leaves device weights unmodified.
   - Prefill `shared_router_dot_bf16_kernel` matches F32 `shared_router_dot_kernel`
     bit-for-bit.
2. **Full test suite (`ctest --test-dir build --output-on-failure`):** **36/36 passed**.
3. **Frozen M4 essay oracle (`../gung-p9-norm/ar.gnor`, 300 tokens):**
   `{"oracle_check":true,"topk_kld":0,"max_abs_diff":0,"greedy_match":300,"greedy_total":300}`.
4. **Prefill oracles (`-35-512.gnor`, `q36-512.gnor`):**
   Both `{"oracle_check":true,"topk_kld":0,"max_abs_diff":0,"greedy_match":64,"greedy_total":64}`.
5. **Wide & mixed batch test (`gungnir-batch-test --mtp --wide`):**
   `PASS: isolated greedy parity` (`max KLD 7.57e-13`, `SNR 138.80 dB`),
   `transition depth=0..3 KLD=0 greedy=1`,
   `PASS: 8 predictors, 16 verification rows`,
   `PASS: mixed MTP slots, 2 rejected spans, AR max KLD 0`.

## Paired ABBA/BAAB Performance (`map9959`, `gfx1151`, 100 W PPT)

Baseline **A**: `~/gung-p13-final/build` (`5cc2676`).
Candidate **B**: `p14-346` build.
All benchmarks executed under `scripts/run_gpu.sh --bench --wait 7200` in interleaved
`A1 B1 B2 A2 B3 A3 A4 B4` order.

### 1. `gungnir-verify-width 24` (8 warm reps/arm, 0 major faults, identical commits)

| Width | Baseline median ms/cycle `[min..max]` | Candidate median ms/cycle `[min..max]` | Δ ms/cycle | Speedup |
|---:|---:|---:|---:|---:|
| **1** | 18.599 `[18.590..44.862]` | **18.036** `[18.024..18.047]` | **−0.562** | **+3.12%** |
| **2** | 23.851 `[23.800..23.896]` | **23.276** `[23.239..23.298]` | **−0.575** | **+2.47%** |
| **3** | 28.230 `[28.171..28.440]` | **27.584** `[27.574..27.647]` | **−0.645** | **+2.34%** |
| **4** | 32.385 `[32.347..33.393]` | **31.731** `[31.693..32.402]` | **−0.654** | **+2.06%** |
| **8** | 42.460 `[42.272..42.868]` | **41.825** `[41.701..42.107]` | **−0.636** | **+1.52%** |
| **12** | 54.208 `[54.080..54.546]` | **53.472** `[53.374..53.588]` | **−0.736** | **+1.38%** |
| **16** | 66.037 `[65.472..69.012]` | **64.901** `[64.689..65.310]` | **−1.136** | **+1.75%** |

### 2. Native Printing-Press Essay (300 tokens, `warmup=1`, `reps=3`)

| Workload | Baseline median `[legs]` | Candidate median `[legs]` | Δ |
|---|---|---|---|
| **MTP-3 (`--mode m4 --depth 3 --draft-vocab 65536`, 151 cycles, 148 accepted)** | **69.887 tok/s** `[69.489, 69.930, 69.925, 69.849]` (`4,355.1 ms`, TTFT `75.83 ms`) | **71.446 tok/s** `[71.469, 71.399, 71.449, 71.443]` (`4,260.3 ms`, TTFT `75.37 ms`) | **+1.559 tok/s (+2.23%)**, **−94.8 ms (−0.628 ms/cycle)** |
| **AR (`--mode m3`)** | **54.068 tok/s** `[54.061, 54.075]` (`5,602.8 ms`) | **55.777 tok/s** `[55.756, 55.797]` (`5,432.8 ms`) | **+1.709 tok/s (+3.16%)**, **−169.9 ms (−0.566 ms/tok)** |

## `rocprofv3` Router Kernel Time (ROCm 7.2.1 profiling runtime)

### Essay MTP-3 (64 output tokens, `warmup=1`, `reps=1`)

| Router bucket | Baseline (`~/gung-p13-final`) | Candidate (`p14-346`) | Δ | Speedup |
|---|---:|---:|---:|---:|
| Grouped decode (`w=2..4`, 2,720 layer-calls = 68 passes) | `router_shared_f32<4>` 51.295 ms (18.86 µs) + `route_and_group` 18.728 ms (6.89 µs) = **70.023 ms** (1.030 ms/pass, 5,440 dispatches) | `bf16_fused<2/3/4>` **37.146 ms** (13.66 µs/call, **0.546 ms/pass**, 2,720 dispatches) | **−32.877 ms** (**−0.483 ms/pass** kernel + 2,720 fewer dispatches) | **1.89×** |
| Width-1 / MTP `blk.40` (212 calls) | `router_shared_f32<1>` 4.122 ms + `qwen4_route_kernel` 1.620 ms = **5.742 ms** (27.09 µs/call, 424 dispatches) | `bf16_fused<1>` **3.022 ms** (14.25 µs/call, 212 dispatches) | **−2.720 ms** | **1.90×** |
| **Total decode router (2,932 layer-calls)** | **75.765 ms** (5,864 dispatches) | **40.168 ms** (2,932 dispatches) | **−35.597 ms (−47.0%)** | **1.89×** |

### `gungnir-verify-width 4` (widths `1, 2, 3, 4, 8, 12, 16`)

| Router bucket | Baseline (`~/gung-p13-final`) | Candidate (`p14-346`) | Δ | Speedup |
|---|---:|---:|---:|---:|
| **All decode router kernels (3,504 layer-calls)** | `router_shared_f32<1/4/16>` 92.340 ms + `route_and_group` 13.595 ms + `qwen4_route_kernel` 11.988 ms + `group_experts` 1.623 ms = **119.545 ms** (**7,968 dispatches**) | `bf16_fused<1..16>` **60.589 ms** (**3,504 dispatches**: w1 15.63 µs, w2 13.87 µs, w3 13.24 µs, w4 13.40 µs, w8 17.77 µs, w12 22.27 µs, w16 25.68 µs) | **−58.956 ms (−49.3%)**, **−4,464 dispatches** | **1.97×** |
| **Prefill router (`narrow_prefill` + `shared_router_dot`, 1,920 calls)** | `narrow_prefill<0>` 99.306 ms + `narrow_prefill<30>` 33.272 ms + `shared_router_dot` 4.038 ms = **136.616 ms** | `narrow_prefill<30>` 105.399 ms + `shared_router_dot_bf16` 3.744 ms = **109.142 ms** | **−27.474 ms (−20.1%)** | **1.25×** |

## Design Notes & Tuning Takeaways

1. **Zero scratch spills via explicit VGPR hoisting (`w0..w3`):** An initial multi-row
   batching variant (`BatchR = 2..4`) and an array-indexed `wv[4]` variant triggered
   LLVM SROA local-memory spills (`48–740 B` scratch per thread, `256` VGPRs) at
   `M = 8..16`. Hoisting all four 256 B/wave `uint2` loads into scalar registers
   `w0..w3` with `#pragma unroll 1` on `i = 0..3` and `#pragma unroll` on `t = 0..MaxT-1`
   reduced register pressure to `36–60` VGPRs (`M = 1..8`) and `80–99` VGPRs
   (`M = 12..16`) with **0 scratch bytes** across every specialization.
2. **1-pass epilogue for `M = 9..16`:** Switching from 256 threads (8 waves, 2
   sequential `route_wave` passes) to 512 threads (16 waves, 65 WGs, 1 pass) cut
   `M = 12` from `0.735 → 0.616 ms` and `M = 16` from `0.894 → 0.783 ms` on the
   40-layer DRAM microbenchmark.
3. **Cross-CU coherency on `gfx1151`:** Every producer wave issues
   `__scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT)` before
   `__syncthreads()`, thread 0 performs an `ACQ_REL` agent-scoped atomic arrival +
   self-reset to `0`, and `route_wave_impl<true>` reads `d_router` with agent-scoped
   atomic relaxed loads (`glc`), preventing stale GL0 cache lines across consecutive
   layers and HIP graph replays.
