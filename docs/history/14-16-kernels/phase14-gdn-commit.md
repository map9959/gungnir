# Phase 14 Tier 1.7: Deferred GDN Ring Commit, Graphed C4 Drafting, Async BatchScheduler & MTP Confidence Early-Stop (`GUNG-350`)

Measured on `map9959` (AMD Strix Halo `gfx1151`, ROCm Clang 22.0.0, Release, 100 W PPT, `Qwen4-35B-A3B-UD-Q4_K_XL` FP16 KV, baseline `5cc2676` / Phase 13 release build).

---

## Summary of Changes

1. **Deferred FP32 GDN Capture + 8-Slot Deferred Fold Ring + Lazy Flush (`src/qwen4/qwen4_kernels.hpp`, `src/qwen4/qwen4_engine.hip`):**
   - **Zero GDN/PLE snapshots during speculative verify:** Removed the 62.91 MB/prefix FP32 snapshot pool (`251.7–755.0 MB/pass` in C4, `440.4 MB/pass` in depth-7 DFlash2) and the `523.6 µs/stream` `qwen4_restore_snapshot_kernel` rollback path from `Qwen4Engine`. Instead, speculative verification leaves permanent `gdn_state`, `conv_hist`, and `ple_conv_hist` untouched and directs existing per-layer `qkv_gate`, `conv_out`, `beta_alpha`, and PLE `normed` outputs into compact capture slices (`~10 MiB` at `dec=4`, `~40 MiB` at `dec=16`, fitting completely inside the existing prefill workspace arena with zero extra VRAM above prefill high-water mark).
   - **Per-slot 8-slot FP32 deferred ring (`5.69 MiB/slot`) + contiguous 30-layer banks:** Each slot holds contiguous 30-layer GDN state, conv history, and an 8-slot FP32 ring sharing the 16 K-heads (`ring_k[8][16][128]`, `ring_v[8][32][128]`, `ring_gb[8][64]`, `ring_cnt[32]`). Eliminating the 63 MB/row snapshot budget allows **8 concurrent speculative predictors** (16 verification rows) within the 32 GiB GPU cap / 2 GiB reserve.
   - **Single-launch 30-layer + PLE fused commit (`qwen4_gdn_commit_fused_kernel`, 72 VGPRs, 0 spills):** Commits accepted prefixes across all 30 GDN layers and PLE in a single `dim3(4, n_spans * 30 + n_spans)` launch (`256` threads). On the fast path (`rc + committed <= 8`, 100% of essay cycles), it shifts `conv_hist` / `ple_conv_hist` and appends accepted `(k, v, g, b)` entries into the ring in **58.6 µs** median single-stream (matching Loom's 59.6 µs `gdn_commit_fused_5l`) and **124–151 µs** for 4-stream C4. On rare overflow (`rc + committed > 8`), it folds ring + accepted tokens directly into `gdn_state` in 4 passes × 4 V-cols (`float4 s[4]`) and clears `ring_cnt = 0`.
   - **Lazy ring fold & flush inside verify (`qwen4_gdn_recur_sigmoid_quant_kernel`, 80 VGPRs, 100% occupancy, 0 spills):** Folds any `rc > 0` committed ring entries in registers before advancing speculative tokens; when `!update_state && rc >= 5`, writes the folded committed base state back to `gdn_state` and clears `ring_cnt = 0`. On transition to AR (`GDNHistories` or single-stream `update_state = true`), ring entries fold automatically into `gdn_state` and clear `ring_cnt = 0`; `qwen4_gdn_ring_flush_kernel` flushes any dirty ring before `prefill_gdn_ordered`.
   - **Fused multi-span C4 GDN (`GDNMultiSpan`):** Replaces the per-span loop of `4 × 30` sequential `conv_norm` + `gdn_recur` launches (`240` launches/pass, 20% idle CUs per launch) with `dim3(64, n_spec_spans)` and `dim3(32, n_spec_spans)` concurrent launches (`60` launches/pass across all 40 CUs).

2. **Graphed C4 `draft_spans` & Async Commit Overlap (`src/qwen4/qwen4_engine.hip`):**
   - Captured multi-span dense drafting (`draft_spans`) into a dedicated 32-entry LRU graph table (`draft_graphs`), uploading all rounds' positions into `d_draft_pos` before a single `hipGraphLaunch` and batching multi-row argmax + `qwen4_scatter_draft_tokens_kernel`. Fixed `run_attention` to propagate `dev_pos_ptr` into single-span `attention_span`.
   - Removed the redundant 3rd `hipStreamSynchronize` at the end of `batch_speculate` and `batch_speculate_multi`, allowing `commit_spec_state`, `run_mtp_kv_fill`, and `save_mtp_hidden` to overlap asynchronously with host token delivery and `BatchScheduler` publication on the single FIFO GPU stream.

3. **Configurable MTP Confidence Early-Stop (`--mtp-min-prob`, `src/engine/engine.hpp`, `src/qwen4/qwen4_kernels.hpp`, `src/qwen4/qwen4_engine.hip`, `bench/gungnir_bench.cpp`, `src/engine/server.cpp`, `bench/verify_width.cpp`):**
   - Added template `<bool ComputeProb>` online-softmax probability computation to `qwen4_argmax_stage1_kernel` / `qwen4_argmax_stage2_kernel` (zero overhead when `ComputeProb == false`).
   - Added `EngineConfig::mtp_min_prob` (default `0.0f`, CLI `--mtp-min-prob P` in `[0, 1]`) for both single-stream (`run_mtp_chain` with per-step graphed `draft_step[3]`/`draft_step_qsa[3]`) and multi-stream (`draft_spans` per-round graphed early-stop + span compaction). Following Loom's contract, a low-confidence token is still proposed while subsequent neural rounds for that span are skipped.

---

## Correctness Gates

All gates executed against `Qwen4-35B-A3B-UD-Q4_K_XL` and `Qwen3.6-35B-A3B-UD-Q4_K_XL` via `scripts/run_gpu.sh`:

| Gate | Result |
|---|---|
| `ctest --test-dir build --output-on-failure` | **36/36 passed** (`20.78 s`) |
| `gungnir-qwen4-kernels-test` (`test_deferred_gdn_commit`: 1..8 rejected spans, lazy flush, overflow flush, 4-slot `GDNMultiSpan`, AR `GDNHistories` transition, PLE commit) | **0-ULP PASS** (bit-identical to snapshot/rollback) |
| `gungnir-qwen4-kernels-test` (`test_argmax_prob`: 65,536 vocab × 4 rows) | **PASS** (`< 1e-5` vs FP64 softmax) |
| Frozen M4 essay oracle (300 tok, `--mtp-min-prob 0.0`) | **300/300 greedy match, `topk_kld = 0`, `max_abs_diff = 0`** |
| Frozen M4 essay oracle (300 tok, `--mtp-min-prob 0.85`) | **300/300 greedy match, `topk_kld = 0`, `max_abs_diff = 0`** |
| Frozen M4 essay oracle (300 tok, DFlash2 hybrid depth 7) | **300/300 greedy match, `topk_kld = 0`, `max_abs_diff = 0`** |
| Qwen4 `gungnir-batch-test --mtp --wide` | **PASS** (8 predictors, 16 verify rows, mixed MTP, AR max KLD `0`) |
| Qwen4 `gungnir-batch-test --mtp --wide --scheduler` | **PASS** (stalled reader, cancellation, reuse, drafts `121/45`) |
| Qwen4 `gungnir-batch-test --mtp --long` | **PASS** (mixed QSA threshold max KLD `0`, 4 sparse pooled block rollbacks, 7 rejected spans) |
| Qwen3.6 `gungnir-batch-test --mtp --wide` + `--scheduler` | **PASS** (AR max KLD `0`, drafts `100/41`) |

---

## Performance Results (Interleaved ABBA/BAAB vs. Phase 13 Baseline)

### 1. `gungnir-verify-width 24` (Warm Reps 1–2 Median Across Interleaved A1/B1/B2/A2 + C1 `min_prob=0.85`)

| Width (Slots × Rows) | Baseline ms/cyc | Candidate ms/cyc | Δ ms/cyc | Baseline tok/s | Candidate tok/s | Gain | `min_prob=0.85` ms/cyc | `min_prob=0.85` tok/s | `min_prob=0.85` Gain | Commits (A/B/C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 (1×1) | 18.586 | 18.553 | −0.033 | 53.80 | 53.90 | +0.18% | 18.551 | 53.90 | +0.19% | 24 / 24 / 24 |
| 2 (1×2) | 23.861 | 23.343 | **−0.517** | 73.34 | 74.97 | **+2.22%** | 23.279 | 75.17 | +2.50% | 42 / 42 / 42 |
| 3 (1×3) | 28.200 | 27.285 | **−0.915** | 70.92 | 73.30 | **+3.35%** | **25.291** | **79.08** | **+11.50%** | 48 / 48 / 48 |
| 4 (1×4) | 32.389 | 31.086 | **−1.302** | 66.90 | 69.70 | **+4.19%** | **26.860** | **79.12** | **+18.27%** | 52 / 52 / 51 |
| 8 (4×2 C4) | 42.481 | **40.274** | **−2.207** | 163.80 | **172.77** | **+5.48%** | 40.322 | 172.57 | +5.36% | 167 / 167 / 167 |
| 12 (4×3 C4) | 54.267 | **49.740** | **−4.527** | 152.03 | **165.86** | **+9.10%** | **46.052** | **176.44** | **+16.06%** | 198 / 198 / 195 |
| 16 (4×4 C4) | 65.725 | **59.476** | **−6.249** | 143.91 | **159.03** | **+10.51%** | **49.292** | **170.75** | **+18.65%** | 227 / 227 / 202 |

- At C4 width-8 (4×2), deferred GDN ring commit + `GDNMultiSpan` + graphed `draft_spans` + removing Sync #3 saves **−2.21 ms/cycle (+5.48%, 163.80 → 172.77 tok/s)** with identical commits (`167/167`).
- With `--mtp-min-prob 0.85`, C4 width-12 (`4×3`) reaches **176.44 tok/s** (**+16.06%** vs. baseline width-12, and **+7.7%** above baseline width-8!) while preserving `195/198` commits and exact greedy parity.

### 2. Native 300-Token Essay (`gungnir-bench --mode m4 --depth 3 --draft-vocab 65536 --warmup 1 --reps 3`)

| Arm | Decode tok/s (Range) | Wall ms/cyc | `draft_ms`/cyc | `verify_ms`/cyc | Cycles | Drafted / Accepted |
|---|---:|---:|---:|---:|---:|---:|
| Baseline A1 (`p13-final`) | 69.90 (69.80–69.92) | 28.327 | 2.515 | 25.801 | 151 | 307 / 148 (48.2%) |
| Baseline A2 (`p13-final`) | 69.88 (69.51–69.91) | 28.335 | 2.517 | 25.807 | 151 | 307 / 148 (48.2%) |
| **Candidate B1 (`min_prob=0`)** | **72.25** (71.72–72.26) | **27.405** | **2.223** | **25.170** | 151 | 307 / 148 (48.2%) |
| **Candidate B2 (`min_prob=0`)** | **72.22** (71.80–72.24) | **27.417** | **2.224** | **25.182** | 151 | 307 / 148 (48.2%) |
| Candidate C1 (`min_prob=0.85`) | 70.43 (70.33–70.45) | 26.868 | 2.094 | 24.765 | 158 | 299 / 141 (47.2%) |

- Single-stream default MTP improves by **−0.920 ms/cycle (`69.89 → 72.24 tok/s`, `+3.36%`)** on identical 151 cycles (`307` drafted, `148` accepted): **−0.628 ms/cycle** in `verify_ms` (eliminating 63 MB/prefix FP32 snapshot MALL pollution) and **−0.292 ms/cycle** in `draft_ms` (replacing 92× `523.6 µs` `restore_snapshot` with 150× `58.6 µs` `gdn_commit_fused`).
- On single-stream `generate_mtp`, `--mtp-min-prob 0.85` lowers per-cycle cost to `26.87 ms/cycle` and cuts drafted tokens (`307 → 299`), while `DraftDepth` EMA hysteresis (`min_prob=0` default) remains higher aggregate throughput (`72.24` vs `70.43 tok/s`) because it keeps 7 extra accepted tokens (`151` vs `158` passes). On fixed-width / multi-stream C4 (`width 3/4/12/16`), `--mtp-min-prob 0.85` delivers **+11.5% to +18.7%** gains.

---

## `rocprofv3` Kernel Trace Breakdown

Measured with `rocprofv3 --kernel-trace --stats` (ROCm 7.2.1 profiling runtime):

| Kernel | Baseline (p13-final) | Candidate (p14-350) | Notes |
|---|---:|---:|---|
| **Essay (151 cycles, 1 stream):** | | | |
| `qwen4_restore_snapshot_kernel` | **48.27 ms** (92 calls, **523.6 µs** med, 16 VGPR) | **0.00 ms** (0 calls) | Eliminated |
| `qwen4_gdn_commit_fused_kernel` | — | **8.77 ms** (150 calls, **58.6 µs** med, 72 VGPR, 0 spill) | **8.9× faster** per call than rollback; 0 overflow flushes |
| `ple_dilated_conv_add_kernel` | 0.60 ms (152 calls, 3.88 µs med) | **0.51 ms** (152 calls, 3.24 µs med) | No PLE snapshot writes |
| Subsequent MoE + Q8 verify kernels (`moe_gu`, `grouped_proj`, `q8_gemv`) | — | **−99.2 ms total** across 151 cycles | Eliminated 63 MB/prefix dirty MALL snapshot traffic |
| **Verify-Width 4 (all widths 1..16, 3 reps):** | | | |
| `qwen4_gdn_conv_norm_kernel` | 23.51 ms (5,760 calls) | **12.24 ms** (2,520 calls; `GDNMultiSpan`: 24 VGPR) | **−11.27 ms** (−56% launches) |
| `qwen4_gdn_recur_sigmoid_quant_kernel` | 128.56 ms (5,760 calls) | **107.28 ms** (2,520 calls; 80 VGPR, 0 spill) | **−21.28 ms** (−56% launches; 4 spans concurrent) |
| `restore_snapshot` → `gdn_commit_fused` | 37.16 ms (66 calls, 540.2 µs med) | **8.93 ms** (72 calls, **124.0 µs** mean / 151.2 µs C4 med, 72 VGPR) | **−28.23 ms** (**4.2× faster** total) |
| `argmax_stage1` + `stage2` + `scatter` | 4.71 ms (984 calls) | **4.23 ms** (624 calls) | Batched multi-row argmax inside graphed `draft_spans` |
