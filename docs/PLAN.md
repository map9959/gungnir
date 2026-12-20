# Gungnir v2 Plan: Standalone C++/HIP Megakernel Engine for `gfx1151`

> **Archival boundary:** The pre-rewrite repository (including the `tools/optimization/` harness, `src/experimental/` probes, `llama.cpp` `4e0d9177` bridges, unit-test suites, and historical reports) is preserved intact at git tag **`archive/pre-standalone-rewrite`** (`97a56e5`).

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
  PLAN.md                # This roadmap
  architecture/
    inference-performance.md   # Strix Halo bandwidth math and empirical lessons
```

---

## 3. Execution Phases

### Phase 1 — Teardown & Clean Standalone Build (Done in Place)
- [x] Archive pre-rewrite state at git tag `archive/pre-standalone-rewrite` (`97a56e5`).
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
- [x] **RDNA 3.5 WMMA Flash Attention (`D=256`, `src/prefill/flash_attention.hip`):** Replaced scalar FA with FP16 WMMA `BQ=32, BKV=32` (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, 28.5 KiB LDS < 32 KiB → 2 CTAs/CU under 64 KiB cap): `attn` dropped `18.1 ms → 5.6 ms` at `pp512` and `~200 ms → 50.8 ms` at `pp2048`.
- [x] **Tiled Quantized Prefill GEMM & Routed MoE (`src/prefill/prefill_wmma.hpp`, `src/prefill/prefill.hip`):** Upgraded microbatching to `ub = 2048`, added native RDNA 3.5 **INT8 WMMA** (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`, 5.6 KiB LDS) for `Q8_0` dense projections, adaptive `64×32` / `64×64` BF16 WMMA routed MoE with 1-pass GPU histogram/tile-list, and batched router/combine kernels.
- [x] **Persistent-State WY-Chunked WMMA GDN Prefill (`src/prefill/prefill_gdn.hip`):** Added parallel 2D causal conv1d + persistent-state `C=16` FP16 WMMA WY-chunked scan with 0-barrier 1-wave 16×16 inversion (`gdn` dropped `68.4 ms → 28.6 ms` at `pp512`, `200.9 ms → 126.6 ms` at `pp2048`).
- [x] **In-Megakernel Split-KV GQA Decode Attention (`src/decode/megakernel.hip`):** Added single-launch split-KV 8:1 GQA online-softmax attention for `pos >= 256` (`max_abs <= 4.7e-6`, `51.3 us` at `pos=2047`), lifting M3 decode from `54.1 → 60.7 tok/s` at 2K and `54.8 tok/s` at 8K.
- *Measured on `gfx1151` (`Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, F16 KV, 24/24 `ctest` pass, 64/64 exact greedy oracle pass at `KLD = 9.18e-5`):*
  - **`pp512`:** `75.2 → 1,930 tok/s` (`265 ms`, **25.7×**)
  - **`pp2048`:** `77.3 → 2,337 tok/s` (`877 ms`, **30.2×**)
  - **`pp8192`:** **`2,024 tok/s`** (`4.05 s`, beating upstream `llama.cpp` ROCm `5.19 s` by +28%)
  - **M3 decode:** `62.9` (short) / `62.4` (512) / `60.7` (2K) / `54.8 tok/s` (8K); **8K+128 total: `6.37 s` vs upstream ROCm `7.65 s`**.

### Phase 4 — Unified Persistent Megakernel & Low-Overhead Dispatch
Goal: eliminate M4's 1,407 per-step kernel launches and ~4.9 ms dispatch gap while preserving M3's cooperative decode advantage.
- [ ] **Persistent Task-Graph Megakernel (`src/decode/`):** Evolve `src/decode/megakernel.hip` from lockstep single-token M3 into a **Fleet / Mirage-MPK-style persistent work-queue kernel** where resident workgroups pull ops (`RMSNorm`, `GEMV/WMMA`, `GDN`, `Router/Union`, `MoE GU/Down`, `Attention`) via device event counters—supporting both $T=1$ AR decode and $T=4\text{–}16$ speculative verify in a single launch.
- [ ] **Hybrid Direct/Retained-PM4 Path (Optional Fallback):** For variable-split deep-context attention or ops that perform better outside the persistent pool, support ROCm retained-PM4 HIP graphs (`ENABLE_RETAINED_PM4=1` / `DEBUG_HIP_GRAPH_PM4=1`) or direct PM4 indirect buffer replay.

### Phase 5 — High-Impact Decode Fusions & Modern Speculation
Goal: break past the ~85 tok/s single-token AR bandwidth wall to **90–110+ tok/s** lossless on canonical `Q4_K_XL`.
- [ ] **Fused 2-Kernel Gated DeltaNet Decode:** Collapse causal conv + shift + SiLU + L2 norms + gate/beta + recurrence + in-place state update into 2 kernels (eliminating M4's ~0.65 ms GDN deficit).
- [ ] **GDN Sibling Projection Fusion & One-Pass MoE Histogram:** Fuse shared-input QKV/Z/alpha/beta projections and replace multi-pass routing setup with a single-pass histogram + grouped multi-token verify `MUL_MAT_ID`.
- [ ] **Opt-In `Q8_0` KV Cache:** Direct quantized-KV reads in decode attention for +14–32% deep-context decode speed with negligible KLD.
- [ ] **Draft Vocab Shortlist for MTP:** Restrict the MTP predictor LM-head to a top-16K/32K vocabulary shortlist while keeping full-248K exact target verification (8–15× reduction in predictor head bandwidth, lossless to target distribution), and wire in cache-only startup pruning to eliminate the 2.43s 8K catch-up tax.
- [ ] **DFlash Parallel Block Speculation (`src/mtp/dflash.hip`):** Load DFlash drafter weights (or embedded `dflash.*` GGUF tensors), read target hidden features in-place on device, draft $K=6\text{–}16$ tokens in one parallel pass (zero prompt catch-up), and verify in the unified multi-row megakernel.

### Phase 6 — Breaking Past the 2.75 GB/Token Bandwidth Ceiling (Research / Frontier)
- [ ] **Load-Time Weight Repacking & 4-Bit Dense/Head Formats:** Support load-time repacking into `gfx1151`-coalesced tiles and lower-bit dense/shared/head formats (`ROCmFP4` / `IQ4_XS` / `MQ4`-style ~1.6 GB/tok active payload) to push beyond **115–150+ tok/s** with DFlash.
- [ ] **Strix Halo XDNA2 NPU Prefill Offload (Exploratory):** Offload large-batch trunk input projections to Strix Halo's idle 50-TOPS XDNA2 NPU while the GPU executes attention/MoE/GDN.
- [ ] **Targeted RDNA 3.5 ISA / Inline Assembly:** Hand-schedule VGPR allocation and `buffer_load_dwordx4` / `v_wmma` interleaving on the 3 hottest inner loops (dense WMMA/GEMV, routed MoE GU/down, GDN recurrence) whenever `hipcc` hits VGPR occupancy cliffs (e.g., 65→64 VGPR).

---

## 4. Strix Halo (`gfx1151`) Hardware Invariants & Notes

- **Memory:** Unified LPDDR5X-8000 (~256 GB/s theoretical, ~210–230 GB/s sustained); respect the `32 GiB` cap / `2 GiB` reserve policy unless explicitly configured otherwise.
- **Never set `GGML_CUDA_ENABLE_UNIFIED_MEMORY` / `hipMallocManaged` blindly:** `gfx1151` reports `XNACK: 0`; use explicit device/pinned allocations.
- **Wavefront & LDS:** Native `wave32`, RDNA 3.5 WMMA (`16×16×16`), 64 KiB LDS per CU (cap occupancy calculations at 64 KiB on newer ROCm runtimes that report 128 KiB/WGP).
- **Primary benchmark model:** `Qwen3.6-35B-A3B-UD-Q4_K_XL` (40 layers = 30 GDN + 10 attention; 256 experts, top-8 routed + 1 shared; `vocab = 248320`, `head_dim = 256`).
