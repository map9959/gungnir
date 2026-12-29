# Forensic Audit: Loom vs. Gungnir Memory/Zero-Paging and Prefill Architecture (GUNG-342)

**Scope:** Offline code, IR, telemetry, and dispatch-profile audit comparing installed Loom 0.3.0 (`vision-mtp-32k` card on `map9959`) against Gungnir (`d471c24`, Phase 13 release baseline) on Qwen4-35B-A3B UD-Q4_K_XL (`gfx1151`, 64 GiB unified APU partitioned into 32.00 GiB GPU VRAM + 30.96 GiB Linux host RAM, 15.48 GiB GTT, 8.00 GiB swap, block device `read_ahead_kb = 128` KiB).

**Executive Summary:**

1. **Memory & Zero-Paging Gap (38–455 MiB vs. 2,227–8,710 MiB reads; 242 MiB vs. 25.8+ GiB RSS; 0 vs. 68K–138K major faults; 10.6 s vs. 18.6–85.7 s 32K TTFT):**
   Gungnir suffers a self-inflicted host-memory crisis caused by three compounding defects:
   - **Double-resident 23.02 GiB Shard 0:** `GGUFFile` (`src/gguf/gguf.cpp:368`) keeps Shard 0 (`24.72 GB`) `mmap(PROT_READ, MAP_PRIVATE)`-mapped for the entire lifetime of `Qwen4Engine::Impl` after uploading it to GPU VRAM (`src/qwen4/qwen4_engine.hip:869-875`), leaving **23,574 MiB** pinned in host RSS/page cache (`docs/history/09-10-baselines/phase10-residency.md:37`). On a 30.96 GiB host-RAM partition, this consumes ~29.3 GiB together with OS overhead before a single PLE row is read, leaving <3 GiB of free RAM.
   - **128–160 KiB `mmap` + `MADV_WILLNEED` read amplification:** Gungnir maps the 10.73 GiB PLE table (`per_layer_token_embd.weight`) via `mmap(MAP_PRIVATE)` (`src/gguf/gguf.cpp:478`) and fires per-72-byte-row `madvise(MADV_WILLNEED)` + 8-thread `memcpy` fault storms (`src/qwen4/qwen4_engine.hip:1530-1564`). Each major fault pulls 105–155 KiB of readahead/fault-around pages into the starved host page cache — **7×–9× above the 4 KiB distinct-page floor (1.23 GiB)** and **~400× above the 23.2 MiB payload** — triggering **42–49 s of `memory.full` PSI direct-reclaim thrashing**.
   - **Loom eliminates all three:** Loom never `mmap`s either shard into host RSS (**233–255 MiB `VmRSS`**, 105× smaller), loads weights into 64 MiB elastic GPU slabs via bounded read windows, reads GPU-deduplicated exact 72-byte PLE misses via `experimental.hal.file.read_indirect` (`io_uring`/`pread`, **1.00× of the 4 KiB distinct-page floor**: 1,260.6 MiB measured vs. 1,262.8 MiB theoretical across 323,280 pages, **0 major faults**, **0 PSI**), caches **1,048,576 rows in an 80 MiB GPU-resident 8-way set-associative cohort cache** active at all context lengths, and overlaps `read_indirect` I/O behind Layer 0 execution.
   - **Why GUNG-328 async PLE lookahead still hit 85.72 s:** It preserved Shard 0's 23.57 GiB host RSS, `mmap` + `MADV_WILLNEED` readahead amplification, and the 4K/decode cache bypass; it could not hide Chunk 0 (6.83 s, 1,227 MB, 19,852 faults); and running 8 page-faulting CPU workers concurrently with GPU LPDDR5X compute worsened direct-reclaim contention (42.08 s full PSI, 13.7–25.7 W stalled power, 3 timeouts).

2. **Prefill Throughput Gap (3,463 vs. 2,440 tok/s at 8K; 3,080 vs. 2,166 tok/s at 32K; 1,107 ms GPU gap — 3,377/3,306 ms Gungnir vs. 2,270 ms Loom):**
   Every category in Loom's `fl-full.irpf` 8K prefill trace (`2,271.5 ms` summed GPU across 4×2,048 chunks) traces to concrete kernel, data-layout, and MALL-footprint wins:
   - **Routed MoE (−275 ms):** Register-streaming Q4_K/Q5_K/Q6_K dequant via packed `v_pk_fma_f16` (0 B weight LDS) + `v_wmma_f32_16x16x16_f16` + 2× larger token tile (`BM=128` vs. `64`) + intra-wave Gate/Up XOR shuffle (eliminating LDS `g_buf` exchange).
   - **Hyperconnections (−211 ms):** BF16 4-stream residual (`16 KiB/tok` vs. Gungnir's FP32 `32 KiB/tok`), zero-`%normalized` `hc_combine_invrms_wide` (writing 32 KiB `inv_rms` instead of 64 MiB/chunk `d_xn_bf16`, cutting combine DRAM traffic 2.5×), Split-K=8 9-wave fused down+inject on load-time 4-channel split-scale Q8_0, and register-weight HC Up with on-the-fly norm replay.
   - **Attention & QSA (−200 ms):** 4-query sparse block union (`qsa_build_union4`, capped at 640 blocks) + 4-wave 11.5 KiB LDS dual-query-register V-hoisted consumer (`qsa_attend_q4reg`, 94.7 ms vs. Gungnir's 16-query-union 16-wave 50.2 KiB LDS `qsa_shared_kv_prefill`, 217.8–236.2 ms) + 8-wave 2×2 WMMA tiled block scorer (`qsa_score_tiled`, **4.61 ms** vs. Gungnir's scalar FMA `qsa_score_blocks_kernel`, **33.5–59.8 ms**, a 7.3×–13× win).
   - **GDN (−184 ms):** Fused QKV+gate+conv1d+SiLU+L2-norm (`gdn_fused_projection`, eliminating Gungnir's 76.8 ms `conv_norm_parallel` + 192 MiB `d_qkv_gate` split) + decoupled 2-stage `C=32` WY-chunked GDN (`gdn_prep_card` 25.3 ms across 2,048 parallel WGs + `gdn_split_card` 71.7 ms with register-resident WMMA-layout state `S` and pipelined prefetch, vs. Gungnir's single-kernel 32-CTA `C=16` `scan_and_gate_v128_c16` at 191–222 ms).
   - **Dense Q8 (−76 ms):** Load-time 4-channel split-scale Q8_0 permutation (`weights.loom`) + `128×256` register-weight exact-BF16 scale-outside WMMA (10 KiB LDS, hardware `sitofp i8->bf16`, BF16 outputs vs. Gungnir's `128×128` 20 KiB LDS software-rounded FP32-output kernel).
   - **Remaining (−162 ms) & Chunk/MALL Footprint:** All-BF16 intermediates, BF16-packed router (`weights.loom`), register-weight `64×128` shared gate+up (`q4_shared_bf16_64x128`), and `prefill_capacity = 2048` (8K/16K) / `1024` (32K) keeping active working sets (32 MiB residual, 8 MiB mixed, 16 MiB routed hidden) inside `gfx1151`'s 32 MiB MALL instead of Gungnir's 578 MiB `prefill_ub = 4096` FP32 arena.

---

## Part 1: Memory & Zero-Paging Architecture

### 1.1 Hardware Partition and On-Disk Footprint (`map9959`)

The `gfx1151` test host (`map9959`) is a 64 GiB unified-memory APU partitioned into:

| Region | Exact Size | Notes |
|---|---:|---|
| GPU VRAM (`mem_info_vram_total`) | 34,359,738,368 B (**32.00 GiB**) | Static carveout |
| Linux Host RAM (`MemTotal`) | 33,248,395,264 B (**30.96 GiB**) | Shared by OS, process RSS, and page cache |
| GTT (`mem_info_gtt_total`) | 16,624,197,632 B (**15.48 GiB**) | Pinned host-accessible GPU aperture |
| Swap | 8,589,930,496 B (**8.00 GiB**) | Backing swap under host reclaim |
| Block device `read_ahead_kb` | **128 KiB** (32 × 4 KiB pages) | Applies to `mmap` faults / `MADV_WILLNEED` |

On-disk model shards (`card/parameter/`):

| File | Exact Bytes | GiB / MiB | Contents |
|---|---:|---:|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | 23.02 GiB (23,574 MiB) | Trunk weights + blk.40 MTP (Q5_K/Q8_0) |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 | 10.73 GiB (10,987 MiB) | `per_layer_token_embd.weight`: 160,003,584 × 72 B IQ4_NL |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` (Loom card) | 2,006,805,984 | 1.87 GiB | Standalone Q8_0 MTP drafter |
| `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` (Loom card) | 420,178,784 | 0.39 GiB (401 MiB) | DFlash2 Q8_0 hybrid drafter |
| `mmproj-BF16.gguf` (Loom card, lazy) | 902,822,144 | 0.84 GiB | Vision projector (`phase: declared`, 0 B committed in text) |

### 1.2 Observed I/O, RSS, Faults, and TTFT

From `ctrl13-{full,long,c4}.{log,status,telemetry}` (Loom 0.3.0) and `docs/history/11-13-verification/phase13.md`, `docs/history/11-13-verification/phase13-ple.md`, `docs/history/09-10-baselines/phase10-residency.md` (Gungnir):

| Workload / Metric | Loom 0.3.0 (`ctrl13` / `p12`) | Gungnir (`d471c24` / Phase 13) | Ratio / Delta |
|---|---|---|---|
| Host `VmRSS` (steady) | **233–255 MiB** (242 MiB typical; `VmHWM` 567–594 MiB) | **25,840–26,184 MiB** (23,574 MiB Shard 0 + 1,387–2,610 MiB PLE + 274 MiB other) | **~105× smaller in Loom** |
| Session `read_bytes` — short / 2K / C4 / 8K / 16K | `short` **52.9 MiB**, `pf1k` **4.0 MiB**, `pf2k` **1.9 MiB**, `pf8k` **276.5 MiB**, `pf16k` **252.8 MiB**, `c4` **422.1 MiB**, `2k` **461.6 MiB** (`p12` `fine-full`: 42.1 MiB short + 4.3 MiB pf8k) | HTTP short session **2,227 MiB**; HTTP 8K session **5,289 MiB** (Phase 12) | **5×–42× less I/O in Loom** |
| Session `read_bytes` — 32K | Cold `pf32k` (4 reps × 33,420 tok): **1,260.6 MiB** (1.00× of 4 KiB floor); subsequent `32k` decode (3 reps × 33,400+128): **29.3 MiB** | HTTP 32K session: **8,710 MiB** (Phase 13) / **10,900 MiB** (Phase 12); native `N→D` B3: **11,114 MB** (`docs/history/11-13-verification/phase13-ple.md:113`) | **7×–9× less cold I/O; ~300× less warm** |
| Major page faults (32K) | **0** (no `mmap` of weights or PLE) | **67,765–94,120** (single req); **84,601** (Phase 13 HTTP 32K); up to **138K+** across multi-rep sessions | **∞ (zero faults in Loom)** |
| Host `memory.full` PSI (32K) | **0 ms** (84.98–85.00 W steady GPU power) | **2.65–49.03 s** full PSI; power collapses to **13.7–34 W** during stalls | **Zero reclaim stalls in Loom** |
| 32K TTFT | **12.14 s** cold `pf32k` `rep=0` → **10.85 s** warm `pf32k` → **10.57–10.92 s** `32k` decode | **18.60 s** best cold HTTP (15.32 s repeat) → **26.08–85.72 s** (GUNG-328 B) → **107.22–163.09 s** worst (`docs/history/11-13-verification/phase12.md`, `docs/history/11-13-verification/phase13-ple.md`) | **1.7×–8× faster, deterministic** |

### 1.3 Exact Byte Budget Comparison (32K Context = 33,792 Tokens, 1 Slot)

#### A. Host Memory Budget (Out of 30.96 GiB Linux Host RAM)

| Component | Loom 0.3.0 | Gungnir (`src/gguf/gguf.cpp`, `src/qwen4/qwen4_engine.hip`) |
|---|---:|---:|
| Shard 0 (`00001-of-00002`, 23.02 GiB) | **0 B mapped** (streamed via bounded HAL read windows into 64 MiB GPU slabs) | **23,574 MiB** `mmap(MAP_PRIVATE)` faulted by `hipMemcpy` (`qwen4_engine.hip:869-875`), **never unmapped or `POSIX_FADV_DONTNEED`'d** |
| Shard 1 PLE (`00002-of-00002`, 10.73 GiB) | **0 B mapped** (`HalFile` + `read_indirect`) | **1,387–2,610 MiB** active RSS during 32K (`docs/history/09-10-baselines/phase10-residency.md:38-40,150`), faulting 4–12 GB through page cache |
| PLE application cache (host) | **0 B** (lives on GPU) | **38.0625 MiB** (`16,384 × 32 × 72 B + tags/cursors`, `qwen4_engine.hip:604-626`), disabled when `capacity < 16384` or `n_rows < 2048` |
| PLE staging / request descriptors (host) | **1.00 MiB** (`prefill=1024`) or **2.00 MiB** (`prefill=2048`) cached host `@request_storage` (`8 B + packet × 1024 B`, `ple_cache_layout.loom:84`) | **9.00 MiB** pinned DMA (`2 × 4096 × 16 × 72 B` via `hipHostMalloc`, `qwen4_engine.hip:1067-1071`) + up to 4.5 MiB pageable in GUNG-328 |
| Process runtime / tokenizer / control | **~242 MiB** (`VmRSS` 233–255 MiB) | **~274 MiB** |
| **Total Host RSS** | **~243 MiB (0.8% of host RAM)** | **~25,850 MiB (81.5% of host RAM; >95% with OS!)** |
| **Free Host RAM Headroom for Page Cache** | **~25+ GiB** | **<2–3 GiB (immediate direct reclaim on PLE reads!)** |

#### B. GPU Memory Budget (Out of 32.00 GiB VRAM Cap)

| Component | Loom 0.3.0 (`ctrl13-long`, `prefill=1024`, `--memory_bytes=29184mib`) | Gungnir (`ctx=33792`, `prefill_ub=4096`, FP16 KV) |
|---|---:|---:|
| Weights (GPU committed) | **25.09 GiB** (`26,937,995,264 B`: Shard 0 + Q8_0 MTP + DFlash2 + in-place Q8/BF16 prepared weights in 64 MiB slabs) | **23.02 GiB** (`24,719,106,144 B` Shard 0 contiguous `hipMalloc`, includes blk.40 MTP) |
| KV Cache + QSA Indexer Pool (33,792 tok) | **686.4 MiB** target (`21,120 B/tok` [20,480 B FP16 KV + 640 B pooled BF16 idx] + `180 B/tok` INT4 idx = `21,300 B/tok`, `prepare.loom:264-267`) + **68.8 MiB** MTP (`2,134 B/tok`, `prepare.loom:308`), **16 MiB elastic state slabs** committed on demand | **796.9 MiB** static eager `hipMalloc` (`11 layers × [2×33792×256×2 B KV = 66 MiB + 33792×128×2 B unpooled idx_k_cache = 8.25 MiB + 8448×128×2 B idx_k_blk = 2.06 MiB]` = `72.45 MiB/layer`, `qwen4_engine.hip:999-1006, 1030-1041`) |
| Recurrent State (GDN + conv + PLE hist) | **65.43 MiB/slot** (`68,610,048 B`, `prepare.loom:251-259`) | **63.10 MiB/slot** (`30 × (8192×3 + 32×128×128) × 4 B + 9×8192×4 B`, `qwen4_engine.hip:994-995, 1013`) |
| GPU PLE Cache | **80.00 MiB** (`131,072 sets × 8 ways`: 8.00 MiB 64-bit atomic directory + 72.00 MiB IQ4_NL payload, `ple_cache_layout.loom:12-20, 91-96`) + 1.13 MiB spill (`packet=1024`) + 64 KiB map + 4.06 MiB L0 capture | **0 B** (host-only 38 MiB cache) |
| Prefill / Transient Workspace | **961.3 MiB** (`1,007,951,872 B`, 13 reused slabs at `prefill=1024`; `2,099 MiB` at `prefill=2048` in `ctrl13-full`; **97.1–99.9% slab reuse**) + 362.5 MiB static storage | **578.1 MiB** static `arena` (`bind_workspace(4096, true)`, dominated by `gdn` branch: `d_res_hc` 128 + `d_qkv_split` 128 + `d_qkv_gate` 192 + `d_z_split` 64 + `d_gdn_out` 32 + `d_ple_emb16`/`d_mixed_bf16` 32 MiB) + ~189 MiB decode/snapshots/logits |
| **Total GPU Reported / Peak VRAM+GTT** | **28.04 GiB** pool committed / **29.24 GiB** peak VRAM+GTT (`29.38 GiB` in `ctrl13-full`) | **24.462 GiB** `allocated_bytes` / **25.86 GiB** peak VRAM+GTT |

### 1.4 Root-Cause Mechanics of the 10×–20× Storage Read & Fault Gap

1. **The Double-Resident Shard 0 Trap (`src/gguf/gguf.cpp` + `src/qwen4/qwen4_engine.hip`):**
   `GGUFFile::GGUFFile` (`src/gguf/gguf.cpp:368`) `mmap`s Shard 0 (`23.02 GiB`) and `load_extra_shard` (`src/gguf/gguf.cpp:478`) `mmap`s Shard 1 (`10.73 GiB`). Because `Qwen4Engine::Impl` retains `GGUFFile gguf` to keep `ple_table_host` alive (`qwen4_engine.hip:881`), **Shard 0 is never `munmap`'d after `hipMemcpy` completes**. Worse, `docs/history/09-10-baselines/phase10-residency.md:44-48` noted that calling `MADV_DONTNEED` on the `MAP_PRIVATE` mapping did not release the 23.57 GiB from page cache (Linux `MADV_DONTNEED` on file-backed mappings zaps PTEs without evicting clean page-cache folios; freeing the page cache requires `munmap` + `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` or streaming via `pread`/`O_DIRECT` without `mmap`!). Keeping 23.57 GiB of already-uploaded GPU weights pinned in 30.96 GiB host RAM leaves almost zero buffer for PLE reads.

2. **Exact Proof of Read Amplification: `mmap` + `MADV_WILLNEED` vs. `read_indirect` (`pread`/`io_uring`):**
   Offline n-gram hash replay of `doc_32000.txt` (33,370 tokens = 533,920 lookups, `docs/history/09-10-baselines/phase10-residency.md:17-20`) proved that all lookups hit exactly:
   - **338,498 distinct 72-byte IQ4_NL rows** = **23.24 MiB** raw payload,
   - spanning **323,280 distinct 4 KiB filesystem pages** = **1,324,154,880 B = 1,262.81 MiB (1.233 GiB)**.

   Now compare what the two engines actually read from NVMe on the same 32K document:
   - **Loom (`ctrl13-long.log` `pf32k`, 4 reps × 33,420 tokens):** delta `read_bytes` = **1,321,820,160 B = 1,260.59 MiB** — matching the theoretical 1-page-per-distinct-4-KiB-page floor to **0.18%** (`1.00×` amplification)! Why?
     1. On the GPU, `flash_next_ple_cache_plan` (`kernel/ple_cache.loom:31-91`) calls `@cohort_cache_reserve` (`shared/motif/cache/cohort.loom:11-84`), which uses 64-bit device `atomic.cmpxchg` tags (`[32b generation | 1b pending | 31b key+1]`) across **131,072 × 8 = 1,048,576** slots to claim each distinct miss **once per cohort**. Hits AND in-cohort duplicates emit a zero-length transfer descriptor (`length = 0`); unique misses emit exact `length = 72` descriptors into cached host `@request_storage`.
     2. `ple_control.loom:106` submits those descriptors to `experimental.hal.file.read_indirect`, executed by `libiree.so` (`iree_hal_amd_gpu_file_transfer_submit_batch` → `iree_async_proactor_create_io_uring` / `pread` through a bounded staging ring, with `iree_file_enable_direct_io` / `O_DIRECT` support). Random 72-byte `pread`/`io_uring` reads do **not** trigger Linux `mmap` `fault_around_bytes` (64 KiB) or `MADV_WILLNEED` forced readahead (`read_ahead_kb = 128 KiB`): Linux fetches **only the single 4 KiB page** containing each cold miss, without mapping it into process page tables (**0 major faults**, **0 `VmRSS` growth**).
     3. Because **1,048,576 GPU cache slots > 338,498 unique rows** (32% occupancy), `pf32k` reps 1–3 and all 3 subsequent `32k` decode reps hit **~100% in GPU VRAM** (`32k` read only **29.30 MiB** for the newly generated 128 tokens + prompt suffix!). And unlike Gungnir, Loom's 80 MiB GPU cache is active at **all** context sizes and batch sizes (`short`, `2K`, `C4`, `8K`, `16K`, `32K`).
   - **Gungnir (`src/qwen4/qwen4_engine.hip:1505-1571`):**
     1. On every miss in `stage_ple_rows`, Gungnir issues `::madvise(first, addr + row_sz - first, MADV_WILLNEED)` (`line 1540`), which calls Linux `force_page_cache_ra()`, followed by 8 worker threads faulting the `mmap(MAP_PRIVATE)` VMA via `std::memcpy` (`line 1552`, invoking 64 KiB fault-around + 128 KiB block readahead).
     2. Measured bytes per major fault confirm this directly: on `D` (`docs/history/11-13-verification/phase13-ple.md:74`), **10,522.11 MB / 67,765 faults = 155.3 KiB/fault**; on B3 (`line 113`), **11,114 MB / 94,120 faults = 118.1 KiB/fault**; on Phase 13 HTTP 32K (`docs/history/11-13-verification/phase13.md:96`), **8,710 MiB / 84,601 faults = 105.4 KiB/fault**.
     3. That 105–155 KiB/fault readahead storm tries to stuff **8.7–11.1 GB** of Shard 1 pages into the **<3 GiB** of host RAM left after Shard 0's 23.57 GiB `mmap`. The Linux kernel enters synchronous **direct reclaim** (`memory.full` PSI = **26.5–49.0 s**), evicts pages read by earlier chunks before later chunks or repeats touch them, swaps out anonymous memory (`35,738` pages in `docs/history/09-10-baselines/phase10-residency.md:148`), and stalls all 8 staging threads.
     4. Furthermore, Gungnir's 38.06 MiB host cache (`qwen4_engine.hip:1507`) is **completely bypassed** whenever `cfg.capacity < 16384` OR `n_rows < 2048` — meaning **every `short`, `2K`, `C4`, and decode verification gather has 0% application caching** (explaining why Phase 13 short decode read **2,227 MiB** and Phase 11 observed a single 64-row decode gather taking **3.29 s** and reading **224 MB**!).

3. **Layer-0 Async I/O Overlap and Elastic Slab Flags:**
   - **Layer-0 overlap (`ple_control.loom:110-169`, `ple_epoch.loom`, `ple_cache_layout.loom:43`):** Because `per_layer_token_embd` is consumed only at **Layer 1** (`blk.1`), Loom launches `flash_next_ple_requests` (0.26 ms GPU hash + cache plan) → kicks off `read_indirect` asynchronously → immediately executes **Layer 0** (`@flash_next_ple_prefix` or verify Layer-0 prefix, writing into a disjoint 4.06 MiB capture slice at the tail of `%residual`) concurrently on the GPU → calls `@join(%ready_pointer)` only before Layer 1, where `ple_residual.loom:31-35` runs `cache_publish`, `lookup_stream`, and `publish_history` in `command.concurrent`. Even on cold `pf32k` `rep=0`, exposed I/O adds only **1.29 s** (`12.14 s` vs. `10.85 s` warm)!
   - **Elastic slabs (`long-panel.sh:14`, `ctrl13-*.status`):** `--pool_backing=elastic --weight_slab_bytes=64mib --state_slab_bytes=16mib` shares one demand-committed physical GPU pool (`28.50 GiB` limit) across parameters (64 MiB slabs), paged KV/index state (16 MiB slabs), and transient command workspaces (97.1–99.9% slab reuse). Halving `prefill_capacity` from `2048` → `1024` in `ctrl13-long` shrinks committed workspace from `2,099 MiB` → `961 MiB`, making room for the full 33,792-token KV cache + 80 MiB GPU PLE cache inside 29.24 GiB peak VRAM+GTT without ever spilling to host RAM.

4. **Why Gungnir's GUNG-328 Async PLE Lookahead Still Hit 85.72 s (and 3 Process Timeouts):**
   GUNG-328 (`docs/history/11-13-verification/phase13-ple.md`) only moved the timing of the *next* chunk's host staging to a background CPU thread while the GPU ran the *current* chunk. It failed catastrophically (median long first TTFT worsened from 16.04 s → 48.66 s; worst completed 85.72 s; 3 of 8 long legs hit the 180 s timeout) for five compounding reasons:
   1. **Unfixed host-RAM starvation:** Shard 0 still occupied 23.57 GiB of 30.96 GiB host RAM.
   2. **Unfixed `mmap` + `MADV_WILLNEED` read amplification:** The background producer still triggered 105–155 KiB/fault readahead (`11,114 MB` read, `94,120` major faults on B3).
   3. **Un-hideable Chunk 0:** Chunk 0 has no preceding chunk; `PLE_TRACE=1` measured **6.832 s** (55,791 misses, 1,227 MB, 19,852 major faults) exposed before Layer 0 even started.
   4. **Contention amplification under direct reclaim:** Running 8 CPU worker threads pounding `mmap` page faults + `MADV_WILLNEED` *simultaneously* with active GPU prefill LPDDR5X traffic intensified Linux direct-reclaim contention (`42.08 s` full memory PSI on B3, `32.04 s` on B2; median GPU power collapsed to `13.7–25.7 W` as the GPU sat starved waiting on host-blocked DMA bank handoffs).
   5. **Extra host staging overhead + DMA bank serialization:** Added 4.5 MiB pageable staging + copy-to-pinned-bank, and even zero-fault repeats regressed up to 18.92 s vs. 14.53 s due to producer/consumer bank synchronization.

---

## Part 2: Prefill Architecture Dissection (3,463 vs. 2,440 tok/s 8K; 3,080 vs. 2,166 tok/s 32K)

### 2.1 Master 8K Prefill Attribution Table (1,107 ms Total GPU Gap)

Comparing Gungnir's 8,143-token `rocprofv3` profile (`docs/history/11-13-verification/phase12.md:137-146, 301-310`, 2 chunks of 4,096 + 4,047) against Loom's 8,192-token IRPF v2 device profile (`p12/fl-full.irpf`, 4 chunks of 2,048 tokens; 10,364 dispatches, 2,283.13 ms span, **2,271.46 ms** summed GPU time):

| Family | Gungnir Ph11 (ms) | Gungnir Ph12 (ms) | Loom `fl-full.irpf` (ms) | Gap vs. Ph11 (ms) | Share of 1,107 ms | Primary Architectural Root Causes |
|---|---:|---:|---:|---:|---:|---|
| **Routed MoE (Gate/Up + Down)** | 930 | 909 | **655** (654.9) | **−275** | **24.8%** | Reg-streaming F16 dequant (`v_pk_fma_f16`, 0 B weight LDS) + FP16 WMMA + `BM=128` tile (2× weight reuse) + XOR-8 Gate/Up exchange |
| **Hyperconnections (HC)** | 619 | 626 | **408** (407.1) | **−211** | **19.1%** | BF16 4-stream residual (2× smaller) + zero-`%normalized` `inv_rms` combine (2.5× less DRAM) + Split-K=8 9-wave fused down+inject + RegW Up |
| **Attention & QSA Selection** | 383 | 349 | **183** (182.9) | **−200** | **18.1%** | 4-query union + 4-wave 11.5 KiB LDS V-hoisted `qsa_attend_q4reg` (94.7 vs. 218–236 ms) + WMMA `qsa_score_tiled` (**4.61 vs. 33.5–59.8 ms**) |
| **GDN (excl. input proj)** | 299 | 268 | **115** (114.6) | **−184** | **16.6%** | Fused conv1d+SiLU+L2-norm in input proj (saves 76.8 ms) + decoupled 2-stage `C=32` WY (`gdn_prep_card` 25.3 + `gdn_split_card` 71.7 ms vs. 191–222 ms `C=16`) |
| **Dense Q8 (incl. GDN input)** | 797 | 805 | **721** (720.5) | **−76** | **6.9%** | Load-time 4-ch split-scale Q8_0 + `128×256` RegW scale-outside BF16 WMMA (10 KiB LDS, `sitofp`, BF16 out) + fused `gdn_fused_projection` |
| **Remaining Work** | 349 | 349 | **187** (191.5*) | **−162** | **14.6%** | All-BF16 intermediates, BF16-packed router, `64×128` RegW shared gate+up, zero `split_qkv_z`/`hc_down_post`, GPU PLE hash/plan (5.8 ms) |
| **Total Summed GPU** | **3,377** | **3,306** | **2,270** (2,271.5) | **−1,107** | **100.0%** | **1.49× faster GPU compute (`3,463` vs. `2,440` tok/s = 1.42× E2E)** |

*\*Note: `fl-full.irpf` timed 8K total is 2,271.46 ms (4 chunks × 2,048 tokens) including ~33 ms of MTP/DFlash2 warming; `docs/history/11-13-verification/phase12.md:309` rounds to 2,270 ms.*

---

### 2.2 Detailed Per-Category Dissection

#### 1. Routed MoE: 930 / 909 ms → 655 ms (**−275 ms**)

Exact kernel-to-kernel comparison (`docs/history/11-13-verification/phase12-moe.md:12-18` vs. `p12/fl-full.irpf`):

| Sub-stage | Gungnir Ph11 (ms, calls) | Loom `fl-full.irpf` (ms, calls) | Delta | Speedup |
|---|---:|---:|---:|---:|
| Gate/Up Q4_K (L0..23) | 353.38 (48×) | **229.61** (96× `q4_moe_gate_f16_q4k`) | −123.77 ms | **1.54×** |
| Gate/Up Q5_K (L24..39) | 249.94 (32×) | **164.74** (64× `q4_moe_gate_f16_q5k`) | −85.20 ms | **1.52×** |
| Down Q5_K (L0..15) | 127.15 (32×) | **98.79** (64× `q4_moe_down_q5k_prefill`) | −28.36 ms | **1.29×** |
| Down Q6_K (L16..39) | 199.86 (48×) | **161.71** (96× `q4_moe_down_q6k_prefill`) | −38.15 ms | **1.24×** |
| Auxiliary (BF16→F16 + routes) | (in Remaining) | **3.24** (`q4_cvt_bf16_to_f16`) + **1.87** (`q4_expert_routes`) | — | — |
| **Routed Projections Total** | **930.33 ms** | **654.85 ms** | **−275.48 ms** | **1.42×** |

**Concrete mechanisms (`kernel/qwen4_moe_prefill.loom` vs. `src/prefill/prefill_wmma.hpp:615-979`):**
- **Zero-LDS register-streaming weight decode + packed FP16 arithmetic (`v_pk_fma_f16` + `v_wmma_f32_16x16x16_f16`):**
  Gungnir (`moe_gate_up_silu_bf16_64`, `moe_down_bf16_128_bk64`) dequantizes every Q4_K/Q5_K/Q6_K weight in scalar FP32 (`fmaf`), converts to BF16 with software `pack_bf16x2_rne`, writes the dequantized weights to LDS (`u.w.wg[64][72]` + `u.w.wu[64][72]` = 18.4 KiB for Gate/Up; `w_s[128][72]` = 18.4 KiB for Down), executes two `__syncthreads()` per K=64 step, and reloads weights from LDS into BF16 WMMA.
  Loom streams compressed superblocks directly into registers (**0 B LDS for weights**; half-wave 128-element Q6_K loader uses only 15 weight VGPRs/lane → ≤160 VGPRs, 3 WGs/CU, 0 spills), decodes into native FP16 via packed `v_pk_fma_f16` (2× VALU throughput, zero software BF16 packing), swaps K16 halves across half-waves with zero-`v_cndmask` lane-parity `xor16` shuffles (`@q4_frag_pair_nocnd`, −128 VALU insns/superblock), and runs `v_wmma_f32_16x16x16_f16` directly on `q4_cvt_bf16_to_f16` activations.
- **2× larger token tile (`BM=128` vs. `BM=64`):**
  Loom's `@q4_expert_routes` groups up to **128** tokens per expert record (`records[rcap][130]`), whereas Gungnir caps at `BM=64` (`qwen4_engine.hip:2114`). At `T=4096` (avg 128 tokens/expert across 256 experts, top-8), Gungnir's `BM=64` reloads the entire expert weight matrix **≥2×** for average experts and 3–4× for hot experts, whereas `BM=128` amortizes weight bandwidth across twice as many tokens per workgroup.
- **Intra-wave Gate/Up pairing & direct FP16 hidden publication:**
  Gungnir splits its 8 waves into 4 Gate waves + 4 Up waves, forcing Gate waves to dump 17.4 KiB of FP32 accumulators (`u.g_buf[64][68]`) to LDS + `__syncthreads()`, then Up waves read it back and round to BF16 (`ea_bf16`). Loom maps `lane_col 0..7` = Gate and `lane_col 8..15` = Up inside the same wave (register `xor8` exchange, zero Gate LDS spill) and writes **FP16 directly** (`routed_hidden`), which Down consumes directly with zero BF16↔F16 conversion.

#### 2. Hyperconnections (HC): 619 / 626 ms → 408 ms (**−211 ms**)

Exact Loom breakdown (`fl-full.irpf`, 4 chunks × 40 layers × 2 sub-blocks + final output HC):
- `hc_down_sk8_regw_9w_fused_ss` (324×, wg=288): **151.74 ms** (avg 468 µs)
- `hc_matrix_up_scaled_q4` (324×, wg=256): **139.34 ms** (avg 430 µs)
- `hc_combine_invrms_wide` (312×, wg=256): **92.56 ms** (avg 297 µs)
- `hc_matrix_down_sk8_red_fused` (324×, wg=256): **19.21 ms** (avg 59 µs)
- `hc_combine` (14×) + `hc_normalize_invrms_wide` (12×): **4.21 ms** → **Total = 407.1 ms**.

**Concrete mechanisms (`kernel/hyperconnection_matrix.loom`, `kernel/hyperconnection.loom` vs. `src/qwen4/qwen4_kernels.hpp:243`, `qwen4_prefill.hpp:10,93`, `qwen4_engine.hip:2023-2058`):**
- **BF16 4-stream residual + zero-`%normalized` `inv_rms` combine (2.5× less combine DRAM traffic):**
  Gungnir stores `d_res_hc` in **FP32** (`[4096, 8192]` = **128 MiB/chunk**) and in `hc_combine_norm_quant_kernel` (`qwen4_kernels.hpp:243-338`) reads 128 MiB FP32 `res_hc` + 32 MiB FP32 `block_out`, writes 128 MiB FP32 `res_hc`, **and writes 64 MiB BF16 `d_xn_bf16`** = **352 MiB/call × 160 calls = 56.3 GB** across 8K! (Phase 12's `inv_rms` norm replay in `docs/history/11-13-verification/phase12-hc.md` was only added for decode `T <= 4`, leaving prefill materializing the full 64 MiB `d_xn_bf16`!)
  Loom stores the 4-stream residual in **BF16** (`[2048, 4, 2048]` = **32 MiB/chunk**), and `hc_combine_invrms_wide` (`kernel/hyperconnection.loom:2427`) reads 32 MiB BF16 `residual` + 8 MiB BF16 `projected`, writes 32 MiB BF16 `output` + **ONLY 32 KiB `inv_rms[2048, 4]`** — **22.5 GB total across 8K (2.5× less DRAM traffic)** and keeps the 32 MiB residual resident in `gfx1151`'s 32 MiB MALL!
- **Split-K=8 9-wave Register-Weight Fused Down+Inject on Split-Scale Q8_0 (`hc_down_sk8_regw_9w_fused_ss`, `hyperconnection_matrix.loom:2215`):**
  `hc_*_down_inject` has tall-K / narrow-N shape (`K=8192, N=260`). Gungnir runs non-split-K `q8_projection<96, 8192, 260, true>` (`qwen4_prefill.hpp:10`) with only `3 × 43 = 129` CTAs, misaligned 34-byte Q8_0 loads, software FP32→BF16 LDS weight staging, 10% N-tile padding waste (`3×96=288` vs. `260`), plus a separate `hc_down_post_kernel` launch (`qwen4_engine.hip:2043`).
  Loom permutes `hc_*_down_inject` in-place at load time (`weights.loom:43-44, 79-83`) into 4-channel split-scale Q8_0, launches **Split-K=8 × 9 waves (288 threads)**: waves 0..7 own all 256 `down` rows and wave 8 owns the 4 `inject` rows (**0% padding waste**), holds weights in registers (10 KiB LDS for `in_stage` + `inv_rms`), replays `streams * inv_rms * gamma` on the fly, and reduces + applies SiLU/inject in `hc_matrix_down_sk8_red_fused` (19.2 ms).
- **Register-Weight HC Up with on-the-fly norm replay (`hc_matrix_up_scaled_q4`, `hyperconnection_matrix.loom:1267`):**
  Holds `hc_*_up` (`K=256, N=8192`) weights in registers (`hc_up_regw_sito_m64`, 17.4 KiB LDS, `global_load_b128`, exact `sitofp i8->bf16`), replays `streams * inv_rms * gamma` directly from MALL-resident BF16 `streams`, and outputs BF16 `mixed`. Gungnir's `gated_prefill<8, true, true>` (`qwen4_prefill.hpp:93`) double-buffers 40 KiB of weights + inputs in LDS with software `pack_bf16x2_rne` and reads the spilled 64 MiB `d_xn_bf16` from DRAM.

#### 3. Attention & QSA Selection: 383 / 349 ms → 183 ms (**−200 ms**)

Exact kernel-to-kernel comparison (`docs/history/11-13-verification/phase12-qsa.md:39-50` vs. `p12/fl-full.irpf`, 10 QSA layers × 8K tokens):

| Sub-stage | Gungnir Ph11 (ms) | Gungnir Ph12 (ms) | Loom `fl-full.irpf` (ms, calls) | Delta vs. Ph12 |
|---|---:|---:|---:|---:|
| Sparse Attention Consumer | 236.23 | 217.77 | **101.32** (`qsa_attend_q4reg` 94.67 + `fallback` 6.65) | **−116.5 ms (2.15×)** |
| Indexer Block Scoring | 59.82 | 33.54 | **4.61** (120× `qsa_score_tiled`) | **−28.9 ms (7.3×; 13× vs. Ph11)** |
| Top-512 Block Selection | 13.37 | 12.86 | **14.02** (120× `qsa_select_blocks`) | +1.2 ms |
| Sparse Union Build | 1.21 | 1.19 | **3.48** (40× `qsa_build_union4`) | +2.3 ms |
| Dense Prefix + Prep + Indexer Proj + KV Append | ~72.3 | ~72.6 | **59.5** (`qsa_index_matrix` 26.5 + `dense_pair2` 17.3 + `prep_q` 12.0 + `append_kv` 3.1 + `pool` 0.65) | **−13.1 ms** |
| **Total Attention & QSA** | **382.9 ms** | **338–349 ms** | **~183 ms** | **−155 to −200 ms** |

**Concrete mechanisms (`kernel/qsa_wmma_packed.loom`, `kernel/qsa_score_tiled.loom` vs. `src/qwen4/qwen4_kernels.hpp:2738, 3293, 3383`):**
- **4-query union vs. 16-query union (`qsa_build_union4` vs. `qsa_group_union_kernel`):**
  Gungnir (`qwen4_kernels.hpp:3293`) unions the top-512 selected blocks of **16 consecutive queries** into one shared block list. Unioning 16 queries substantially inflates the union cardinality (especially at 8K–32K where adjacent queries diverge), forcing every query in the group to pay K/V DRAM bandwidth and masked-out QK/PV WMMA compute for blocks selected by only 1–3 siblings. Loom (`qsa_build_union4`) unions **4 consecutive queries** (capped at 640 blocks — at most 1.25× of 512), keeping union waste minimal.
- **4-wave 11.5 KiB LDS V-hoisted register-reuse consumer (`qsa_attend_q4reg`) vs. 16-wave 50.2 KiB LDS (`qsa_shared_kv_prefill`):**
  Gungnir (`qwen4_kernels.hpp:3383`) launches 512 threads (16 waves), allocates **50,176 B LDS** (hard-capped at **1 CTA/CU** on 64 KiB LDS/CU!) and **256 VGPRs** (max register file), with 3 `__syncthreads()` per 8-block step across 16 waves.
  Loom's `qsa_attend_q4reg` (`qsa_wmma_packed.loom:2226`) uses **128 threads (4 waves)**, **11.5 KiB LDS** (multiple WGs/CU), **203 VGPRs** (`7/16` wave occupancy, 0 spills), holds **both `qA=(tok0,tok1)` and `qB=(tok2,tok3)` in registers** (2× K and V reuse in registers without LDS pressure), **hoists V0 & V1 global loads before parallel softmax** (`Wave 0` reduces/softmaxes `A` concurrently with `Wave 1` reducing/softmaxing `B`), and overlaps V2 & V3 loads behind V0/V1 WMMAs.
- **WMMA Tiled Block Scorer (`qsa_score_tiled`, 4.61 ms) vs. Scalar FMA (`qsa_score_blocks_kernel`, 33.5–59.8 ms):**
  Gungnir (`qwen4_kernels.hpp:2738`) scores `(query, block)` dots with scalar FP32 `fmaf` + warp shuffles, reusing Q across 4 blocks with **zero K reuse across queries** (re-reading `k_blk_cache` from memory for every single query token!).
  Loom's `qsa_score_tiled` (`kernel/qsa_score_tiled.loom:28-33`) uses an **8-wave 2×2 WMMA scorer** retaining **64 pooled keys across a 512-query window** (17,408 B LDS, 1 barrier per 64-key panel, 4×–64× less K DRAM traffic + tensor-core dot throughput), cutting scoring by **7.3×–13×** — an advantage that grows linearly with context length at 32K!

#### 4. GDN (Excluding Input Projection): 299 / 268 ms → 115 ms (**−184 ms**)

Exact kernel-to-kernel comparison (`docs/history/11-13-verification/phase12-gdn.md:5-10` vs. `p12/fl-full.irpf`, 30 GDN layers × 8K tokens):

| Sub-stage | Gungnir Ph11 (ms) | Gungnir Ph12 (ms) | Loom `fl-full.irpf` (ms, calls) | Delta vs. Ph12 |
|---|---:|---:|---:|---:|
| Conv1d + SiLU + Q/K L2 Norm | 76.95 (`conv_norm_parallel` 76.80 + `hist` 0.15) | 76.95 | **3.91** (`gdn_fused_boundary`, 120×; main conv fused into `gdn_fused_projection`!) | **−73.0 ms** |
| Chunk Prep (`KK^T`, `QK^T`, `(I+L)^{-1}`) | *(serialized inside 32-CTA scan)* | *(serialized inside 32-CTA scan)* | **25.32** (`gdn_prep_card`, 120×, grid `32×64 = 2048 WGs`) | — |
| WY Recurrence Scan + Gate | 222.06 (`scan_and_gate_v128_c16`, 60×) | ~191.0 | **71.66** (`gdn_split_card`, 120×) + **4.48** (`gdn_gate_short`) + **9.26** (`gdn_beta_alpha_q8`) | **−105.6 ms (combined prep+scan: 97.0 vs. 191 ms = 1.97×)** |
| **Total GDN (excl. input proj)** | **299.0 ms** | **268.0 ms** | **114.6 ms** | **−153 to −184 ms** |

**Concrete mechanisms (`kernel/gdn_fusion.loom`, `kernel/gdn_window.loom` vs. `src/prefill/prefill_gdn.hip:61, 298`, `qwen4_engine.hip:2443-2452`):**
- **Fusing Conv1d + SiLU + L2-Norm into QKV+Gate Projection (−73 ms):**
  Gungnir runs three separate passes over FP32 `[4096, 12288]`/`[4096, 8192]` buffers: `dispatch_dense_bf16(qkv_gate)` (writes 192 MiB FP32) → `split_qkv_z_prefill_kernel` (reads 192 MiB, writes 128 MiB `d_qkv_split` + 64 MiB `d_z_split`) → `conv_norm_parallel` (**76.80 ms**, reads 128 MiB FP32, writes 128 MiB FP32 `d_gdn_work`).
  Loom's `gdn_fused_projection` (`kernel/gdn_fusion.loom:244`) runs QKV+gate Q8_0 WMMA, performs the 4-tap depthwise conv1d + SiLU + per-head L2-norm directly from LDS, and publishes BF16 `convolved` (32 MiB/2K chunk) + `inv_norm` (256 KiB), with `gdn_fused_boundary` (3.91 ms total) patching only the 3-token tile boundaries.
- **Decoupled 2-stage `C=32` WY-Chunked Recurrence (`gdn_prep_card` + `gdn_split_card`, 97.0 ms) vs. Single-Kernel `C=16` (`scan_and_gate_v128_c16`, 191–222 ms):**
  Gungnir's `scan_and_gate_v128_c16` (`src/prefill/prefill_gdn.hip:298`) is bottlenecked by four structural limits:
  1. **LDS wall prevents `C=32`:** `u.s_h[128][136]` (34.8 KiB) + `k_s`/`q_s`/`sk_f`/`sq_f` consume **60,928 B LDS** (`docs/history/11-13-verification/phase12-gdn.md:8`), capping occupancy at 1 CTA/CU and forcing `C=16` (512 sequential steps across 8K vs. 256 at `C=32`).
  2. **Wave under-utilization inside the 32-CTA serial loop:** Only 32 CTAs launch (leaving 8 of 40 CUs idle), and within every 16-token step, waves 0–1 compute `KK^T`, `QK^T`, and `(I+L)^{-1}` while waves 2–15 wait at `__syncthreads()`.
  3. **Repeated FP32→FP16 state dumps & K-split barriers:** Every 16 tokens, Gungnir converts `s_reg` into 34.8 KiB LDS `u.s_h`, splits `S@K` and `S@Q` across `wk=0,1` with 2 extra LDS-reduction barriers, and computes `T@Y` and `P@Delta` with **scalar FP32 loops** (`lines 554-583`) instead of WMMA — executing 7 `__syncthreads()` per 16 tokens (**3,584 barriers/layer**).
  4. **Loom's split architecture fixes all four:** `gdn_prep_card` (`grid=(32, 64, spans)` = 2,048 WGs, saturating all 40 CUs) computes all chunk-independent `C=32` `KK^T`/`QK^T` WMMAs and `(I+L)^{-1}` inversions in parallel (**25.3 ms**). Then `gdn_split_card` (`32 WGs × 8 waves = 256 threads`, **31.5 KiB LDS**) streams across 2× fewer `C=32` chunks, software-pipelines chunk `ci+1` loads into registers (`gdn_window.loom:2872`), holds state `S` directly in WMMA fragment registers (`s0..s7` = 64 VGPRs/lane, **no 34.8 KiB LDS state dump!**), and executes **FP16 WMMA for all four matrix steps (`S@K`, `S@Q`, `T@Y`, `P@Delta`, and state update)** in **71.7 ms**.

#### 5. Dense Q8 (Including GDN Input): 797 / 805 ms → 721 ms (**−76 ms**)

Exact Loom breakdown (`fl-full.irpf`):
- `flash_next_q8_matrix_256` (568×): **480.41 ms**
- `gdn_fused_projection` (120×): **240.05 ms** (includes QKV+gate Q8_0 WMMA + fused conv1d + SiLU + L2-norm!)
- **Total = 720.46 ms** vs. Gungnir **797 ms (Ph11) / 805 ms (Ph12)** (note Gungnir's 797–805 ms does *not* even include GDN conv1d+SiLU+norm, which cost another 76.8 ms in GDN!).

**Concrete mechanisms (`weights.loom`, `kernel/q8_matrix_pfmoe.loom`, `shared/motif/linear/ggml/q8_0_bf16_matrix.loom` vs. `src/prefill/prefill_wmma.hpp:338-495`):**
- **Load-time in-place 4-channel split-scale Q8_0 permutation (`weights.loom:35-83`):** Permutes `.attn_qkv_gate`, `.ssm_out`, `.attn_{q,k,v,output}`, `.ffn_down_shexp`, and `.hc_*_down_inject` in-place from interleaved 34-byte GGML blocks into `[K/32, 4] F16 scales` + `[K/32, 4, 32] I8 codes`, converting every misaligned 34-byte `std::memcpy` (`prefill_wmma.hpp:427`) into 100% 16-byte-aligned coalesced `global_load_b128` vector loads.
- **`128×256` Register-Weight Exact-BF16 Scale-Outside WMMA (`pfmoe_q8_bf16_contract_128x256`):**
  - **2× wider N-tile (`128×256` vs. Gungnir's `128×128`)** cuts activation `X` DRAM/MALL reads in half.
  - **0 B weight LDS (10 KiB total LDS vs. Gungnir's 20–40 KiB):** Keeps Q8_0 weights in registers and converts codes via hardware `sitofp i8->bf16` (exact for all `[-128, 127]`, zero software `pack_bf16x2_rne` ALU!), applying the F16 block scale *outside* WMMA in F32 (`fmaf(wmma_partial, scale, acc)`).
  - **BF16 outputs:** Writes `[T, N] bf16` directly, halving output store bandwidth vs. Gungnir's FP32 `float * y` stores (`prefill_wmma.hpp:482`).

#### 6. Remaining Work: 349 ms → 187 ms (**−162 ms**)

Loom `fl-full.irpf` Remaining breakdown (~191.5 ms total including ~33 ms MTP/DFlash2 warming):
- `experts_combine` (163×): **61.29 ms** (all-BF16 `[T, 8, 2048]` → `[T, 2048]`)
- `q4_shared_bf16_64x128` (160×): **50.40 ms** (register-weight `64×128` scale-outside BF16 WMMA at 28.7 TFLOPS)
- `q4_route_matrix` (160×): **21.47 ms** (F32 router weights pre-packed to **BF16** at load time in `weights.loom:84-97` = 2× less weight traffic) + `route_top10` (2.34 ms) + `q4_expert_routes` (1.87 ms)
- GPU PLE compute (`ple_convolve` 2.72 ms + `ple_gate_normalize` 2.58 ms + `ple_lookup_stream` 0.25 ms + `ple_cache_plan` 0.23 ms): **~5.8 ms**
- MTP/DFlash2 warm (`dflash_matrix_q8_wide` 17.78 + `mtp_hidden_matrix` 10.10 + `mtp_embedding_matrix` 2.43 + `dflash_warm_gather` 1.62 + `mtp_normalize_warm` 1.43): **~33.4 ms**
- `head_q6_k_wmma_m16` (1.97 ms) + embeddings + misc: **~15 ms**.

Gungnir spends **+162 ms extra** here because of:
1. Unfused `split_qkv_z_prefill_kernel` (60× over 192 MiB FP32 `d_qkv_gate`), `split_ba_prefill_kernel` (60×), and `hc_down_post_kernel` (160×).
2. Unpacked F32 router (`dense_bf16_wmma_64x64` reading 2× larger F32 weights + software BF16 packing) + separate `shared_router_dot_kernel` + single-CTA `moe_build_routing_kernel` scanning 32,768 pairs sequentially.
3. Shared gate+up (`gated_prefill<8, false>`, 40 KiB double-buffered LDS) + FP32 `d_block_out` read/write in `combine_bf16_vec_kernel` (4× larger chunk-level footprint than Loom's BF16 `branch`).
4. FP32 PLE intermediates (`d_ple_key`/`d_ple_gated`/`d_ple_normed` = `3 × 128 MiB`) and synchronous host-side PLE hash/DMA stalls.

---

### 2.3 Chunk Size, Precision, and 32 MiB MALL Working-Set Effect (8K & 32K)

A cross-cutting multiplier across all six categories is **chunk size × activation precision vs. `gfx1151`'s 32 MiB MALL (Infinity Cache)**:

| Transient Tensor | Gungnir (`prefill_ub = 4096`, FP32/BF16) | Loom 8K/16K (`prefill = 2048`, BF16) | Loom 32K (`prefill = 1024`, BF16) |
|---|---:|---:|---:|
| 4-stream residual (`res_hc`) | **128 MiB** (FP32, 4× MALL) | **32 MiB** (BF16, fits MALL) | **16 MiB** (BF16, 0.5× MALL) |
| Normalized HC (`xn_bf16`) | **64 MiB** (written + read 2×!) | **0 B** (32 KiB `inv_rms`!) | **0 B** (16 KiB `inv_rms`!) |
| Mixed / block output (`mixed`/`block_out`) | **16 / 32 MiB** (BF16 / FP32) | **8 / 8 MiB** (BF16, fits MALL) | **4 / 4 MiB** (BF16, fits MALL) |
| GDN QKV+gate (`qkv_gate` + `qkv_split` + `z`) | **192 + 128 + 64 = 384 MiB** (FP32!) | **32 + 16 = 48 MiB** (BF16, fused) | **16 + 8 = 24 MiB** (BF16, fused) |
| Routed MoE hidden (`ea`) / down (`eo`) | **32 / 128 MiB** (BF16) | **16 / 64 MiB** (F16 / BF16) | **8 / 32 MiB** (F16 / BF16) |
| Peak Prefill Arena | **578.1 MiB** (static) | **2,099 MiB** (elastic shared slabs) | **961.3 MiB** (elastic shared slabs) |

Because Gungnir's `T=4096` FP32 tensors (128 MiB `d_res_hc`, 64 MiB `d_xn_bf16`, 192 MiB `d_qkv_gate`, 128 MiB `d_qkv_split`, 128 MiB `d_eo_bf16`) are 2×–6× larger than the 32 MiB MALL, virtually every producer→consumer handoff spills to 256-bit LPDDR5X (~210–230 GB/s). Loom's all-BF16 tensors at `prefill = 2048` (and `1024` at 32K) keep `streams`, `mixed`, `branch`, and `routed_hidden` largely MALL-resident between consecutive kernels while staying compute-bound on WMMA. At 32K, Loom's `qsa_score_tiled` WMMA scorer and 4-query union also scale far better across 8,192 index blocks than Gungnir's scalar scorer and 16-query union, preserving the exact 42% throughput lead (**3,080 vs. 2,166 tok/s**).

---

## Part 3: Concrete Actionable Priorities for Gungnir

### Track A — Fix Memory & Zero-Paging First (Eliminates 18–85 s Stalls & 2–11 GB Reads)
1. **Release Shard 0 from host memory immediately after GPU upload (`src/gguf/gguf.cpp`, `src/qwen4/qwen4_engine.hip`):**
   Do not `mmap` Shard 0 permanently; stream Shard 0 into `device_weights` via bounded `pread` (e.g., 64 MiB buffer) or immediately `munmap` + `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` + `close(fd0)` after upload. This alone reclaims **23.57 GiB** of the 30.96 GiB host RAM, eliminating direct-reclaim PSI stalls!
2. **Replace PLE `mmap` + `MADV_WILLNEED` with `pread`/`io_uring` + GPU-resident 80 MiB 8-way cache + Layer-0 overlap:**
   - Remove `mmap` of Shard 1 (`00002-of-00002.gguf`); keep only the raw `fd` and read exact 72-byte deduplicated misses via `pread` / `io_uring` (zero `fault_around`, zero 128 KiB readahead, zero major faults, ~1.00× of 4 KiB page floor).
   - Move the PLE cache onto the GPU (**80 MiB**: `131,072 × 8` sets, 64-bit atomic tag directory + 72-byte IQ4_NL payload), enabled at **all** context sizes (`4K` through `32K+`, prefill and decode), with GPU-side n-gram hashing + deduplication before issuing misses.
   - Overlap the deduplicated miss reads behind Layer 0 execution on a separate CPU I/O thread / `io_uring` ring, joining before Layer 1.

### Track B — Close the 1,107 ms 8K / 32K Prefill Gap (Ranked by ms Impact)
1. **Routed MoE prefill (−200 to −275 ms):** Switch to register-streaming Q4_K/Q5_K/Q6_K dequant (`v_pk_fma_f16`, 0 B weight LDS) + `v_wmma_f32_16x16x16_f16`, raise token tile from `BM=64` → `BM=128`, pair Gate/Up intra-wave via `xor8`, and publish FP16 hidden directly.
2. **Hyperconnections prefill (−180 to −211 ms):** Move `d_res_hc` to BF16 (`16 KiB/tok`), extend `inv_rms` norm replay to prefill (eliminating the 64 MiB `d_xn_bf16` write), implement Split-K=8 9-wave fused down+inject on load-time 4-channel split-scale Q8_0, and use register-weight HC Up.
3. **QSA Attention & Scoring (−150 to −200 ms):** Replace scalar `qsa_score_blocks_kernel` with an 8-wave 2×2 WMMA tiled scorer (**~30–55 ms win at 8K, >4× larger at 32K**); replace 16-query union + 50 KiB LDS `qsa_shared_kv_prefill` with 4-query union + 4-wave 11.5 KiB LDS V-hoisted register-reuse consumer (**~115–135 ms win**).
4. **GDN Prefill (−150 to −184 ms):** Fuse conv1d + SiLU + Q/K L2-norm into the QKV+gate projection (**~73 ms win + eliminates 192 MiB `d_qkv_gate` & `split_qkv_z`**); decouple `C=32` WY chunk prep (`gdn_prep_card` across 2,048 WGs) from register-resident WMMA recurrence (`gdn_split_card`, **~95–120 ms win**).
5. **Dense Q8 & Remaining (−120 to −200 ms):** Add load-time 4-channel split-scale Q8_0 + BF16 router packing, migrate dense Q8 prefill to `128×256` register-weight `sitofp` scale-outside BF16 WMMA with BF16 outputs, and tune `prefill_ub` to `2048` (8K/16K) / `1024` (32K) once residuals/intermediates are BF16 to keep working sets inside the 32 MiB MALL.
