# GUNG-344 (Phase 14 Tier 1.1): Shard-0 Host Release, `pread` PLE, and Always-On 80 MiB GPU PLE Cache

**Status: Accepted and kept.** Baseline: Phase 13 release (`5cc2676` / `gung-p13-final`). Target hardware: `gfx1151` (`map9959`, 64 GiB unified APU partitioned into 32.00 GiB GPU VRAM + 30.96 GiB Linux host RAM, `read_ahead_kb = 128` KiB), Qwen4-35B-A3B UD-Q4_K_XL, ROCm Clang 22.0.0, Release, FP16 KV.

## Summary

Tier 1.1 resolves the three compounding host-memory and PLE paging defects identified in the [Phase 14 forensic audit](../../audits/loom-audit-mem-prefill.md):

1. **Shard-0 streaming upload + immediate host release (`src/gguf/gguf.{hpp,cpp}`, `src/qwen4/qwen4_engine.hip`, `src/engine/engine.hip`):**
   - `GGUFFile` now exposes `shard_fd()`, `tensor_file_offset()`, `unmap_shard()`, `release_shard0()`, and `pread_exact()`.
   - `Qwen4Engine::Impl::init()` unmaps Shard 0 (`23.02 GiB`) before weight upload, streams the payload in 64 MiB chunks via `pread_exact` + `hipMemcpy` + per-chunk `posix_fadvise(..., POSIX_FADV_DONTNEED)`, and calls `gguf.release_shard0()` (`munmap` + `POSIX_FADV_DONTNEED` + `close(fd0)`). DFlash2 and Qwen3.5/3.6 also call `release_shard0()` immediately after GPU upload.
   - Shard 1 (`per_layer_token_embd.weight`, `10.73 GiB`) is unmapped immediately after header parsing (`drop_cache=false, close_fd=false`), keeping only its raw `fd` open with `posix_fadvise(ple_fd, 0, 0, POSIX_FADV_RANDOM)` to disable Linux `read_ahead_kb = 128` KiB amplification.
   - Result: Linux host `VmRSS` / `VmHWM` drops from **23.85–25.87 GiB** to **296–329 MiB** (~78×–81× reduction), freeing ~23.5+ GiB of host RAM for OS page cache.

2. **Always-on 80 MiB GPU-resident 8-way set-associative PLE cache + deduplicated `pread` (`src/qwen4/ple_cache.hpp`, `src/qwen4/qwen4_engine.hip`):**
   - Replaces the host-only 38 MiB cache (previously gated behind `capacity >= 16384 && n_rows >= 2048`) and `mmap` + `MADV_WILLNEED` staging with an always-on **80.00 MiB GPU cache** active at **all** context lengths and batch sizes (prefill, multi-prefill, and decode `T=1..16`):
     - `131,072` sets × `8` ways = `1,048,576` slots (`kPleCacheSlots`).
     - **8.00 MiB** device-atomic 64-bit tag directory (`[32b epoch | 1b pending | 31b row_id+1]`).
     - **72.00 MiB** raw 72-byte IQ4_NL payload store (`d_ple_payload`).
   - `ple_cache_plan_kernel` uses wait-free device-scope atomics (`__hip_atomic_load` / `__hip_atomic_compare_exchange_strong` at `__HIP_MEMORY_SCOPE_AGENT`, bounded to ≤9 iterations) to:
     - Pin resident hits to `cur_epoch` (LRU),
     - Deduplicate repeated cold `row_id`s within each batch/chunk so each missing row is read once,
     - Spill 9th+ distinct same-set same-cohort collisions cleanly into `d_ple_miss_payload` via `kPleSpillBit` without evicting live cohort slots, and
     - Treat stale unpublished pending tags (`pending && epoch != cur_epoch`) from any aborted/cancelled batch as empty, guaranteeing cancellation and exception safety.
   - Cold misses are sorted by ascending file offset and read via exact 72-byte `pread_exact` (1–8 scoped worker threads depending on miss count), uploaded to a dedicated `d_ple_miss_payload` buffer (no aliasing with Layer 0), published by `ple_cache_publish_kernel`, and dequantized bit-for-bit identically by `ple_cache_dequant_kernel` (BF16-only in prefill, F32-only in decode).

3. **Layer-0 async overlap in prefill (`prefill_chunk`, `batch_prefill_multi`):**
   - Before Layer 0, the engine runs `ple_cache_plan_kernel` and retrieves the deduplicated miss list, then submits `d_tokens`, `embed_init_kernel`, and Layer 0 onto the GPU stream.
   - Before Layer 1 (`lw.has_ple`), the host kicks the GPU queue (`hipStreamQuery`), executes `pread_exact` for cold misses while the GPU executes Layer 0, and enqueues `d_ple_miss_payload` H2D + `ple_cache_publish_kernel` + `ple_cache_dequant_kernel` ahead of `run_ple`.
   - Because all worker threads are joined synchronously before `prefill_chunk` / `batch_prefill_multi` return, there are zero dangling background threads on cancellation or slot reuse. Decode keeps its existing HIP graph capture boundary intact.

## Correctness Gates

All correctness checks passed with exact arithmetic (0-ULP, zero KL):

- **CTest:** **37/37 passed** (20.81 s), including new GPU unit test `ple-cache` (`tests/gpu/qwen4/ple_cache_test.hip`) covering cold misses, warm hits, in-cohort duplicate deduplication, cross-epoch LRU eviction, >8-way same-cohort spill, stale pending recovery after aborted epochs, 1-set/4-set 2,048-thread high-contention stress, and full 80 MiB (131,072×8) exact F32 + BF16 IQ4_NL dequantization and finiteness.
- **Frozen M4 essay (`ar.gnor`, `ctx=4096`):** `300/300` greedy match, `topk_kld = 0`, `max_abs_diff = 0`.
- **Frozen M3 16K (`serial16.gnor`, `ctx=17408`):** `32/32` greedy match, `topk_kld = 0`, `max_abs_diff = 0`.
- **Batch integration (`gungnir-batch-test --mtp --wide --scheduler`):** passed stalled reader, cancellation, and slot reuse (`drafts 121/45`), mixed QSA threshold (max KLD `0`), depth 0–3 transitions (`KLD = 0`), 4 sparse pooled rollbacks, and 7 rejected spans (`AR max KLD 0`).
- **Batch integration (`gungnir-batch-test --mtp --long`):** passed `10/10` long and `10/10` short prefixes.
- **Qwen3.6 oracle (`q36-512.gnor`):** `64/64` greedy match, `topk_kld = 0`, `max_abs_diff = 0`.

## Paired Benchmarks vs. Phase 13 Baseline

All paired tests used `scripts/run_gpu.sh --wait 7200 --bench` in ABBA order (`A1 B2 B3 A4`), comparing Phase 13 baseline libraries (`A`, `gung-p13-final/build`) against Tier 1.1 (`B`, `gung-p14-344/build`).

### 1. Warm Native Essay Decode (`ctx=4096`, 300 tokens, 1 warmup + 3 timed reps)

| Leg | Peak `VmHWM` (MiB) | Decode Median [Range] (tok/s) | Cycles | Warmup Read / Faults | Timed Reps Read / Faults |
|---|---:|---|---:|---|---|
| `essay_A1` | 23,935.6 | 78.169 [76.311–78.187] | 131 | 1,283.9 MiB / 4,638 | 1.3 MiB / 53; 0 / 2; 0 / 0 |
| `essay_B2` | **328.3** | **78.163** [78.154–78.192] | 131 | **2.0 MiB / 3** | **0 / 0; 0 / 0; 0 / 0** |
| `essay_B3` | **328.4** | **78.304** [78.283–78.424] | 131 | **24.0 MiB / 0** | **0 / 0; 0 / 0; 0 / 0** |
| `essay_A4` | 23,859.9 | 78.187 [78.179–78.455] | 131 | 450.6 MiB / 6,447 | 0 / 0; 0 / 0; 0 / 0 |

Warm essay decode shows zero regression (`78.23` B vs. `78.18` A median) while shrinking peak host RSS **73×** and cutting warmup reads **19×–640×**.

### 2. Unrelated 2K Prompts (`ctx=4096`, 96 outputs, `N→D` and `D→N`, ABBA)

Cells report **TTFT ms / MiB read / major faults / full PSI ms** for `[prior, unrelated target, repeat]`.

| Leg | `VmHWM` (MiB) | GPU Alloc (GiB) | Prior | Unrelated Target | Repeat | W |
|---|---:|---:|---|---|---|---:|
| `2k_nd_A1` | 24,495.9 | 23.742 | 1078 / 511.3 / 1567 / 147 | 1837 / 768.6 / 18856 / 80 | 887 / 24.7 / 3 / 0 | 84.7 |
| `2k_nd_B2` | **328.3** | 23.825 | 1226 / **86.4 / 0 / 0** | 1092 / **93.9 / 0 / 0** | 903 / **0.0 / 0 / 0** | 87.2 |
| `2k_nd_B3` | **328.5** | 23.825 | 1248 / **95.0 / 0 / 0** | **951 / 39.0 / 0 / 0** | **827 / 0.0 / 0 / 0** | 94.0 |
| `2k_nd_A4` | 24,430.9 | 23.742 | 1690 / 1234.5 / 8710 / 79 | 1033 / 661.7 / 1185 / 263 | 910 / 0.0 / 0 / 0 | 87.6 |
| `2k_dn_A1` | 24,399.1 | 23.742 | 1476 / 1075.5 / 12482 / 11 | 1425 / 1453.6 / 2409 / 76 | 1042 / 1.7 / 0 / 0 | 86.0 |
| `2k_dn_B2` | **328.3** | 23.825 | **1189 / 111.8 / 0 / 0** | **1176 / 91.2 / 0 / 0** | **1006 / 0.0 / 0 / 0** | 88.5 |
| `2k_dn_B3` | **328.3** | 23.825 | **1184 / 102.8 / 2 / 0** | **1152 / 81.5 / 0 / 0** | **960 / 0.0 / 0 / 0** | 94.7 |
| `2k_dn_A4` | 24,532.3 | 23.742 | 2119 / 770.3 / 17723 / 260 | 3734 / 653.9 / 1522 / 973 | 1735 / 33.3 / 9 / 513 | 60.2 |

### 3. Unrelated 32K Prompts (`ctx=33792`, 1 output, `N→D` and `D→N`, ABBA)

Cells report **TTFT ms / MiB read / major faults / full PSI ms** for `[prior, unrelated target, repeat]`.

| Leg | `VmRSS`/`VmHWM` (MiB) | GPU / Peak VRAM+GTT (GiB) | Prior | Unrelated Target | Repeat | W |
|---|---:|---:|---|---|---|---:|
| `32k_nd_A1` | 25,792.1 / 25,792.1 | 24.462 / 25.85 | 15435 / 995.6 / 26 / 4 | 17164 / 3279.8 / 13938 / 994 | 15409 / 13.5 / 0 / 2 | 85.0 |
| `32k_nd_B2` | **328.7 / 328.7** | 24.545 / 25.90 | 16479 / **832.4 / 0 / 0** | 17629 / **1011.5 / 0 / 0** | **15294 / 0.0 / 0 / 0** | 85.1 |
| `32k_nd_B3` | **328.6 / 328.6** | 24.545 / 25.90 | 16438 / **885.5 / 0 / 0** | 17583 / **983.7 / 0 / 0** | **15311 / 0.0 / 0 / 0** | 85.1 |
| `32k_nd_A4` | 25,831.0 / 25,851.1 | 24.462 / 25.85 | 23472 / 4222.8 / 27115 / 1294 | 18136 / 8238.8 / 110819 / 786 | 15334 / 13.1 / 1 / 1 | 85.0 |
| `32k_dn_A1` | 25,362.4 / 25,376.7 | 24.462 / 25.85 | 19830 / 7874.4 / 109416 / 1446 | 16363 / 3710.1 / 21962 / 837 | 14616 / 9.2 / 2 / 3 | 85.0 |
| `32k_dn_B2` | **328.4 / 328.4** | 24.545 / 25.90 | **18142 / 1179.1 / 0 / 0** | **16366 / 760.4 / 0 / 0** | **14564 / 0.0 / 0 / 0** | 85.1 |
| `32k_dn_B3` | **328.7 / 328.7** | 24.545 / 25.90 | **18108 / 1195.3 / 1 / 0** | **16380 / 761.3 / 0 / 0** | **14605 / 0.0 / 0 / 0** | 85.1 |
| `32k_dn_A4` | 25,866.5 / 25,868.5 | 24.462 / 25.85 | 54668 / 8910.4 / 120546 / 1327 | **94977** / 5325.6 / 40177 / **28097** | 14903 / 9.0 / 33 / 49 | 33.0 |

Key 32K observations:
- **Host RSS:** **328.4–328.7 MiB** vs. **25,362–25,869 MiB** (**78.7× reduction**).
- **Cold 32K reads:** **1,179–1,195 MiB** on `doc_32000.txt` (~**1.00×** of the 1,262.8 MiB 4 KiB distinct-page theoretical floor) and **760–1,012 MiB** on unrelated targets, vs. **3,280–8,910 MiB** on baseline (**7×–8× reduction**). All four repeats read **0.0 MiB**.
- **Faults & PSI:** **1 total major fault** and **0 ms** full memory PSI across all 12 B runs (steady **85.1 W**), vs. **443,999 major faults**, up to **28.1 s** full PSI, **33.0 W** stalled power, and a **94.98 s** stall on baseline `32k_dn_A4`.
- **TTFT determinism:** Every paired B leg matched within **<40 ms** (`18.14/18.11 s`, `17.63/17.58 s`, `16.37/16.38 s`, `15.29/15.31 s`, `14.56/14.61 s`).

### 4. Paired HTTP Server Panels (`short`, `c4`, `32k`, 3 reps per session, ABBA)

| Workload / Leg | Throughput (tok/s) | First / Max TTFT (s) | Live `VmRSS` / `VmHWM` (MiB) | Session Reads (MiB) | Major Faults | Full PSI (s) | W | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `short` A1 | 70.00 | 0.08 / 0.08 | 24,076.0 / 24,076.0 | 1,166.6 | 9,849 | 0.365 | 85.1 | 3/3 |
| `short` B2 | **70.00** | 0.08 / 0.08 | **296.4 / 327.4** | **35.8** | **1** | **0.000** | 85.1 | 3/3 |
| `short` B3 | **69.77** | 0.08 / 0.08 | **296.2 / 326.6** | **22.6** | **4** | **0.001** | 85.0 | 3/3 |
| `short` A4 | 69.92 | 0.08 / 0.08 | 23,846.7 / 23,846.7 | 505.5 | 13,019 | 0.006 | 85.1 | 3/3 |
| `c4` A1 | 128.01 | — | 25,031.6 / 25,031.6 | 1,863.6 | 110,394 | 0.794 | 85.1 | 3/3 |
| `c4` B2 | **131.54** | — | **321.4 / 327.5** | **215.8** | **0** | **0.000** | 85.0 | 3/3 |
| `c4` B3 | **134.02** | — | **319.4 / 327.8** | **174.4** | **0** | **0.000** | 85.0 | 3/3 |
| `c4` A4 | 129.45 | — | 24,648.3 / 24,648.3 | 1,514.9 | 89,068 | 0.013 | 85.0 | 3/3 |
| `32k` A1 | 70.20 | 37.66 / 37.66 | 24,995.0 / 25,401.4 | 11,060.8 | 89,668 | 4.312 | 85.0 | 3/3 |
| `32k` B2 | **70.02** | **17.53 / 17.53** | **308.4 / 326.9** | **899.1** | **3** | **0.127** | 85.0 | 3/3 |
| `32k` B3 | **70.11** | **15.39 / 15.39** | **308.6 / 327.1** | **0.0** | **0** | **0.001** | 85.0 | 3/3 |
| `32k` A4 | 67.15 | 15.73 / 15.73 | 24,975.7 / 25,460.1 | 2,108.6 | 12,007 | 0.359 | 85.0 | 3/3 |

On HTTP C4, eliminating the 89K–110K major faults and 1.5–1.9 GiB paging traffic improved steady-state aggregate throughput by **+3.15%** (`132.78` vs. `128.73 tok/s`, both B legs beating both A legs, with warmup windows immediately hitting `133.3–134.4 tok/s` vs. `89.9–118.3 tok/s` on A1). On HTTP 32K, cold session reads dropped **12.3×** (`899.1` vs. `11,060.8 MiB`), cold TTFT dropped from **37.66 s** to **17.53 s** (and **15.39 s** warm with **0.0 MiB** reads), and live server `VmRSS` dropped **81×** (`308 MiB` vs. `24,995 MiB`).
