# Forensic Synthesis: What Gungnir Is Missing vs Loom 0.3.0 (GUNG-338)

Offline forensic synthesis of the pinned Loom 0.3.0 program tree (`da364845`),
compiled `gfx1151` HSACO output (`loom-compile`), IRPF v2 traces
(`single-full.irpf`, `fine-full.irpf`, `fine-c4.irpf`, `fl-full.irpf`), and
server telemetry against Gungnir Phase 13 (`1989120`) and the post-13 Q4_K
trials (`d471c24`).

* [Routed MoE ISA & bandwidth audit (GUNG-339)](loom-audit-moe.md)
* [Dense Q8, HC, shared, router, PLE & target head (GUNG-340)](loom-audit-dense.md)
* [Speculation, C4 width, draft/commit & wall overhead (GUNG-341)](loom-audit-spec.md)
* [Memory residency, PLE cache & 8K/32K prefill (GUNG-342)](loom-audit-mem-prefill.md)

## Headline conclusion

**We were optimizing 1–2% slices of a 40–69% multi-layer gap — and several
of our largest losses are pure implementation bugs or missing exact kernels,
not precision tradeoffs.** Even with **forced MTP** (no DFlash2), Loom beats
Gungnir by **+36% solo** (95.3–98.0 vs 69.9 tok/s), **+31% at 32K** (92.1 vs
70.2 tok/s, pure MTP vs pure MTP), and **+69% on C4** (219.7 vs 129.5 tok/s).
IRPF interval unions also prove **0.00 ms of inter-kernel overlap** inside
Loom's passes: its advantage is per-kernel memory efficiency, exact weight
packing, zero-paging residency, lazy GDN commit, and wider multi-stream
verification.

---

## 1. Full millisecond accounting

### Single-stream short decode (299 decoded tokens, forced MTP vs forced MTP)

| Component | Gungnir P13 MTP (ms/pass) | Loom MTP (ms/pass) | Gap (ms/pass) | Root cause |
|---|---:|---:|---:|---|
| Routed MoE (40L) | 9.69 | 6.90 | **+2.79** | 16 KiB LDS `x` staging + LDS-capped 4 w/SIMD + `pipeline(2)` + all 4 formats FP16 WMMA (192 vs 137 GB/s) |
| Target head | 1.82 | 0.81 | **+1.01** | Approximate 2.25-bit 143 MB screen (`12.25` fixed margin, no exact upper bound); exact C4 head is 1.93 ms (216 GB/s) |
| Hyperconnections (81×) | 3.12 | 2.21 | **+0.91** | 65-WG atomic-sync `hc_fused_cdu_le4` with **pre-barrier weight preloads** + 4-row Q8 pack + BF16 residuals |
| Shared expert (40×) | 1.65 | 0.78 | **+0.87** | Gungnir launches **16 CTAs on a 40-CU GPU** (60% CUs idle, 68 GB/s vs Loom's 128-WG 174 GB/s) |
| Router + top-8 (40×) | 1.18 | 0.44 | **+0.75** | All 40 F32 router matrices are **BF16-exact** (halves 83.9 → 41.9 MB/pass at 0-ULP) + fused top-8 |
| Dense Q8 (QKVZ, out, QSA) | 7.15 | 6.66 | **+0.49** | Load-time **4-row** Q8 permutation + 4×4 block-diagonal BF16 WMMA (0 LDS, 0 split-K barriers) |
| PLE projections | 0.51 | 0.23 | **+0.28** | Scalar `bf16_matvec` (63–91 GB/s) vs coalesced split-K8 BF16 WMMA (171–215 GB/s) |
| GDN + state commit/rollback | 1.16 | 0.67 | **+0.49** | Loom deferred ring commit (`60 µs`, zero snapshots) vs Gungnir 63 MB snapshots + `524 µs` restore |
| Draft propose + warm | 2.15 | 2.11 | +0.04 | Loom 75.8 MB Q4_0 compact head (`0.354 ms/rd`) + `min_prob=0.85` vs Gungnir 110 MB Q6_K (`0.483 ms/rd`) |
| QSA attn + combine + misc | 0.40 | 0.78 | −0.38 | Gungnir skips QSA index/select below 2,051 tokens |
| Wall / sync / PLE tail | ~0.05 (native) | ~0.45 | −0.40 | Native warm; HTTP Gungnir adds 1–5 ms/pass from PLE page faults |
| **Wall cycle time (unprofiled)** | **28.31 ms** (151 passes) | **21.35 ms** (146 passes) | **+6.96 ms** | **69.95 vs 95.3–98.0 tok/s** (146 vs 151 passes adds +3.4% via `min_prob=0.85`) |

### Four-stream C4 decode (per epoch, HTTP steady state)

| Component | Gungnir P13 C4 (`4×2=8`) | Loom C4 (`4×4≤16`) | Gap (ms/ep) | Root cause |
|---|---:|---:|---:|---|
| Routed MoE (40L) | 20.90 | 15.93 | **+4.97** | 1-pass `s4` up to 16 uses (zero duplicate group reloads) + 16 KiB LDS + `pipeline(2)` (~200 vs 129 GB/s) |
| Hyperconnections (81×) | 4.13 | 2.79 | **+1.35** | Gungnir `hc_up_collapse_wmma_kernel<8>` executes **65 `__syncthreads()`/call (5,265 barriers/pass!)** vs Loom's 1-barrier 4-wave kernel |
| Exact target head | 3.30 | 1.98 | **+1.33** | Loom **disables screening** on C4 and hits **216 GB/s** via 2-wave/WG LDS Q6_K unpacking (zero split-K barriers) |
| Router + top-8 + tasks | 1.56 | 0.63 | **+0.93** | BF16-exact router pack (0-ULP) + O(1) LDS histogram `q4_fast_routes_le16` |
| Shared expert | 1.82 | 1.05 | **+0.77** | Fused 128-WG `q4_shared_bf16_m9_16` vs 3 unfused launches |
| GDN + commit/rollback | 3.38 | 2.04 | **+1.34** | Deferred ring (`166 µs`) vs 252 MB/pass snapshots + `~750 µs` restores |
| PLE projections | 0.96 | 0.24 | **+0.72** | Scalar BF16 matvec (42 GB/s) vs coalesced BF16 WMMA (215 GB/s) |
| Dense Q8 | 7.90 | 7.48 | **+0.42** | 4-row Q8 permutation + `nodup` half-wave split (0 barriers vs 7 barriers) |
| Draft + warm + QSA/misc | ~2.50 | ~3.67 | −1.17 | Gungnir `draft_spans` ungraphed; Loom drafts 4×8=32 DFlash2 or 4×3 MTP in ~2.9 ms |
| **HTTP paging / faults / sync** | **+3.1–4.5 ms** | **~0.60 ms** | **+3.0–3.9** | **102K–107K major faults / 1.1–1.6 GB reads** in Gungnir HTTP C4 vs 0 faults in Loom |
| **Unprofiled HTTP epoch** | **~50.5 ms** (`6.55 tok/ep`) | **~34.7 ms** (`7.60 tok/ep`) | **+15.8 ms** | **129.5 vs 218.8 tok/s (+69%)**: 1.46× faster epoch × 1.16× more tokens/epoch (`4×4` vs `4×2`) |

---

## 2. Why our Phase 13 & post-13 trials missed

Every single rejected trial now has an exact mechanical explanation:

1. **Why GUNG-331/336/337 32-channel Q4_K WMMA still lagged Loom by ~0.9 ms (3.20 vs 2.28 ms):**
   We read FP16 activations from **global memory** inside the K-loop (41 `global_load_b128` vs Loom's 13), lacked the **16 KiB LDS** activation staging + deliberate **4-wave/SIMD LDS occupancy cap** (L1D-clean), lacked **2-stage software pipelining** (`pipeline(2)`), converted only 24 of 80 routed matrices, and bridged back through a noisy 42.4 dB Q8 requantizer to integer down (which also hurt acceptance and failed held-out Story/Ledger gates).
2. **Why GUNG-322 Q6_K down WMMA regressed (+2.36 ms):**
   It used 16 channels/wave with cross-lane `replicate()` shuffles and byte-by-byte Q6_K loads instead of Loom's 32 channels/wave + 16 KiB LDS + 14 aligned `global_load_b128` per superblock.
3. **Why GUNG-323 cooperative HC regressed (−1.2%):**
   It launched 130 CTAs via `hipLaunchCooperativeKernel` near the 140-block residency cliff with **zero pre-barrier weight preloading** (118/130 CTAs idle at barrier 1), versus Loom's 65-WG atomic-sync kernel that preloads `down_inject` slab 0 before barrier 1 and `up_weight` `gi=0` before barrier 2.
4. **Why GUNG-325 split-scale Q8 & BF16 dense regressed:**
   `split_q8_in_place` permuted *within* one row instead of *across 4 adjacent rows* (leaving adjacent rows 2–4 KiB apart), and `dense_rq8_bf16` wasted 13/16 WMMA M-rows at M=1..4 instead of folding 4 K-blocks × 4 tokens into a 16×16 block-diagonal WMMA.
5. **Why GUNG-326 BF16 head regressed at narrow widths and hit 2.48 ms at width 8:**
   It used 211 VGPRs and split-K reductions instead of Loom's 2-wave/WG cooperative LDS Q6_K unpacking (zero split-K barriers, 1.93 ms = 216 GB/s exact).
6. **Why GUNG-328 async PLE lookahead still hit 85.72 s and 3 timeouts:**
   `GGUFFile` keeps **all 23.57 GiB of Shard 0 faulted in Linux host RSS** (out of 30.96 GiB host RAM!), leaving <3 GiB for PLE. Lookahead also kept `mmap` + `MADV_WILLNEED` (105–155 KiB read amplification per 72-byte row) and ran 8 faulting threads concurrently with GPU compute, triggering 42 s of `memory.full` PSI direct reclaim.
7. **Why GUNG-316 C4 4×4=16 and hybrid DFlash2 regressed:**
   At width 16, Gungnir's verify jumped from 42.2 to 65.5 ms (vs Loom's 32.6 ms), blind unpruned drafting collapsed acceptance, 12 GDN snapshots wrote 755 MB/pass, and `draft_spans` was ungraphed.

---

## 3. Prioritized engineering roadmap

Ordered by **highest ROI, lowest risk, and strict separation of exact wins from arithmetic changes**:

### Tier 1 — Zero-Risk Exact Wins & Memory Fix (no accuracy gate risk, immediate +15–30% HTTP/C4 & eliminates 85 s stalls)
1. **Fix double-resident Shard 0 + `pread` PLE + always-on 80 MiB GPU 8-way PLE cache** (`GUNG-342`):
   - Unmap / `POSIX_FADV_DONTNEED` Shard 0 immediately after `hipMemcpy` to VRAM (drops `VmRSS` from ~25.8 GiB to <500 MiB, freeing ~23.5 GiB of host RAM!).
   - Replace `mmap` + `MADV_WILLNEED` PLE gathers with `pread`/`io_uring` + an always-on 80 MiB GPU-resident 8-way associative PLE cache (1.05M slots) active at all context lengths and decode, overlapping Layer 0 with miss I/O.
   - **Impact:** Eliminates the 85 s TTFT stalls, cuts cold 32K reads from 8.7–11.1 GB to ~1.26 GB (1.00× page floor), cuts warm 32K/short/C4 reads to <50 MiB, and immediately recovers **+3–4.5 ms/epoch (~+8–10%)** on HTTP C4 and short decode.
2. **Shared gate/up: 16 CTAs → 128 CTAs** (`GUNG-340`):
   - Fix `qwen4_shared_gu_silu_quant_kernel<8>` launching only 16 CTAs on 40 CUs.
   - **Impact:** **−0.70 to −0.78 ms** MTP, **−0.50 to −0.56 ms** C4, 0-ULP.
3. **BF16-exact router in-place pack + fused top-8** (`GUNG-340`):
   - Pack BF16-exact F32 `ffn_gate_inp` / `ffn_gate_inp_shexp` to BF16 at load time (halves 83.9 → 41.9 MB/pass, 0-ULP) and fuse projection + shared gate + top-8 + grouping.
   - **Impact:** **−0.65 to −0.75 ms** MTP, **−0.80 to −0.93 ms** C4, 0-ULP.
4. **C4 HC Up 65-barrier fix (`hc_up_collapse_wmma_kernel<8>`)** (`GUNG-340`):
   - Replace the 65-barrier loop (5,265 barriers/pass) with a 1-barrier 4-wave (1 wave/stream) kernel.
   - **Impact:** **−0.70 to −0.78 ms** C4, 0-ULP.
5. **Exact 2-wave LDS-staged Q6_K target head (wide/C4)** (`GUNG-340`):
   - Cooperative 4-lane/row LDS Q6_K unpacking, zero split-K barriers, full 248,320 vocab.
   - **Impact:** **−1.10 to −1.30 ms** C4 (exact, no screening).
6. **Coalesced split-K8 BF16 WMMA for `ple_key`/`ple_value` (+ `idx_k`/`idx_q`)** (`GUNG-340`):
   - **Impact:** **−0.25 to −0.35 ms** MTP, **−0.70 to −0.80 ms** C4.
7. **Deferred GDN ring commit (replacing 63–252 MB/pass snapshots + `restore_snapshot`) + graphed C4 drafting + `min_prob` early-stop** (`GUNG-341`):
   - Capture 16.64 KB/tok/layer during verify, append accepted tokens in `~60–166 µs`, fold lazily in next `gdn_decode`; graph `draft_spans` and stop low-confidence drafts early.
   - **Impact:** **−0.45 ms** MTP, **−1.30+ ms** C4, unlocks deeper C4 speculation without 755 MB snapshot blowup.

*Combined Tier 1 exact savings alone:* **~2.8–3.2 ms/pass** on solo MTP (**~78–80 tok/s** warm, meeting the Phase 13 milestone with unchanged target arithmetic!) and **~8–10 ms/epoch** on HTTP C4 (**~160–165 tok/s** even before widening from `4×2` to `4×4`!).

### Tier 2 — Unified FP16/BF16 Trunk & All-4-Format MoE (closes the remaining decode gap to ~90–95 solo / ~205–218 C4)
8. **All-4-format 32-channel WMMA MoE with 16 KiB LDS `x` staging, 4-w/SIMD LDS cap, `pipeline(2)`, direct FP16 hidden, and 1-pass `s4` (1..16 uses)** (`GUNG-339`):
   - Qualify all four formats (`Q4_K`/`Q5_K` gate/up, `Q5_K`/`Q6_K` down) together so zero Q8 bridge noise enters the hidden state; check held-out FP32 KL across all three workloads.
   - **Impact:** **−2.5 to −2.8 ms** MTP, **−4.5 to −5.0 ms** C4, and **unlocks `4×4=16` C4** (+15% tokens/epoch!).
9. **4-row cross-channel Q8_0 load-time permutation + 4×4 block-diagonal BF16 WMMA + 65-WG atomic-sync HC with pre-barrier weight preloading** (`GUNG-340`):
   - **Impact:** **−1.2 to −1.5 ms** MTP, **−0.8 to −1.0 ms** C4 (unifying trunk activations on BF16).
10. **Optional exact/bounded head acceleration or Q4_0 compact MTP draft head** (`GUNG-340`, `GUNG-341`):
    - Compact Q4_0 MTP draft head saves ~0.25 ms/pass losslessly (target stays exact); if target head screening is ever explored, require a rigorous Cauchy-Schwarz per-row residual upper bound with exact fallback rather than Loom's unverified fixed `12.25` margin.

### Tier 3 — Prefill Architecture (closes the 1,107 ms / 42% 8K & 32K prefill gap)
11. **MALL-fit `T=2048` BF16 prefill arena + 4 prefill kernel upgrades** (`GUNG-342`):
    - Shrink prefill intermediates from FP32 `T=4096` (64–192 MiB/tensor spilling MALL) to BF16 `T=2048` (≤32 MiB).
    - Upgrade QSA scoring to WMMA (`−40–55 ms`), QSA attention to 4-query union V-hoisted (`−120–140 ms`), HC to zero-`normalized` `inv_rms` (`−200 ms`), GDN to fused conv/norm + 2-stage `C=32` WY (`−180 ms`), and routed prefill to register-streaming `BM=128` (`−250 ms`).
    - **Impact:** ~**1,000–1,100 ms** saved at 8K (**2,440 → ~3,400 tok/s**).
