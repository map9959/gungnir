# GUNG-340: Forensic Audit of Loom Non-Routed Decode Advantage

Offline forensic comparison of the pinned Loom 0.3.0 card and IRPF traces
(`da364845`, `single-full.irpf`, `fine-full.irpf`, `fine-c4.irpf`) against
Gungnir (`d471c24`, Phase 12/13 traces `hip-m4` and `finite-c4`, and Phase 13
trials `199b4a5` / `bb9e509` / `0ff6466`) on gfx1151 (`map9959`).

## Executive summary

In the [Phase 12 target verification table](../history/11-13-verification/phase12.md#target-verification),
Loom beat Gungnir by **4.45 ms** in MTP non-routed GPU time (17.01 → 12.77 ms
before Phase 12 HC, **4.17 ms** post-Phase 13 at 16.67 → 12.50 ms) and by
**5.88 ms** (~6.0 ms) in C4 non-routed GPU time (22.94 → 17.06 ms, even though
Loom's C4 M16 path carries 16-row capacity versus Gungnir's 8 rows).

Re-bucketing both traces apples-to-apples exposes **six concrete mechanisms**
behind the entire non-routed gap — several of which are completely exact
(0-ULP) and much simpler than full trunk precision changes:

1. **Target head (+1.01 ms MTP, +1.33 ms C4 — two different mechanisms!):**
   - In **MTP**, Loom uses a **heuristically approximate** two-stage 2.25-bit
     screened head (`screen_weights.loom` + `@flash_next_project_logits_screened`)
     that reads **143.03 MB** instead of **417.18 MB** (2.92× fewer bytes),
     recomputing only tiles within a fixed `12.25` coarse-logit margin. There is
     **no provable worst-case error bound**; median gated recompute is 0.094 ms
     (mean 0.239 ms, max 1.865 ms across 146 passes).
   - In **C4 M16**, Loom **disables screening** (`head_screen_route` rejects
     `dot_packet == 4`) and runs its **exact unscreened** `@head_q6_k_wmma_m16`
     in **1.933 ms (216 GB/s — 98% of DRAM roofline)** versus Gungnir's
     **3.263 ms** INT8 WMMA (+1.33 ms) and rejected `GUNG-326` BF16 WMMA
     (2.481 ms, 211 VGPRs). Loom wins by using **2 waves/WG (no split-K)** and
     cooperative LDS Q6_K unpacking with zero redundant `ql`/`qh` loads.
2. **Hyperconnections (+0.91 ms MTP post-P12 / +1.21 ms vs P11; +1.35 ms C4):**
   - In **MTP**, Loom fuses all 78 interior triples into 65-WG `@hc_fused_cdu_le4`
     (26.93 µs/call = 2.102 ms) using a normal indirect launch + 4-word device
     atomic barrier, **preloading slab 0 of `down_inject` and `gi=0` of
     `up_weight` BEFORE each barrier** while combining 4-row split-scale 512 B
     coalesced BF16 WMMA down, wave32 butterfly BF16 up, and BF16 residuals.
     Gungnir's `GUNG-323` `hc_grid` failed (+0.33 ms untraced regression)
     because it launched 130 CTAs via `hipLaunchCooperativeKernel` near the
     140-block residency ceiling with zero pre-barrier prefetch, keeping
     118/130 blocks idle at barrier 1 and 66/130 idle at barrier 2 around the
     unpermuted scalar Q8 kernels.
   - In **C4**, Gungnir's `hc_up_collapse_wmma_kernel<8>` executes **65
     `__syncthreads()` per call (5,265 barriers/pass!)** (`1.900 ms`), whereas
     Loom's `@hc_up_s4_16f_100` executes **1 barrier/call** (`1.123 ms`,
     **+0.78 ms** from HC up alone), plus fused down+post (+0.34 ms) and BF16
     combine+norm (+0.24 ms).
3. **Shared expert (+0.87 ms MTP, +0.77 ms C4):**
   - In **MTP**, Gungnir's `qwen4_shared_gu_silu_quant_kernel<8>` launches only
     **16 CTAs on a 40-CU GPU** (leaving 60% of CUs idle!) so each CTA owns one
     32-element Q8_1 quantization group (`1.281 ms` = 32.1 µs/call vs Loom's
     128-WG `@q4_shared_bf16_g2_le4_2w` at `0.501 ms` = 12.5 µs/call: **+0.78 ms**
     in a single kernel!).
   - In **C4**, Gungnir splits shared gate/up into three launches (two 32-CTA
     `wmma_wide_kernel` + `silu_mul_quant` = `1.260 ms`) versus Loom's fused
     128-WG 0-LDS `@q4_shared_bf16_m9_16` (`0.701 ms`, **+0.56 ms**), plus
     faster `shared_down` (`0.345` vs `0.558 ms`, **+0.21 ms**).
4. **Router + top-8 + grouping (+0.75 ms MTP, +0.93 ms C4):**
   - All 40 layers' F32 `ffn_gate_inp.weight` (`256 × 2048`) and
     `ffn_gate_inp_shexp.weight` (`1 × 2048`) are **BF16-exact** (zero low 16
     bits). Loom packs them in place to BF16 (`flash_next_prepare_bf16_rows`),
     **halving router weight traffic from 83.9 MB to 41.9 MB/pass at 0-ULP**,
     and fuses projection + shared gate + top-8 + softmax via a last-WG atomic
     epilogue (`@q4_route_fused_top10`: `0.433 ms` vs Gungnir's 3 unfused
     launches at `1.183 ms` in MTP; `0.631 ms` vs `1.556 ms` in C4).
5. **Dense Q8 projections (+0.49 ms MTP, +0.42 ms C4, excluding shared down):**
   - Loom permutes Q8_0 weights **in place across 4 output rows**
     (`[K/32][4]` f16 scales + `[K/32][4][32]` i8 codes), turning 4 rows × 4
     K-blocks into **512 B contiguous bursts**. For M≤4 (`q8_dec_g4_le4_*`), it
     folds 4 K-blocks × 4 tokens into a 16×16 BF16 WMMA as a **4×4
     block-diagonal product** (0 LDS, 0 barriers, 88 VGPRs, 197–212 GB/s). For
     M≤16 (`q8_dec_m16_nodup_*`), each wave owns 16 cols with zero-duplicate
     half-wave loads + `xor(16)` swap (0 LDS, 0 barriers). Gungnir's rejected
     `GUNG-325` `split_q8_in_place` only permuted *within* 1 row (no cross-row
     coalescing), and `dense_rq8_bf16` kept 8-wave split-K + 8 KiB LDS +
     underfilled M=1..3 tiles + extra FP32→BF16 cast launches.
6. **PLE BF16 projections (+0.28 ms MTP, +0.72 ms C4) and GDN (+0.23 ms MTP,
   +0.75 ms C4):**
   - Gungnir's scalar `bf16_matvec_kernel` drops to **63–91 GB/s (MTP)** and
     **42–45 GB/s (C4)** on `ple_key` (`[8192, 2048]`, 33.55 MB) + `ple_value`
     (`2048 × 2048`, 8.39 MB), taking **0.502 ms (MTP)** and **0.943 ms (C4)**
     for two dispatches versus Loom's coalesced split-K8 BF16 WMMA
     `@qsa_index_dot_coal_dyn` at **0.202 ms (MTP)** and **0.211 ms (C4)**
     (171–215 GB/s).
   - Meanwhile, Gungnir is already **0.38–0.39 ms faster** than Loom on
     short-context QSA (skipping `idx_q_proj` and pool/score/select below
     2,051 tokens) and `experts_combine`.

---

## Apples-to-apples non-routed breakdown

### Accounting boundaries in the Phase 12 summary table

Decoding `single-full.irpf` (146 forced-MTP pairs of `cb=27/26`, 99.81 MHz, 0
drops) and `fine-c4.irpf` (last 200 M16 pairs of `cb=41/40`, 0 drops) against
Gungnir's Phase 13 `hip-m4.sorted` (18 timed width-3 passes) and
`finite-c4.sorted` (235 timed width-8 passes) reveals three bucketing
differences in the [Phase 12 table](../history/11-13-verification/phase12.md#target-verification):

- **Shared expert down (`40 × 2048 × 512`):** Both engines route `shared_down`
  through their dense Q8 kernel (`q8_dec_g4_le4_4w` / `q8_dec_m16_nodup_2w` in
  Loom; `qwen4_q8_gemv_kernel` / `wmma_wide_kernel` in Gungnir), so Phase 12
  counted `shared_down` inside **Dense Q8** on both sides (`0.274 ms` MTP /
  `0.345 ms` C4 in Loom; `0.368 ms` MTP / `0.558 ms` C4 in Gungnir).
- **Shared expert gate/up in C4:** Gungnir C4 ran `wmma_wide_kernel` for
  `sh_gate` + `sh_up` (`1.185 ms`, counted in Phase 12 **Dense Q8 = 9.68 ms**),
  leaving only `silu_mul_quant` (`0.075 ms`) in Remaining; Loom C4 ran
  `q4_shared_bf16_m9_16` (`0.701 ms`), counted in **Remaining**.
- **`gdn_beta_alpha_q8` (`30 × 64 × 2048`):** Phase 12 counted Loom's
  `gdn_beta_alpha_q8` (`0.186 ms` MTP / `0.193 ms` C4) under **GDN**, whereas
  Gungnir's `beta_alpha` (`0.186 ms` MTP / `0.304 ms` C4) ran inside Q8 GEMV /
  `wmma_wide_kernel` under **Dense Q8**.

The table below puts every identical mathematical operator in the exact same
bucket for both engines (median ms per target pass; sum of component medians
matches pass non-routed total to <0.05 ms).

| Non-routed family (apples-to-apples) | Gungnir MTP-3 | Loom MTP (≤4) | MTP Δ | Gungnir C4-8 | Loom C4 (M16) | C4 Δ |
|---|---:|---:|---:|---:|---:|---:|
| **Dense Q8 (excl. shared down)** | **7.152** | **6.658** | **+0.494** | **7.904** | **7.482** | **+0.422** |
| — GDN QKV+Z (`30 × 12288 × 2048`) | 3.843 | 3.645 | +0.198 | 4.439 | 3.950 | +0.489 |
| — GDN `ssm_out` (`30 × 2048 × 4096`) | 1.516 | 1.370 | +0.146 | 1.561 | 1.564* | −0.003 |
| — QSA `attn_out` (`10 × 2048 × 4096`) | 0.499 | 0.462 | +0.037 | 0.477 | 0.521* | −0.044 |
| — QSA Q (`10 × 8192 × 2048`) | 0.910 | 0.829 | +0.081 | 0.912 | 0.873 | +0.039 |
| — QSA K+V (`20 × 512 × 2048`) | 0.198 | 0.166 | +0.032 | 0.211 | 0.297 | −0.086 |
| — GDN `beta_alpha` (`30 × 64 × 2048`) | 0.186 | 0.186 | 0.000 | 0.304 | 0.193 | +0.111 |
| — Dead 0-WG `sk8` launches (Loom C4) | 0.000 | 0.000 | 0.000 | 0.000 | 0.084 | −0.084 |
| **Shared Expert (gate/up + SiLU + down)** | **1.649** | **0.775** | **+0.874** | **1.818** | **1.046** | **+0.772** |
| — Shared gate/up + SiLU (`40 × 2×512×2048`) | 1.281 | 0.501 | +0.780 | 1.260 | 0.701 | +0.559 |
| — Shared down (`40 × 2048 × 512`) | 0.368 | 0.274 | +0.094 | 0.558 | 0.345 | +0.213 |
| **Hyperconnections (81 blocks)**† | **3.117** | **2.209** | **+0.908** | **4.132** | **2.785** | **+1.347** |
| **Router + Top-8 + Group/Tasks (40×)** | **1.183** | **0.435** | **+0.748** | **1.556** | **0.631** | **+0.925** |
| **GDN Recurrence + Conv + Commit** | **0.841** | **0.610** | **+0.231** | **2.625** | **1.871** | **+0.754** |
| **Target Head (proj/screen + sample)** | **1.819** | **0.805** | **+1.014** | **3.303** | **1.976** | **+1.327** |
| **PLE (`ple_key` + `ple_val` + ops)** | **0.509** | **0.229** | **+0.280** | **0.961** | **0.240** | **+0.721** |
| **QSA Indexer + Attention (short ctx)** | **0.313** | **0.607** | **−0.294** | **0.517** | **0.818** | **−0.301** |
| **Experts Combine (40×)** | **0.086** | **0.120** | **−0.034** | **0.106** | **0.150** | **−0.044** |
| **Misc (embed, capture, accept, copy)** | **0.004** | **0.053** | **−0.049** | **0.013** | **0.058** | **−0.045** |
| **Total Non-Routed** | **16.673** | **12.501** | **+4.172** | **22.935** | **17.057** | **+5.878** |

\* In Loom C4, `ssm_out` (30) and `attn_out` (10) share the identical
`q8_dec_m16_nodup_2w` dispatch shape (40 calls = 2.085 ms combined, 52.05 µs/call);
the 30:10 split above is proportional.  
† Gungnir's Phase 11 MTP HC was **3.42 ms** (giving **+1.21 ms** HC delta and
**+4.47 ms** total non-routed MTP gap in the Phase 12 table); Phase 12
(`GUNG-310`) cut HC to **3.117 ms**, leaving **+4.172 ms** post-Phase 13.

Note on concurrency: Loom's IRPF `dispatch-events` trace records
non-overlapping device `[start, end]` timestamps (`Total union ms == Total sum ms`
in both `single-full.irpf` and `fine-c4.irpf`), so the entire 4.17 ms / 5.88 ms
advantage reported here is **pure per-kernel device execution speed**, before
any additional wall-clock hiding from `command.concurrent` in unprofiled runs.

---

## 1. Screened Target Head (`screen_weights.loom` + `@flash_next_project_logits_screened`) and Unscreened Exact Q6_K Head

### 1.1 How `screen_weights.loom` prepares the 2.25-bit screen copy

In `screen_weights.loom` + `dispatch/weights_prepare.loom` +
`kernel/weights_prepare.loom` (`@flash_next_prepare_head_screen_rows`):

- `weights.loom` keeps the original `output.weight` Q6_K checkpoint bytes
  untouched (`248,320 × 1,680 B = 417,177,600 B`).
- `screen_weights.loom` allocates a **second placement** of `output.weight`
  (sized at the full `417,177,600 B` checkpoint extent) and rewrites it in
  place at load time via **14 ordered row-range launches**
  (`[0,1), [1,2), [2,5), [5,14), ..., [207824, 248320)` satisfying
  `b × 576 ≤ a × 1,680`), so each launch reads Q6_K rows `≥ a` and writes only
  into byte offsets below `a × 1,680` with zero extra scratch allocation.
- Each 64-lane workgroup processes one vocabulary row (lane `g ∈ 0..63` owns
  one 32-element group of the `K = 2,048` row):
  1. Dequantizes the 32 Q6_K values to FP32 (`@ggml_q6_k_load_group32`).
  2. Computes `step = 0.9957 × sqrt(mean(x²))` (the Lloyd-Max RMS-optimal step
     for a 2-bit 4-level uniform symmetric Gaussian quantizer).
  3. Rounds `step` to a **1-byte custom FP8-like step code** `c ∈ [0, 255]`
     with 5 exponent bits and 3 mantissa bits:
     `step_bits = (c << 20) + (102 << 23)`, representing
     `2^(floor(c/8) − 25) × (1 + (c mod 8)/8)` (within 6.25% of optimal).
  4. Quantizes each weight using the *decoded* `step` into a 2-bit code
     `q = clamp(trunc(x / step + 2), 0, 3)`, representing `(q − 1.5) × step`.
  5. Writes a **576-byte screen row** at byte `row × 576`:
     - Bytes `[0..64)`: `64 × 1 B` group step codes (`c`).
     - Bytes `[64..576)`: `64 × 8 B` packed 2-bit code packets (word `w` packs
       even elements `16w + 2m` in bits `[2m, 2m+2)` and odd elements
       `16w + 2m + 1` in bits `[16+2m, 18+2m)`).
- Total contiguous screen table size: `248,320 × 576 B = 143,032,320 B`
  (**143.03 MB** = **2.25 bits/weight**, a **2.917× byte reduction** vs
  417.18 MB Q6_K).

### 1.2 How `@flash_next_project_logits_screened` executes (Stage 1 + Stage 2)

In `head.loom:1103-1865`:

1. **Eligibility (`prepare.loom:831-848` + `head.loom:1204-1328`):**
   - Compile-time stage gate (`head_screen_route`): enabled only for
     speculative verification stages (`verification != 0`) that are NOT
     `dot_packet == 4` (C4 M16). Thus **MTP (`dot_packet=3`) uses screening,
     while C4 M16 (`dot_packet=4`) binds the complete Q6_K head directly.**
   - Runtime batch gate: enabled only when `count ≤ 8` AND either every row is
     deterministic (`temperature == 0` or `top_k == 1`, greedy screen) OR every
     row samples with `2 ≤ top_k ≤ 32` (top-N screen, `N = 64`). Any other
     batch sets `limit = −inf` and falls back to full Q6_K recomputation.
2. **Stage 1 — `@flash_next_vocabulary_screened` (`head.loom:1472-1600`):**
   - 128 threads/WG (4 waves, 2 vocab rows/wave = 8 rows/WG, persistent up to
     `32 × CU` WGs).
   - Precomputes the 32-element activation group sums `sum(x_g)` once per batch
     into 2 KiB LDS (`512 × f32`).
   - Unpacks each 8-byte 2-bit code packet into 16 BF16 values `128.0 + q`
     with **three bit ops** (`(word >> shift) & 0x00030003 | 0x43004300`, since
     BF16 `0x4300` is `128.0`), evaluates `(128 + q) · x` with `vector.dot2f`,
     and subtracts `129.5 × sum(x_g)` before multiplying by the decoded `step`!
   - Reads **143.03 MB** and writes `[count, 248320]` coarse BF16 logits.
   - Measured IRPF time: **0.683 ms** MTP (209 GB/s), **0.649 ms** AR (220 GB/s).
3. **Threshold (`@flash_next_sample_extrema` + `@flash_next_head_screen_threshold`):**
   - Finds each row's maximum coarse logit `peak` across 243 chunks (0.012 ms +
     0.003 ms).
   - **Greedy mode:** sets `limit = peak − 12.25`, `fill = 0`.
   - **Top-N mode (`2 ≤ top_k ≤ 32`):** bitonic-sorts candidate chunks to find
     the 64th largest coarse logit as `limit`, `fill = 1`.
4. **Stage 2 — `@head_q6_k_wmma_m16_gated` (`kernel/head_q6_k.loom:602-855`):**
   - Launches 7,760 WGs (`248,320 / 32`, 32 vocab rows/WG, 64 threads).
   - Each WG reads its `count × 32` coarse BF16 logits from Stage 1 and checks
     if *any* live token has *any* coarse logit in the 32-row tile `≥ limit`.
   - **Open tile:** runs the bit-identical `@head_q6_k_wmma_m16` body on those
     32 Q6_K rows (`32 × 1,680 B = 53,760 B`), overwriting the coarse BF16
     logits with exact Q6_K logits.
   - **Closed tile:** skips all Q6_K loads/compute (leaving coarse logits in
     greedy mode, or overwriting with `−inf` in top-N mode).

### 1.3 Exact or approximate? (Forensic verdict)

**It is HEURISTICALLY APPROXIMATE — NOT mathematically exact.**

- `12.25` is a **hardcoded empirical constant** (`head.loom:1645`), justified
  by an average-case Gaussian RMS argument (`head.loom:1145-1156`: per-weight
  error `≈ 0.35 × group RMS`).
- Loom stores **no per-row residual norm** `||w − w_hat||_2` and computes **no
  data-dependent Cauchy-Schwarz upper bound** `||x||_2 · ||w − w_hat||_2`.
- Consequently:
  1. For typical hidden states, the margin works in practice (all 48 essay
     runs in Phase 12 matched 100% of tokens). In `single-full.irpf`:
     - **AR (1 row, 298 passes):** gated recompute median **0.030 ms**, mean
       **0.050 ms**, p90 **0.082 ms**, max **1.236 ms** (`2/298 > 0.5 ms`).
     - **MTP (≤4 rows, 146 passes):** gated recompute median **0.094 ms** (~5%
       of tiles opened), p75 **0.199 ms**, p90 **0.804 ms**, mean **0.239 ms**,
       max **1.865 ms** (`20/146 > 0.5 ms`, `10/146 > 1.0 ms` when multi-row
       unions or flatter distributions open many tiles!).
     - Thus **0.80 ms** (`0.683 + 0.003 + 0.094 + 0.020`) is the **median**;
       the **mean** MTP screened head cost is **0.961 ms** (still **0.86 ms**
       below Gungnir's 1.82 ms).
  2. However, for any high-norm hidden state `x` or adversarial/near-tie row
     where `(w_true − w_hat_true)·x − (w_cand − w_hat_cand)·x > 12.25` (or in
     top-N mode where any true `top_k` token falls outside the coarse top-64),
     the true winner's tile stays closed and is **silently missed with zero
     detection or fallback**. This directly violates Gungnir's Phase 12/13
     exactness rule ("unless every excluded score has a safe upper bound with
     exact fallback").

### 1.4 Why Loom's *UNSCREENED* exact Q6_K head still beats Gungnir by 1.33 ms in C4

Crucially, **Loom does NOT use screening on C4 M16**, yet its exact
`@head_q6_k_wmma_m16` takes **1.933 ms** (reading all 417.18 MB at **216 GB/s**
= 98% of DRAM roofline) versus Gungnir's **3.263 ms** (`qwen4_q6k_wmma_kernel`)
and Gungnir's rejected `GUNG-326` BF16 WMMA (**2.481 ms** at w=8, 2.35–2.46 ms
at w=1..4):

| Feature | Loom `@head_q6_k_wmma_m16` (`1.933 ms`) | Gungnir `qwen4_q6k_wmma_kernel` (`3.263 ms`) | Gungnir `GUNG-326` BF16 (`2.481 ms`) |
|---|---|---|---|
| WG size / rows per WG | **64 threads (2 waves)**, 32 rows/WG (16 rows/wave) | 256 threads (8 waves), 16 rows/WG | 256 threads (8 waves), 16 rows/WG |
| Split-K across waves? | **No** (each wave owns full K=2048; 0 reduction LDS/barriers) | Yes (8 waves = 8 SBs; 8 KiB LDS + sync) | Yes (8 waves = 8 SBs; 8 KiB LDS + sync) |
| Q6_K unpack strategy | **Cooperative 4-lane/row load into padded LDS** (`32×136×bf16` = 8.7 KiB + `32×8×f32` = 1 KiB); reads `ql0/ql1/qh` **once** per half-SB | Each lane reads its own row; reloads `ql` **2×** per half-SB (`pl4` loop); 32 `__shfl`/sub-block | Per-lane unpack in registers (**211 VGPRs!**) — throttles wave occupancy |
| Activation / scale work | Native BF16 `xv`; 1 `mulf` by `sc` per 16-elem BF16 WMMA | Q8_1 input; 8 `x_d` `__shfl`/group + 32 `a/b` `__shfl`/sub-block (`1,032.5 VALU/wave`) | Extra FP32→BF16 cast launch + 211 VGPRs |

Gungnir's `GUNG-326` lost at narrow widths (2.35–2.46 ms vs 1.78–1.91 ms) and
only reached 2.48 ms at w=8 because it kept the 8-wave split-K structure and
unpacked Q6_K in registers (211 VGPRs). Adopting Loom's **2-wave no-split-K
cooperative LDS-staged unpack** directly gives Gungnir a **~1.3 ms exact C4
head win** with zero screening approximation.

---

## 2. Dense Q8: Loom's 4-Row Permutation + `q8_decode_sk8.loom` vs Gungnir's Rejected `GUNG-325` / `GUNG-311` Trials

### 2.1 In-place layout permutation: 4-row cross-channel vs 1-row chunked

| Property | Loom `flash_next_prepare_q8_channels` (`weights.loom`, `kernel/weights_prepare.loom`) | Gungnir `GUNG-325` `split_q8_in_place` (`bb9e509`) |
|---|---|---|
| Scope of permutation | **4 adjacent output rows** (`4 × (K/32) × 34 B` disjoint extent, staged in LDS) | **1 single output row**, per 256-elem (272 B) chunk |
| Resulting layout | `[K/32][4] f16 scales` followed by `[K/32][4][32] i8 codes` | Per 256-elem chunk: `[8] f16 scales` + `[8][32] i8 codes` |
| Matrices permuted | `attn_qkv_gate`, `ssm_out`, `attn_q/k/v/output`, `ffn_down_shexp`, **`hc_attn_down_inject`**, **`hc_ffn_down_inject`** | Dense trunk + shared (excluded HC) |
| Cross-row coalescing | **4 rows × 4 K-blocks = 512 B contiguous** (4 adjacent 128 B cache lines, 0 gaps!) | **None** — adjacent rows still separated by `K/32 × 34` B (2,176–4,352 B stride!) |

Why Gungnir's `split` control regressed **−0.85% to −1.06%** on essay decode
(`docs/history/11-13-verification/phase13-dense.md:169`): permuting within a single row did **not** make
adjacent output rows contiguous, and for M=1..4 `qwen4_q8_gemv_kernel<T, Split=true>`
still read 1 row per wave with `sudot4`, simply adding extra scale-plane offset
arithmetic and cache-line separation with zero coalescing gain.

### 2.2 Why Loom's M≤4 BF16 WMMA wins where Gungnir's `GUNG-325` `dense_rq8_bf16` lost (+7.05% / +2.77%)

Despite the file name `kernel/q8_decode_sk8.loom`, Loom's active decode kernels
do **not** use inter-wave split-K (split-K=8 is reserved only for small-N
matrices: `hc_down` N=260, `router` N=257, `beta_alpha` N=64, `qsa_indexer`).
Instead:

1. **MTP (M≤4) — `@q8_dec_g4_le4_1pass_body` (`q8_decode_sk8.loom:1263-1427`):**
   - **4×4 block-diagonal WMMA packing (`@q8_dec_g4_tile4_step`):** A naive
     16×16×16 WMMA wastes 13 of 16 M-rows at M=3 (18.75% utilization — the
     exact reason Gungnir's `GUNG-325` `dense_rq8_bf16` lost by +7.05% at M=1
     and +2.77% at M=3!). Loom packs **4 consecutive K-blocks × 4 tokens** into
     the 16 LHS rows (`aj = l16/4`, `at = l16%4`) and **4 output rows × 4
     K-blocks** into the 16 RHS cols (`row_in_4 = l16/4`, `j = l16%4`). Two
     `v_wmma_f32_16x16x16_bf16` instructions compute all 4×4 cross-terms;
     `@q8_dec_g4_pick2` extracts the block-diagonal terms (`lhs_k == rhs_k == j`),
     and 3 `xor` shuffles (`1, 2, 3`) gather the 4 K-block dots and scales
     `sc0..3` for 4 exact ascending `fmaf`s in registers.
   - **512 B contiguous bursts:** Across lanes `0..15`, `[bb + j][row_in_4][0..31]`
     reads **exact 512 B contiguous blocks** (`global_load_b128`), unrolled
     `step = 8` (2 groups of 4 K-blocks overlapped manually in registers).
   - **Zero LDS, zero CTA barriers, 88 VGPRs, shape-tuned WG sizes** (`2w` for
     N≤512, `4w` for N≤2048, `8w` for N>2048), plus **fused QKV+Z+counter-clear**
     (`@q8_dec_qkvz_le4_8w`, 384 WGs = 9.6 WGs/CU).
   - Result: **197–212 GB/s** (95–100% DRAM roof), saving **+0.494 ms** in pure
     Dense Q8 and **+0.094 ms** in `shared_down`.
2. **C4 (M=5..16) — `@q8_dec_m16_nodup_body` (`q8_decode_sk8.loom:262-375`):**
   - **Zero LDS, zero CTA barriers, no split-K:** Each wave owns 16 output
     columns across all 16 tokens in a single 16×16 WMMA.
   - **Zero-duplicate half-wave load + `xor(16)` swap:** Lanes `0..15` load
     weight bytes `0..15` (`16xi8 → 16xbf16`); lanes `16..31` load bytes
     `16..31`; one `shuffle<xor>(16)` swaps halves — **halving global weight
     loads and `sitofp` conversions** compared to Gungnir's `GUNG-325`
     `dense_rq8_bf16` (where both half-waves loaded and converted all 32 bytes!).
   - **`step = 2` `pipeline(2)`** software pipelining and **native BF16
     activations** throughout the trunk (zero cast launches!).
   - Compare Gungnir's production `wmma_wide_kernel<8>` (`src/quantization/m4_wmma.hpp:259-374`):
     8-wave split-K, **4× INT8 WMMA per Q8 block**, **7 `__syncthreads()`
     barriers**, **8 KiB LDS**, 96 VGPRs, and uncoalesced 34 B strided loads.
     On `qkvz` (30 calls), Loom's `q8_dec_qkvz_m16_8w` saves **+0.489 ms**
     (`3.950` vs `4.439 ms`) even at 16-row capacity!
   - Why Gungnir's `GUNG-325` BF16 trial failed both speed and quality gates:
     (a) it retained 8-wave split-K (8 KiB LDS + sync + 2× duplicate weight
     loads + no pipelining) and added 3 FP32→BF16 cast launches per layer, so
     isolated SSM lost at M=1/3/8; (b) switching *only* dense projections from
     Q8_1 to BF16 while leaving HC/routed on Q8_1 nudged Story mean KL by
     `+0.000023` over the strict per-workload Phase 12 gate (even though
     aggregate KL fell 10.50%).

---

## 3. Hyperconnections: Why Loom Takes 2.21 ms (MTP) / 2.78 ms (C4) and Why Gungnir `GUNG-323` Failed

### 3.1 MTP (`2.209 ms` vs Gungnir `3.117 ms` post-P12 / `3.42 ms` P11)

Loom runs **78 calls** of `@hc_fused_cdu_le4` (`kernel/hyperconnection_s4.loom:216-484`)
taking **2.102 ms** (**26.93 µs/call** for 4.49 MB of `down_inject + up_weight`
= **167 GB/s** including combine, RMSNorm, SiLU, sigmoid, and 4-stream collapse!).
Comparing `@hc_fused_cdu_le4` directly against Gungnir's reverted `GUNG-323`
`hc_grid` (`199b4a5`, which regressed untraced essay decode by **−1.24% / +0.33 ms**):

| Design dimension | Loom `@hc_fused_cdu_le4` (`2.102 ms` / 78 calls) | Gungnir `GUNG-323` `hc_grid` (`2.559 ms` traced, regressed untraced) |
|---|---|---|
| Grid & launch mechanism | **65 WGs × 256t** (1.625 WGs/CU), normal indirect launch + 4-word device atomic counter (`hc_coop_wait`) | **130 CTAs × 256t** via `hipLaunchCooperativeKernel` + **2× `this_grid().sync()`** (near 140-block residency limit at w=4!) |
| Barrier 1 overlap (Combine/Norm → Down) | **ALL 65 WGs preload slab 0 of `down_inject` (`hc_f5_load_w16`) BEFORE waiting on `sync[0]`** while WGs `0..4*end-1` run combine+norm! | **118 of 130 CTAs sit 100% idle** during combine+norm; zero weight prefetch (`docs/history/11-13-verification/phase13-hc.md:103`) |
| Barrier 2 overlap (Down → Up) | **ALL 64 projection WGs preload `gi=0` of `up_weight` BEFORE waiting on `sync[1]`!** | **66 of 130 CTAs go permanently idle**; remaining 64 CTAs wait at `this_grid().sync()` with zero prefetch |
| Residual & activation format | **BF16** residuals (`16 KiB/tok` = 2× less traffic), BF16 `normalized`, BF16 `lowrank`, BF16 `mixed` — **zero Q8_1 quant!** | **FP32** residuals (`32 KiB/tok`), writes Q8_1 `xn_q8/xn_d`, recomputes `silu`+Q8_1 `lowrank` in all 64 CTAs, replays FP32 RMSNorm, quantizes `mixed` to Q8_1 |
| Phase 1 (`hc_down_inject`, 2.26 MB) | **4-row split-scale permuted** (`weights.loom`), 512 B coalesced loads, `xor(16)` zero-dup, 1-slab prefetch, 4×4 block-diag BF16 WMMA (**12.8 µs** alone) | Native unpermuted 34 B strided Q8_0, scalar `sudot4`, 2 rows/CTA, no prefetch (**15.6 µs** alone) |
| Phase 2 (`hc_up` + collapse, 2.23 MB) | 64 WGs × 8w (2 half-WGs × 4 streams), `pipeline(2)`, register-resident `lowrank` (`x0..x3`), wave32 butterfly `dot2f` transpose-FMA (**14.3 µs** alone) | 64 CTAs × 8w, uncoalesced 272 B strided Q8_0 `sudot4`, 64× duplicated `lowrank` quant + LDS barrier (**15.6 µs** alone) |

Why Gungnir's 65-block screen (`b2b806f`) also lost: shrinking `hc_grid` to 65
blocks without Loom's 4-row-per-WG split-K8 layout forced each block to loop
twice over `hc_down_block` (halving down concurrency) while still paying
`hipLaunchCooperativeKernel` overhead and zero pre-barrier prefetch.

### 3.2 C4 (`2.785 ms` vs Gungnir `4.132 ms`, **+1.347 ms** gap)

In C4 M16, Loom does **not** fuse CDU — it runs three separate kernels and
still beats Gungnir by **1.35 ms**:

| HC C4 stage | Gungnir C4-8 | Loom C4 M16 | C4 Δ | Root cause |
|---|---:|---:|---:|---|
| Combine + Norm | `hc_combine_norm_quant` (80×): **0.538 ms** (6.77 µs) | `hc_combine_normalize_wide` (78×): **0.303 ms** (3.87 µs) | **+0.235 ms** | BF16 residual (2× less traffic) + no Q8_1 quant |
| Down + Post (`silu`/inject) | `hc_down_splitk<8,16>` (1.503) + `hc_down_post` (0.139) = **1.642 ms** | `hc_down_ss_m8_g4_8w` (80×, fused): **1.306 ms** (16.13 µs) | **+0.336 ms** | 4-row 512 B coalesced BF16 WMMA + 1-ahead prefetch + fused post (eliminates 81 launches) |
| Up + Collapse | `hc_up_collapse_wmma_kernel<8>` (81×): **1.900 ms** (23.32 µs) | `hc_up_s4_16f_100` (80×): **1.123 ms** (14.03 µs) | **+0.777 ms** | **65 `__syncthreads()`/call (5,265/pass!) vs 1 barrier/call!** |
| Boundary/head HC | `hc_grouped_norm` + `hc_down_splitk` (4×): **0.049 ms** | `hc_normalize/down/up_mix/combine` (7×): **0.058 ms** | −0.009 ms | Head + layer-0/1 boundary |

**Key C4 bug exposed in `src/qwen4/qwen4_kernels.hpp:813-893`:** Gungnir's
`hc_up_collapse_wmma_kernel<8>` splits `K = 256` across 8 waves and places
**two `__syncthreads()` inside the triple-nested `half (2) × stream (4) × sub-tile (4)`
loop** (`2 × 4 × 4 × 2 + 1 = 65` block barriers per call × 81 calls = **5,265
barriers per C4 pass**!). Loom's `@hc_up_s4_16f_100` (`kernel/hyperconnection_s4.loom:63-188`)
assigns **1 wave per stream (4 waves/WG, 128 WGs = 16 features/WG)**, owns the
full `K = 256` inside each wave with 1-ahead weight prefetch + zero-duplicate
`xor(16)` BF16 WMMA, and needs **only 1 barrier per call** (to sum the 4
streams in 6 KiB LDS, 80 VGPRs, 100% occupancy).

---

## 4. Dissecting the 1.45 ms MTP (and 0.63 ms C4) "Remaining Work" Gap

In the [Phase 12 table](../history/11-13-verification/phase12.md#target-verification), "Remaining work" was
**3.43 ms vs 1.98 ms (+1.45 ms)** in MTP and **3.27 ms vs 2.64 ms (+0.63 ms)**
in C4. Reconstructing the exact Phase 12 Remaining bucket from `hip-m4.sorted`
(Gungnir MTP-3: **3.393 ms**) and `single-full.irpf` (Loom MTP: **1.970 ms**)
shows that the **+1.42–1.45 ms net gap** is actually **+1.81 ms of losses on
three specific operators**, partially masked by **−0.38 ms where Gungnir is
faster at short context**:

| Component inside Phase 12 "Remaining work" | Gungnir MTP-3 | Loom MTP | MTP Δ | Gungnir C4-8 | Loom C4 | C4 Δ |
|---|---:|---:|---:|---:|---:|---:|
| **1. Shared gate/up + SiLU** (40×) | **1.281** | **0.501** | **+0.780** | *(0.075†)* | **0.701** | *(+0.559‡)* |
| **2. Router + Top-8 + Group/Tasks** (40×) | **1.183** | **0.435** | **+0.748** | **1.556** | **0.631** | **+0.925** |
| **3. PLE (`ple_key` + `ple_val` + ops)** | **0.509** | **0.229** | **+0.280** | **0.961** | **0.240** | **+0.721** |
| **4. QSA Indexer (`idx_k` + `idx_q`)** | 0.120 | 0.196 | −0.076 | 0.147 | 0.205 | −0.058 |
| **5. QSA Attention (short ctx)** | 0.193 | 0.411 | −0.218 | 0.370 | 0.613 | −0.243 |
| **6. Experts Combine** (40×) | 0.086 | 0.120 | −0.034 | 0.106 | 0.150 | −0.044 |
| **7. Argmax/Sample + Embed/Misc** | 0.021 | 0.078 | −0.057 | 0.053 | 0.098 | −0.045 |
| **Phase 12 "Remaining" subtotal** | **3.393** | **1.970** | **+1.423** | **3.268** | **2.638** | **+0.630** |

† In Phase 12 C4 accounting, Gungnir's `sh_gate + sh_up` (`1.185 ms`) ran via
`wmma_wide_kernel` and was counted in Dense Q8 (`9.68 ms`), leaving only
`silu_mul_quant` (`0.075 ms`) in Remaining.  
‡ Apples-to-apples C4 shared gate/up+SiLU delta is `1.260 − 0.701 = +0.559 ms`.

### Root causes of the three big Remaining losses (+1.81 ms MTP / +2.21 ms C4)

1. **Shared expert gate/up — 16-CTA CU starvation in Gungnir MTP (+0.780 ms MTP, +0.559 ms C4):**
   - Look at `src/qwen4/qwen4_engine.hip:2328`: for `T = 2..4`, Gungnir launches
     `qwen4_shared_gu_silu_quant_kernel<8><<<dim3(16, 1), 256>>>` — **only 16
     CTAs on a 40-CU GPU** (leaving **24 of 40 CUs completely idle**, achieving
     only **68 GB/s** on 2.17 MB/layer = `32.1 µs/call`!). Gungnir already
     fixed this exact 16-CTA starvation for `T = 1` (`qwen4_shared_gu_silu_t1_kernel`
     uses 128 CTAs; see comment at `qwen4_kernels.hpp:1008`), but never fixed
     `T = 2..4` because packing 32 rows/CTA made inline Q8_1 quantization easy.
   - Loom's `@q4_shared_bf16_g2_le4_2w` (`kernel/qwen4_shared_bf16_exact.loom:786-909`)
     launches **128 WGs × 64 threads** (`512 / 4 = 128 WGs` = 3.2 WGs/CU),
     fuses gate+up+SiLU with 4×4 block-diagonal BF16 WMMA and writes BF16
     directly (`12.5 µs/call` = **174 GB/s**!).
   - In C4, Gungnir falls back to three separate launches (`wmma_wide_kernel`
     32 CTAs for `sh_gate` + 32 CTAs for `sh_up` + `silu_mul_quant` = `1.260 ms`),
     whereas Loom's 128-WG 1-wave 0-LDS `@q4_shared_bf16_m9_16` fuses all three
     in **0.701 ms** (`17.4 µs/call`).
2. **Router + top-8 + grouping — 2× F32 bandwidth + 3 unfused launches (+0.748 ms MTP, +0.925 ms C4):**
   - Every Qwen4 layer's `ffn_gate_inp.weight` (`256 × 2048` F32 = `2.10 MB`)
     and `ffn_gate_inp_shexp.weight` (`1 × 2048` F32) is **BF16-exact** (all
     low 16 mantissa bits are zero).
   - Gungnir reads the raw F32 weights (`83.9 MB` across 40 layers!) in
     `qwen4_router_shared_f32_kernel` (`0.774 ms` MTP / `1.149 ms` C4), then
     launches `qwen4_route_kernel` (`0.339 ms`) and `group_experts` (`0.070 ms`,
     now fused with `route_and_group` at `d471c24`) — **1.183 ms MTP / 1.556 ms C4**.
   - Loom packs both tensors in place to BF16 (`flash_next_prepare_bf16_rows`,
     `kernel/weights_prepare.loom:73-112`), **cutting router DRAM traffic in
     half to 41.9 MB/pass with 0-ULP exactness**.
   - In MTP, `@q4_route_fused_top10` (`kernel/qwen4_router_sk8.loom:654-1035`)
     launches 33 WGs × 256 threads (32 expert WGs × 8 experts + 1 shared-gate
     WG, split-K=8 with bank-swizzled 32 KiB LDS + BF16 WMMA), and uses a
     lock-free **last-arriving-WG atomic counter** so the 32nd expert WG
     immediately runs top-8 + softmax on L2-hot `%logits` — **0.433 ms**
     (`10.8 µs/call` across all 40 layers!).
   - In C4, `@q4_route_wmma_small` (`0.428 ms`) + `@route_top10_fast_routes_le16`
     (`0.203 ms`, builds compact expert task table directly) = **0.631 ms**.
3. **PLE BF16 projections (`ple_key` + `ple_value`) + `idx_k_proj` (+0.280 ms MTP, +0.721 ms C4):**
   - `blk.1.ple_key.weight` is `[8192, 2048]` BF16 (**33.55 MB**; 0.153 ms roof
     at 220 GB/s) and `blk.1.ple_value.weight` is `[2048, 2048]` BF16
     (**8.39 MB**; 0.038 ms roof).
   - Gungnir's `bf16_matvec_kernel` (`src/qwen4/qwen4_kernels.hpp:1267-1305`)
     reads FP32 activations (`2×` activation traffic) and executes a scalar FMA
     loop over `n_tokens` (`4..16`), dropping to **91 / 63 GB/s in MTP**
     (`0.368 + 0.134 = 0.502 ms`) and **45 / 42 GB/s in C4** (`0.742 + 0.201 =
     0.943 ms` — almost 1 ms for two kernels!). Similarly `idx_k_proj` (10×)
     takes `0.120 / 0.147 ms` in Gungnir vs `0.052 / 0.055 ms` in Loom.
   - Loom's `@qsa_index_dot_coal_dyn` (`kernel/qsa_indexer.loom:1162-1275`)
     uses 8-wave split-K=8 coalesced 512 B loads into padded LDS (`8×4×264`
     BF16) + BF16 WMMA, hitting **215 / 182 GB/s in MTP** (`0.156 + 0.046 =
     0.202 ms`) and **207 / 171 GB/s in C4** (`0.162 + 0.049 = 0.211 ms`).

### Where Gungnir is already ahead (−0.38 ms MTP, −0.39 ms C4)

- **Short-context QSA (−0.294 ms MTP, −0.301 ms C4):** Below 2,051 tokens,
  Gungnir skips `idx_q_proj` and all QSA pool/score/select kernels (`0.313 ms`
  MTP / `0.517 ms` C4 total), whereas Loom always runs `idx_q_proj` (`0.144 /
  0.150 ms`) plus `qsa_pool_prepare_blocks`, `qsa_score_dec_v2`, and
  `qsa_select_blocks_dec_v2` (`0.607 / 0.818 ms` total).
- **Experts combine (−0.034 ms MTP, −0.044 ms C4):** Gungnir's
  `qwen4_ffn_combine_decode_kernel` (`0.086 / 0.106 ms`) beats Loom's
  `experts_combine` (`0.120 / 0.150 ms`).
- **GDN recurrence/conv (+0.231 ms MTP, +0.754 ms C4 — outside Remaining):**
  In C4, Gungnir launches 4 separate `conv_norm` + `recur_sigmoid_quant` pairs
  per layer (240 dispatches, 32 CTAs < 40 CUs, writing 4 × 62.9 MB = 251.7 MB
  state snapshots), whereas Loom fuses conv + recurrence + gate into a single
  multi-span `gdn_decode_s4_cap` (30 dispatches, 1.681 ms) + 6 batched
  `gdn_commit_fused_5l` dispatches (0.167 ms).

---

## 5. Ranked Exact-First Action Plan for Gungnir

All items in Tiers 1–2 preserve full vocabulary and exact/0-ULP semantics
(no heuristic head screening needed to recover **~2.7 ms MTP** and **~4.5 ms C4**
of non-routed GPU time):

| Priority | Target | Est. MTP win | Est. C4 win | Precision / Gate Risk | Concrete Mechanism |
|---|---|---:|---:|---|---|
| **1** | **Shared gate/up (T=2..4 & C4)** | **+0.70–0.78 ms** | **+0.50–0.56 ms** | **0-ULP (same Q8_1)** | Replace 16-CTA `qwen4_shared_gu_silu_quant_kernel` with 128-CTA kernel (like `t1_kernel`) + tiny 2-CTA quant (or fused 128-CTA C4 gate/up+SiLU). Fixes 60% idle CUs immediately. |
| **2** | **Router BF16 pack + fused top-8** | **+0.65–0.75 ms** | **+0.80–0.93 ms** | **0-ULP exact** (verify low 16 bits == 0 at load) | In-place F32→BF16 pack of `ffn_gate_inp` + `ffn_gate_inp_shexp` (halves 83.9→41.9 MB DRAM); BF16 WMMA projection + last-WG atomic `route_and_group`. |
| **3** | **Exact 2-wave LDS Q6_K head** | +0.00–0.10 ms | **+1.10–1.30 ms** | **Exact full vocab** (BF16 or Q8) | Replace 8-wave split-K `qwen4_q6k_wmma_kernel` (and 211-VGPR `GUNG-326`) with 2-wave/WG no-split-K cooperative LDS unpack (`@head_q6_k_wmma_m16`). |
| **4** | **C4 HC up (`65 → 1` barrier)** | — | **+0.70–0.78 ms** | **Exact** | Replace 65-barrier 8-wave split-K `hc_up_collapse_wmma_kernel` with 4-wave (1 wave/stream) 128-CTA 1-barrier full-K kernel (`@hc_up_s4_16f_100` topology). |
| **5** | **PLE + `idx_k/q` BF16 WMMA** | **+0.25–0.35 ms** | **+0.70–0.80 ms** | **Exact BF16** | Replace scalar `bf16_matvec_kernel` with 8-wave split-K8 coalesced LDS + BF16 WMMA (`@qsa_index_dot_coal_dyn` topology) for `ple_key`, `ple_value`, `idx_k_proj`, `idx_q_proj`. |
| **6** | **4-row Q8 permutation + 4×4 WMMA + 65-WG fused HC** | **+1.00–1.30 ms** | **+0.70–1.00 ms** | Requires unified BF16 trunk activation contract (re-check per-workload KL gates) | Permute dense + HC down Q8_0 across **4 output rows** in place; use 4×4 block-diagonal BF16 WMMA (M≤4) + `nodup` (M≤16) + 65-WG atomic-sync HC with **pre-barrier weight preloads**. |
| **7 (Opt-in)** | **Screened target head** | **+0.80–1.00 ms** (median) | 0 ms (disabled at M16) | **Approximate unless Cauchy-Schwarz bound added** | Only adopt if every excluded row carries a provable `||x||_2 · ||w − w_hat||_2` upper bound with exact fallback; otherwise keep exact Tier-3 head. |
