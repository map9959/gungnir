# GUNG-341: Forensic Wall-Clock & Speculation Audit — Loom vs. Gungnir

Offline forensic decomposition of the full decode wall-clock cycle on `map9959`
(Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, nominal 100 W / measured ~85 W
sustained PPT, 32 GiB GPU cap / 2 GiB reserve, original `Qwen4-35B-A3B-UD-Q4_K_XL`
weights, FP16 KV).

---

## Executive Summary

Across all four HTTP decode workloads on `map9959`, Loom 0.3.0 leads Gungnir
Phase 13 by **+31% to +72%**:

| Workload | Loom 0.3.0 (HTTP) | Gungnir P13 (HTTP) | Ratio | Wall ms/tok (Loom vs Gungnir) | Primary Drivers of the Gap |
|---|---:|---:|---:|---:|---|
| **Short decode** (300 tok) | **98.00 tok/s** | **69.97 tok/s** (warm) | 1.40× | 10.20 vs 14.29 | Target verify kernels (−5.6 ms/pass), fewer passes (139 vs 151 via DFlash2+EVICT), cheaper draft/commit (−0.6 ms/pass), PLE/L0 overlap |
| **2K decode** (4×256 tok) | **101.28 tok/s** | **69.12–71.98 tok/s** | 1.41–1.47× | 9.87 vs 13.89–14.47 | Same target/draft/commit edge + QSA sparse overhead (+1.57 ms/pass in Gungnir at >2051 tok) + DFlash2/lookup on structured sample 3 (134.3 vs 94.1 tok/s) + Gungnir PLE paging (23.8K major faults) |
| **32K decode** (128 tok) | **92.11 tok/s** | **70.20 tok/s** | 1.31× | 10.86 vs 14.25 | **Pure MTP vs pure MTP control** (`kv_pos >= 8192` disables DFlash2 in Loom): isolates ~7.3 ms/pass pure target + Q4_0 compact MTP + deferred GDN commit advantage |
| **C4 steady** (4×400 tok) | **218.77 tok/s** | **127.43–130.11 tok/s** | 1.68–1.72× | 4.57 vs 7.69–7.85 | Target M16 verify **32.6 ms** vs Gungnir M8 **43.2 ms**, **7.78 vs 6.45 tok/pass** (4×4 EVICT/cutoff vs 4×2 cap), 2.52 ms batched DFlash2 vs ungraphed draft + rollback, deferred GDN commit (0.17 ms vs 252 MB snapshots + 0.75 ms rollbacks), PLE disk paging (~3–4 ms/pass in Gungnir HTTP) |

### Key Forensic Findings

1. **Target verification kernel efficiency is the #1 single factor, but speculation, drafting, commit, and paging compound to explain the rest.** On short decode (299 decoded tokens), Gungnir's `4,274.5 ms` vs Loom's `3,051.0 ms` (**1,223.5 ms gap**) decomposes cleanly into:
   - **~855 ms (70%)**: Faster target verification per pass (`~19.2 ms` unprofiled Loom target body+head vs `25.78 ms` Gungnir verify across matched width), of which `~138 ms` is target head screening (`B3` vs `A3` unprofiled A/B) and `~717 ms` is routed MoE (32-ch/wave FP16 WMMA), dense Q8, and fused HC.
   - **~250 ms (20%)**: Fewer passes (`139` vs `151` passes = 12 fewer passes in `auto` DFlash2+EVICT; note forced MTP needs `146` passes and finishes within `12 ms` / `0.4%` of `auto`!).
   - **~95 ms (8%)**: Faster drafting (`1.86 ms` DFlash2 Q2S-sketch or `1.80 ms` Q4_0 compact MTP vs `2.19 ms` Q6_K MTP draft), plus **deferred GDN fold ring** (`0.048 ms` `gdn_commit_fused_5l` vs `0.319 ms/pass` amortized `restore_snapshot` + 62.9 MB/row snapshot traffic).
   - **~24 ms (2%)**: Tighter inter-pass host/PLE overhead (Layer-0 overlapped with async PLE `read_indirect` + `completion_spin_ns=4294967295` 166 µs epoch turnaround vs synchronous PLE gather + 2× `hipStreamSynchronize` + per-token SSE).
2. **Loom's GDN commit costs 48–60 µs (single-stream) and 166 µs (C4) — ~10× faster than Gungnir's rollback alone — because of a deferred 8-slot GDN fold ring (`gdn_fold_defer` + `gdn_lazy_fold`).** Loom never writes GDN snapshots during verify. Instead, it captures compact inputs (`16.64 KB/token/layer`), appends accepted tokens into a `3.87 MiB/row` BF16/F32 ring via 6 concurrent launches of `gdn_commit_fused_5l` (~1 MB/pass instead of 125.8 MB RMW), and lazily folds + flushes the already-committed ring inside the *next* epoch's `gdn_decode` whenever `ring_cnt >= 5`. Gungnir writes `62.91 MB` of FP32 snapshots per rejectable prefix (`251.66 MB/pass` in C4 width-8, `440.4 MB/pass` in depth-7 DFlash2) and pays `523.6 µs` per rejected stream in `qwen4_restore_snapshot_kernel`.
3. **Loom's C4 throughput (213–220 tok/s) is NOT dependent on DFlash2 alone:** unprofiled C4 ABBA (`auto1/2` vs `mtp1/2`) achieved **218.66 tok/s with forced MTP** vs **214.30 tok/s with auto (multi-stream DFlash2)**. Both succeed at `4×4=16` capacity because: (a) Loom's `q4_s4_*_0ulp` M16 target verify costs **32.6 ms** (faster than Gungnir's 8-row **43.2 ms**), (b) Loom dynamically trims per-stream draft width via **EVICT `gsurv10`** (DFlash2) or **`minimum_probability = 0.85`** (MTP) to ~1.9–2.0 drafts/stream/pass instead of blindly verifying 3 drafts/stream, and (c) Loom's multi-stream DFlash2 drafts all 4 streams (32 rows) in **2.52 ms** using a 56.82 MiB Q2S 2-bit WMMA sketch read once across all 28 masked rows.
4. **Gungnir's HTTP C4 lags its own native fixed-width kernel speed by ~8 ms/cycle (~129 vs 164.7 tok/s):** native warm width-8 (`width-B1.json`, 0 major faults) runs in **42.2 ms/cycle**, while HTTP C4 (`repeat-B3/B4`) runs in **50.1–52.2 ms/cycle** due to higher essay expert diversity (+3.0–3.5 ms), ungraphed `draft_spans` + `restore_snapshot` + `kv_fill` (+3.2 ms), and **synchronous Linux PLE major page faults** (`102K–107K` faults, `1.14–1.63 GB` read across 8 runs) + **3× `hipStreamSynchronize`** blocking the GPU owner thread (+3.5–4.5 ms).
5. **Gungnir's earlier DFlash2/hybrid trials failed on prose/code/math for six concrete code-level reasons** verified in `src/qwen4/qwen4_engine.hip`: uncompressed 417.18 MB Q6_K draft head, ungraphed/unfused 5-layer backbone (`6.30 ms/cycle` vs Loom's `1.86 ms`), no EVICT controller (blindly verifying 8 rows at `39.77 ms/cycle` for 27% acceptance), `440 MB` 7-row GDN snapshots, single-slot restriction (`parallel == 1`), and harsh probation fallback after already burning `+65 ms`.

---

## Provenance & Artifacts Audited

- **Loom runtime & card:** `hrx-loom 0.3.0` (`e2c41a720363911c04606ce0f4417e2d55630352`), pinned card program `da3648458a5fd85b7e354a98f38bb69aec30bc90`. Inspected program sources: `hybrid_router.loom`, `epoch.loom`, `propose.loom`, `verify.loom`, `speculation.loom`, `mtp.loom`, `mtp_compact_head_weights.loom`, `dflash_propose.loom`, `dflash_propose_q4k.loom`, `dflash_warm.loom`, `dflash_warm_q4k.loom`, `hybrid_warm.loom`, `dflash_sketch_weights.loom`, `prepare.loom`, `config.loom`, `kernel/dflash_{attn_lds,ops,selector,sketch,wmma_le8}.loom`, `kernel/gdn_commit_fused.loom`, `kernel/gdn_decode.loom`, `kernel/mtp{,_compact_head,_state}.loom`, `kernel/speculation.loom`, and `shared/kernel/sequence/qwen3_8/{accept,mtp_proposal}.loom`.
- **Loom IRPF v2 traces (99.81 MHz device clock, decoded against IREE HAL `profile_file.h` / `profile_schema.h`):**
  - `single-full.irpf`: 384,633 dispatches, 0 dropped (forced MTP 300 tok + speculation-off 300 tok, `flush_interval_ms=10`).
  - `fine-full.irpf`: 259,000 dispatches, 0 dropped (short auto warmup + timed 300 tok + 8K prefill, `flush_interval_ms=2`).
  - `fine-c4.irpf`: 1,021,602 dispatches, 0 dropped (3 warmups + 1 timed C4 rep, 4×400 tok, `flush_interval_ms=2`).
  - `fl-full.irpf`: 145,408 dispatches, 0 dropped (8K prefill + un-warmed short auto 300 tok).
  - `hal-full.irpf`: 4,096 dispatches, **129,289 dropped** (no periodic flush flag -> truncated at initial 4,096 ring entries; excluded from per-pass sums).
- **Loom unprofiled controls & Prometheus `/metrics` diffs:** `ctrl13-{full,long,c4}.{log,*.before,*.after}`, `isolated.{short,2k,32k}.{before,after,sse}`, `p12/{A1,A3,A4,B3,B4}.out` (head-screen A/B), and `p12/{auto1,auto2,mtp1,mtp2}.{out,c4.before,c4.after}` (C4 auto vs forced MTP A/B).
- **Gungnir Phase 13 artifacts & sources:** commit `d471c24` (Phase 13 release binary `c4480aa`), `src/qwen4/{qwen4_engine.hip,qwen4_depth.hpp}`, `src/engine/{batch.hpp,batch.cpp,server.cpp}`, Phase 13 logs (`q4-none-{short,2k,32k,c4}.log`, `q4-c4-none-4-*.server`, `repeat-{A,B}{1..4}/`, `mode-{ar,mtp,hybrid,q8}.json`, `essay-*.json`, `width-*.json`, `hybrid-short.log`), and Phase 13 `rocprofv3` short-decode trace (`1917627_kernel_trace.csv`, 255,829 rows) plus Phase 12/13 C4 and 32K profiles (`docs/history/11-13-verification/phase12-controls.md`, `docs/history/11-13-verification/phase13-profile.md`).

---

## 1. Speculation Efficiency: Tokens/Pass, Acceptance, Depth/Width, and Pass Counts

### 1.1 Exact Metrics Across Short, 2K, 32K, and C4

Note on accounting conventions:
- A completion of $N$ tokens produces **1 token from prefill** and **$N-1$ tokens from decode passes**.
- In Loom Prometheus metrics, `decode_tokens = N - 1` per request, `draft_accepted_inputs` = accepted speculative tokens, and `decode_passes = (N - 1) - draft_accepted_inputs` (each pass emits `1 + accepted` tokens, so `traversals = prefill_chunks + decode_passes`). Loom emits **one SSE event per pass** (`events = 1 + decode_passes`).
- Gungnir emits **one SSE event per token** (`events = N`), and `spec_cycles = (N - 1) - spec_accepted`.
- Chat templates differ by 11 prompt tokens (`40 vs 29` on short, `33,400 vs 33,389` on 32K) because Loom prepends a system turn and ends with `<think></think>`, whereas Gungnir omits the system turn and ends with `<think>\n\n</think>\n\n`.

| Workload & Engine / Mode | Output / Decode Tok | Decode Passes | Tok / Pass | Drafted (Proposed) | Accepted | Accept Rate | Draft Depth / Live Width Policy | Unprofiled Wall Rate |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **Short (300 tok, 1 stream)** | | | | | | | | |
| Loom `auto` (timed, `isolated.short` / `A3-auto`) | 300 / 299 | **139** | **2.151** | 312 | 160 | **51.28%** | DFlash2 block-8 + EVICT `gsurv10` (mean 2.24 drafts/pass; verify width 2–8, mostly 2–4) | **98.00 tok/s** (`ctrl13`) / 98.4 (`A3`) |
| Loom `auto` (all 6 reqs incl. 3 warmups, `ctrl13-full.short`) | 1,800 / 1,794 | 846 (141.0/req) | 2.121 | 1,860 | 948 | 50.97% | DFlash2 + EVICT (warmups use different 47-tok prompt) | 98.00 median |
| Loom forced `mtp` (`single-full` / `A3-mtp`) | 300 / 299 | **146** | **2.048** | 287 | 153 | **53.31%** | MTP depth 1–3, `min_prob=0.85` (active rounds `{1:54, 2:43, 3:49}`, mean 1.97 drafts/pass) | **98.0 tok/s** (`A3-mtp` 3,050 ms dec) |
| Loom `off` (`single-full` / `A3-off`) | 300 / 299 | 299 | 1.000 | 0 | 0 | — | AR (width 1) | 63.1 tok/s (`A3-off`) |
| Gungnir P13 `mtp` (`mode-mtp.json` / `q4-none-short`) | 300 / 299 | **151** | **1.980** | 307 | 148 | **48.21%** | Adaptive `DraftDepth` 0–3 (widths `{1:1, 2:33, 3:77, 4:40}`, mean 2.03 drafts/pass) | **69.95–69.97 tok/s** |
| Gungnir P13 `hybrid` (`mode-hybrid.json` / `hybrid-short`) | 300 / 299 | 147 | 2.034 | 347 | 152 | 43.80% | 10 cycles DFlash2 depth-7 (`19/70 = 27.1%`, pos `[8,2,2,2,2,2,1]`), then 137 MTP cycles (`133/277 = 48.0%`) | 68.65–68.91 tok/s |
| Gungnir P13 `ar` (`mode-ar.json`) | 300 / 299 | 299 | 1.000 | 0 | 0 | — | AR (width 1) | 54.10 tok/s |
| **2K Decode (4×256 tok, 1 stream)** | | | | | | | | |
| Loom `auto` (`isolated.2k`, 4 samples, no warmup) | 1,024 / 1,020 | **423** (122/112/114/75) | **2.411** (2.09/2.28/2.24/**3.40**) | 930 | 597 | **64.19%** | DFlash2 + EVICT + 1-pass prompt lookup (sample 3 Markdown ToC: 75 passes = 3.40 tok/pass, **134.3 tok/s**) | **101.28–101.33 tok/s** median |
| Loom `auto` (all 15 reqs incl. 3 warmups, `ctrl13-full.2k`) | 3,972 / 3,957 | ~1,698 | 2.330 | 3,714 | 2,259 | 60.82% | DFlash2 + EVICT (`kv_pos < 8192`) | 101.28 median |
| Gungnir P13 `mtp` (`q4-none-2k.log`, 4 samples) | 1,024 / 1,020 | ~460–490 (est.) | ~2.08–2.22 (sample 3 ~2.6–2.7) | n/a (HTTP) | n/a | n/a | Adaptive MTP depth 0–3 (hard cap 4 tok/pass; sample 3 hits 94.05 tok/s) | **69.12** (rep 2) / **71.98** (rep 3) |
| **32K Decode (128 tok, 1 stream)** | | | | | | | | |
| Loom `auto` → **MTP** (`isolated.32k` / `ctrl13-long.32k`) | 128 / 127 | **65** | **1.954** | 114 | 62 | **54.39%** | `kv_pos >= 8192` routes to **MTP** (`min_prob=0.85`, mean 1.75 drafts/pass) | **92.11–92.20 tok/s** (88.47 cold) |
| Loom `auto` (all 6 reqs incl. 3 warmups, `ctrl13-long.32k`) | 1,284 / 1,278 | 624 (decode) | 2.048 | 1,266 | 654 | 51.66% | Warmups are short (DFlash2); 32K timed reqs are MTP | 92.11 median |
| Gungnir P13 `mtp` (`q4-none-32k.log`) | 128 / 127 | ~63–65 (est.) | ~1.95–2.02 | n/a (HTTP) | n/a | n/a | Adaptive MTP depth 0–3 + QSA sparse (50 extra dispatches/pass) | **70.20–70.28 tok/s** (58.55 cold) |
| **C4 Steady-State (4×400 tok)** | | | | | | | | |
| Loom `auto` (`ctrl13-c4`, 6×4=24 streams + 1 check) | 9,608 / 9,583 | 1,296 total (~200–205/rep steady) | **7.78** steady (~1.95/stream) | 9,467 | 4,687 | **49.51%** | Multi-stream DFlash2 (`4×4=16` cap, `dflash_evict_multi=1`, mean ~1.92 drafts/stream/pass) | **218.77 tok/s** (`ctrl13-c4`) |
| Loom `auto` (`p12/auto1..2`, 24 streams each) | 9,608 / 9,583 | 1,323 / 1,297 | ~7.4–7.7 steady | 9,609 / 9,220 | 4,623 / 4,637 | 48.11% / 50.29% | Multi-stream DFlash2 (`dfl_verify_m16`) | 212.77 / 215.83 tok/s |
| Loom forced `mtp` (`p12/mtp1..2`, 24 streams each) | 9,608 / 9,583 | 1,328 / 1,328 | ~7.4–7.6 steady | 8,052 / 7,990 | 4,461 / 4,485 | **55.40% / 56.13%** | 4-stream MTP (`4×4=16` cap, `min_prob=0.85`, mean ~1.58 drafts/stream/pass) | **219.73 / 217.58 tok/s** |
| Gungnir P13 `mtp` (`q4-c4-none-4` & `repeat-B3/B4`, per timed rep of 4×400) | 1,600 / 1,596 | **238–251** (~243/rep) | **6.45–6.58** (~1.64/stream) | 970–981/rep | 624–637/rep | **63.6%–65.5%** | `BatchScheduler` `multi_cap=1` (`4×2=8` rows; 1 draft/stream/pass, peak 8–9 rows) | **127.43–130.11 tok/s** |

### 1.2 How Loom's Hybrid Router, EVICT, and Confidence Cutoff Govern Pass Counts

- **`hybrid_router.loom` (`@qwen38.hybrid_route_choose` + `@qwen38_hybrid_probation_feedback`):**
  - Long-context cutoff: `kv_pos >= drafter_long_context` (`8192`) unconditionally routes to MTP (`active_route = 0`).
  - Probation: Each resident row starts in `state = 0` (`probation`) on DFlash2. After `8` DFlash2 verify passes, if `dfl_outputs * 100 < dfl_passes * 250` (`< 2.50` emitted tok/pass), it marks `state = 2` (`switched_mtp`); otherwise `state = 1` (`locked_dflash2`) for the rest of the turn. On the printing-press essay, the structured title/opening (`#`, ` The History`, ` of the Printing Press\n\nLong`, …) passes the 8-pass probation threshold, locking `fine-full` onto DFlash2 for all 139 passes (`cb=33` / `cb=36`).
  - Multi-stream C=3..4 cohorts (`first_count >= 3 && first_count <= 4`, note `C=2` is excluded by `ge3` and uses `mtp_m4`): routes to shared multi-stream DFlash2 (`active_route = 2`, `active_width = 4`, so `4×4 = 16` rows into `dfl_verify_m16`) whenever all spans are eligible and `< 50%` of the cohort has `state == 2`. In `fine-c4.irpf` rep 1, the RLE sequence of all 218 decode epochs is: `196 dfl_ms → 1 mtp_m4 → 4 dfl_ms → 4 mtp_m4 (C=2 tail) → 13 dfl_s1 (C=1 final stream)`.
- **EVICT `gsurv10` dynamic verify-width controller (`kernel/dflash_selector.loom:605-896`):**
  - Enabled for both single-stream (`dflash_evict = 1`) and multi-stream (`dflash_evict_multi = 1` in `config.loom`).
  - DFlash2 always runs its 5-layer backbone at trained `block_size = 8` (`[anchor, 248077 × 7]`). In `dflash_chain_publish`, a 9-bin survival table maps each position's 16-candidate softmax confidence `gs` to predicted survival probability `phat`, computes cumulative expected tokens `E[tok(w)]`, and maximizes `E[tok(w)] / C(w)` against a calibrated piecewise `gfx1151` step-cost curve (`[22.1, 24.0, 25.5]` ms for `w=1..3` in `verify_le4`, jumping to `[28.2, 29.6, 30.8, 32.1]` ms for `w=4..7` in `verify_le8`). Uncertain prose proposals are trimmed to `w=1..3` before target verification (yielding `312 / 139 = 2.24` mean drafts/pass on short essay, and `~1.92` drafts/stream/pass in C4), while predictable spans (like 2K sample 3 Markdown ToC) keep `w=4..7`.
- **MTP confidence cutoff (`shared/kernel/sequence/qwen3_8/mtp_proposal.loom:128-184`) + 1-pass prompt lookup (`propose.loom:157-177`):**
  - Both MTP and DFlash2 run a GPU prompt-lookup scan (`flash_next_lookup_*`, `14–31 µs`) before neural drafting so verbatim copies (e.g. 2K headings/code) finish at zero neural cost.
  - MTP computes online-softmax probability of the chosen draft token inside `flash_next_mtp_compact_head_argmax_m1/m4`; `@qwen38_mtp_proposal_advance_confident` stops further neural rounds for any span whose probability drops below `minimum_probability = 0.85` (yielding exact active-round histogram `{1:54, 2:43, 3:49}`, mean `1.97` rounds, `287` total drafts in `single-full.irpf`).
- **Gungnir (`src/qwen4/qwen4_depth.hpp`, `src/engine/batch.cpp:192`):**
  - Single-stream uses EMA `ms/token` hysteresis (`DraftDepth`, depth `0..3`), running all `depth` steps unconditionally with no per-step confidence early-stop (`{1:1, 2:33, 3:77, 4:40}` = 307 drafts, mean `2.03/pass`).
  - Multi-stream hard-caps `multi_cap = speculative >= 4 ? 1 : (speculative >= 2 ? 2 : depth)`, locking C4 to `4×2 = 8` rows (`1` draft/stream).

---

## 2. Exact GPU Time of Drafting, State Commit/Rollback, and Inter-Pass Wall Gaps

### 2.1 Drafting & Drafter Warm Cost (Per Pass, GPU Dispatch Sums)

| Engine & Drafter | Trace / Source | Draft GPU Sum (ms/pass) | Draft Head Sub-Cost (ms) | Warm / Catch-up GPU Sum (ms/pass) | Total Draft+Warm GPU (ms/pass) | Architectural Mechanism |
|---|---|---:|---:|---:|---:|---|
| **Loom MTP (`cb=30`, 1 stream)** | `single-full.irpf` (n=146) | **1.799** med (1.771 mean) | **0.707** (mean 0.698 / 1.97 rds = **0.354/rd**) | **0.314** (`cb=32`, hybrid warm) | **2.113** | 75.8 MB load-time Q4_0 compact head (65,812 rows, 1,152 B/row) + in-register Q8_1 quant + fused online-softmax argmax; `min_prob=0.85` early exit; `mtp_input_fused` |
| **Loom DFlash2 (`cb=33`, 1 stream)** | `fine-full.irpf` (n=139) | **1.856** med (1.866 mean) | **0.361** (`sketch_s1` 0.262 + `topk64` 0.062 + `tail` 0.015 + `quant` 0.020) | **0.326** (`cb=38`, hybrid warm) | **2.182** | 5L BF16 WMMA `le8` (`swiglu` 0.656 + `linear` 0.528 + `qkv` 0.133 + `attn_lds` 0.069) + **56.82 MiB Q2S 2-bit `iu8` WMMA sketch** + top-64 exact Q6_K rescore + EVICT `gsurv10` |
| **Loom DFlash2 (`cb=39`, C4 4 streams)** | `fine-c4.irpf` (n=200) | **2.523** med (**0.631/stream!**) | **0.465** (`sketch_ms` 0.297 + `topk64` 0.065 + `tail` 0.055 + `quant_ms` 0.045) | **0.405** (`cb=38`, hybrid warm, all 4 streams) | **2.928** (**0.732/stream!**) | Batched 4×8=32 rows in ONE 5L `wmma_m32` pass (`swiglu_m32` 0.879 + `linear_m32` 0.785 + `linear_q8` 0.190 + `attn` 0.101) + **`sketch_ms` reads 56.82 MiB ONCE for all 28 masked rows** |
| **Loom MTP (`cb=31`, C4 tail 2–3 streams)** | `fine-c4.irpf` (n=5) | **2.828** med | **1.058** (`m4` + `m1` compact Q4_0) | **0.405** | **3.233** | 2-stage wave32 butterfly Q4_0 compact head with 10 KiB LDS cooperative Q8_1 quant |
| **Gungnir MTP (1 stream, d=1/2/3)** | `1917627_kernel_trace.csv` + `mode-mtp.json` | **2.146** mean (1.06/2.13/3.19 at d=1/2/3) | **0.483/step** (`qwen4_q6k_gemv_kernel`, 148.38 ms / 307 steps) | included in `draft_ms` (~0.08–0.25 ms `kv_fill_graph` on full accept) | **2.19** GPU sum (**2.513 ms** wall `draft_ms` incl. async `restore_snapshot`) | Graphed `mtp_chain` (`hipGraphLaunch`), but reads unconverted **110.1 MB Q6_K** (65,536 × 1,680 B) per step; no confidence early-stop; no prompt lookup |
| **Gungnir DFlash2 (1 stream, d=7)** | `mode-hybrid.json` (n=10) | **6.30** wall `draft_ms` (incl. deferred warm) | **~2.9–3.0** (`project_dense` 417.18 MB Q6_K + `df2::top16` ~1.08 ms) | sequential `warm_draft` + `prefill_mtp_kv` | **6.30** | **Ungraphed** (~100+ launches/call in `qwen4_engine.hip:1348-1393`), 3× separate `draft_quant`/layer, separate `gate`/`up`, **full 417.18 MB Q6_K head** |
| **Gungnir MTP (C4, 4×1)** | `qwen4_engine.hip:2852` + `width-B1.json` | **~1.8–2.1** (ungraphed `draft_spans`, 4×1) | **~0.50–0.65** (4-row Q6_K 65,536) | **~0.64** (`kv_fill_graph` × ~2.56 accepted streams) | **~2.5–2.7** (excl. rollback) | **`draft_spans` is NOT graphed**; launches individual kernels per round + `hipStreamSynchronize` |

Note on Loom's `hybrid_warm.loom`: Loom warms **both** MTP (`blk.40` QSA KV + carry) **and** DFlash2 (draft vocab + 5-layer SWA-2048 F16 KV ring) on *every* accepted epoch in `0.31–0.41 ms` (`command.concurrent` with disjoint SSA buffers). That guarantees zero-replay mid-request switching between DFlash2 and MTP across 1↔2↔3↔4 stream transitions and long-context crossings.

### 2.2 State Commit / Rollback Cost: `gdn_commit_fused_5l` + Deferred Fold Ring vs. Gungnir Snapshot/Rollback

This is one of the sharpest architectural divergences between the two engines:

- **Loom (`speculation.loom`, `kernel/gdn_commit_fused.loom`, `kernel/gdn_decode.loom`):**
  1. **Zero GDN snapshots during verify:** During speculative verification, `gdn_decode_cap` leaves the 62.91 MB FP32 state matrix untouched and captures only compact transition inputs (`qkv` `bf16[8192]` + `alpha` `f32[32]` + `beta` `f32[32]` = `16,640 B/token/layer` = `0.50 MB/token` across 30 GDN layers).
  2. **6 concurrent persistent launches (`gdn_commit_fused_5l`) + 8-slot deferred fold ring (`gdn_fold_defer`):** After `qwen38_accept_spans` (4–6 µs) writes the accepted frontier, `speculation.loom` launches 6 concurrent `gdn_commit_fused_5l` kernels (each covering 5 GDN layers = 30 layers total, 0-LDS 64B coalesced quad-transpose, ≤96 VGPRs, 100% occupancy). Rather than reading and writing the 62.91 MB FP32 state matrix on every commit, `gdn_commit_fused_5l` checks `rc + span_len <= 8` (`kernel/gdn_commit_fused.loom:900-926`): when it fits, it appends only the accepted tokens' `k`/`v` (BF16) and `(ki, dc, bg)` scalars (F32) into a **3.87 MiB/row deferred ring** (`30 × 135,424 B`), writing ~1.0 MB/pass instead of 125.8 MB RMW!
  3. **Lazy flush inside the next verify (`gdn_lazy_fold`, `kernel/gdn_decode.loom:117-249`):** Because the ring contains only *already-committed* tokens from prior epochs, the next epoch's `gdn_decode` (which must read the 62.91 MB base state into registers anyway) folds `ring[0..rc-1]` in registers and—whenever `rc >= 5` (`do_lazy_flush`)—writes the folded committed base state back to DRAM and zeroes `ring_cnt = 0`. Thus `gdn_commit_fused_5l` almost never flushes!
  4. **Measured IRPF device times (all 30 GDN layers + PLE/QSA commit):**
     - `fine-full` short auto (n=139): `gdn_commit_fused_5l` median **47.5 µs** (mean **52.6 µs**, min 43.9 µs, p90 55.1 µs, 1 flush at 600.6 µs); `commit_other` (PLE + 10 QSA tails/coords) = **19.0 µs**; total `commit_span` = **76 µs**.
     - `single-full` forced MTP (n=146): `gdn_commit_fused_5l` median **59.6 µs** (mean **61.5 µs**, max 89.2 µs); `commit_other` = **19.0 µs**; total `commit_span` = **89 µs**.
     - `fine-c4` C4 rep 1 (n=200 M16): `gdn_commit_fused_5l` median **165.9 µs** (mean **160.9 µs** for all 4 streams!); `commit_other` = **27.0 µs**; total `commit_span` = **201 µs**.
     - Combined `gdn_fwd + commit_gdn`: **0.769 ms/pass** (short auto), **0.781 ms/pass** (short MTP), **2.006 ms/pass** (C4, 16-row capacity).

- **Gungnir (`src/qwen4/qwen4_engine.hip:1469-1490`, `3578-3584`, `3417-3423`):**
  1. **In-kernel full-state snapshots on every rejectable prefix:** During verify, Gungnir mutates live GDN/PLE state in place and writes a full `30 × 32 × 128 × 128 × 4 = 62.91 MB` FP32 snapshot for every rejectable prefix (`71.28 MB` PMC counter writes at width 3 per `docs/history/11-13-verification/phase13-profile.md:166`; **251.66 MB** logical snapshots per C4 width-8 pass; **440.4 MB** per depth-7 DFlash2 pass).
  2. **Explicit rollback copy on every rejection (`qwen4_restore_snapshot_kernel`):** Measured in `1917627_kernel_trace.csv` at **523.6 µs** (min/med/max 521–531 µs) per rejected stream.
     - Short MTP (`151` cycles, `92` rejections): **48.17 ms total** = **0.319 ms/pass amortized**! Combined `gdn_fwd (0.803 ms) + restore_snapshot (0.319 ms)` = **1.122 ms/pass** (vs Loom **0.769 ms/pass**, a **+0.353 ms/pass** penalty).
     - C4 width-8 (4 streams, ~64% acceptance → ~1.44 rejected streams/pass): `gdn_fwd` = **2.63 ms** (`docs/history/11-13-verification/phase12-controls.md:23`) + `1.44 × 0.524 ms` = **0.75 ms** `restore_snapshot` = **3.38 ms/pass** (vs Loom C4 M16 **2.01 ms/pass**, a **+1.37 ms/pass** penalty at half the row capacity!).

### 2.3 Inter-Pass Wall Gaps, Submission Architecture, `completion_spin_ns`, and Async Overlap

| Overhead Component | Loom Short (`fine-full.irpf`, n=139) | Loom MTP (`single-full.irpf`, n=146) | Loom OFF (`single-full.irpf`, n=298) | Loom C4 (`fine-c4.irpf`, n=196 M16) | Gungnir P13 Short (`mode-mtp.json` / `1917627`) | Gungnir P13 C4 (`repeat-B3/B4` / `batch.cpp`) |
|---|---:|---:|---:|---:|---:|---:|
| **Intra-CB / intra-graph dispatch bubble** | **0.545 ms/ep** (0.68 µs/ds × 800 ds) | **0.665 ms/ep** (0.79 µs/ds × 839 ds) | **0.559 ms/ep** | **0.842 ms/ep** (0.74 µs/ds × 1,141 ds) | Unprofiled ~0.2–0.4 ms/ep (744 target ds in 1 HIP graph; `rocprofv3` inflates to 24.5 ms) | Unprofiled ~0.5–1.0 ms/ep (1,158 target ds in 1 HIP graph; `draft_spans` ungraphed) |
| **`propose → ple_begin` + `ple_begin → ver_prefix`** | **0.019 ms** (10 + 9 µs) | **0.020 ms** (10 + 10 µs) | **0.018 ms** (9 + 9 µs) | **0.019 ms** (10 + 9 µs) | **Sync #1 (`hipStreamSynchronize`)** after `run_mtp_chain` + host `gather_ple_upload` | **Sync #1 (`hipStreamSynchronize`)** after ungraphed `draft_spans` + host `gather_ple_upload` |
| **`ver_prefix (L0) → ver_suffix (L1..39)` (PLE I/O stall)** | **0.300 ms** med (0.322 mean; 44.73 ms tot) | **0.820 ms** med (0.941 mean; 137.41 ms tot) | **0.013 ms** med (hot cache!) | **0.279 ms** med (0.304 mean; 66.17 ms tot) | Synchronous host `memcpy` on mmap'd shard-2 **before** L0 (0 overlap; cold major faults stall entire pass!) | Synchronous host `memcpy` on mmap'd shard-2 **before** L0 (**102K–107K major faults**, ~3–4 ms/pass in HTTP C4!) |
| **`ver_suffix → warm`** | **0.027 ms** | **0.028 ms** | **0.027 ms** | **0.028 ms** | **Sync #2 (`hipStreamSynchronize`)** in `read_tokens` (~20–50 µs), then async enqueue | **Sync #2** in `read_tokens` + **Sync #3** (`qwen4_engine.hip:3437`) after rollback/`kv_fill` |
| **`warm → next propose` (host epoch turnaround)** | **0.166 ms** med (22.44 ms tot) | **0.158 ms** med (23.66 ms tot) | **0.154 ms** med (45.94 ms tot) | **0.230 ms** med (48.82 ms tot) | Included in `commit_submit_ms` (**0.011 ms**) + Sync #1/2 wakeups + SSE callback on same thread | `BatchScheduler` lock/notify + 4× SSE worker wakeups + Sync #3 |
| **Total inter-CB / inter-pass idle gap** | **0.529 ms/ep** (73.52 ms = **2.25%** of wall) | **1.150 ms/ep** (167.86 ms = 4.83%, cold PLE) | **0.212 ms/ep** (63.05 ms = **1.23%** of wall) | **0.599 ms/ep** (117.34 ms = **1.61%** of wall) | **~0.05–0.15 ms/ep** warm native (`mode-mtp.json`); +PLE faults on cold HTTP | **~3.5–4.5 ms/ep** in HTTP C4 (PLE faults + 3× sync + ungraphed draft) |

**Architectural takeaways on host/GPU overlap:**
- **Loom's `completion_spin_ns=4294967295` (`--device=amdgpu://?completion_spin_ns=4294967295`):** Eliminates OS kernel-wait/interrupt wakeup latency on the IREE AMDGPU semaphore poll thread. All 5 reusable HAL command buffers per epoch (`propose`, `ple_begin`, `ver_prefix`, `ver_suffix`, `warm`) chain via device semaphores at **9–28 µs** spacing, and the full host epoch boundary (`warm → next propose`, including feedback readback, `hybrid_router`, SSE chunk flush, and next-epoch submission) takes only **154–166 µs** (single-stream) and **230 µs** (C4).
- **Loom's Layer-0 / PLE `read_indirect` overlap (`verify.loom:97-110`):** Loom splits target verification into `ver_prefix` (Layer 0, `0.52–0.91 ms`) and `ver_suffix` (Layers 1..39 + head + accept + commit). Because Layer 0 executes before Layer 1's PLE injection, Loom initiates async PLE `read_indirect` I/O right after `ple_begin` and runs Layer 0 concurrently, hiding the first `0.52–0.91 ms` of PLE I/O behind real GPU compute! Only the tail beyond Layer 0 appears as the `ver_prefix → ver_suffix` gap (`0.28–0.30 ms` warm, collapsing to `0.013 ms` when hot in `single-full` OFF).
- **Loom's IRPF profiler overhead:** Comparing `fine-full.irpf` (`3,261 ms` decode) against unprofiled `A3-auto` / `ctrl13-full` (`3,038–3,051 ms`) shows `~210 ms` (`~1.5 ms/pass`, ~6.9%) from `flush_interval_ms=2` dispatch timestamping; in C4 (`fine-c4.irpf` `37.25 ms/ep` vs `ctrl13-c4` `34.74 ms/ep`), IRPF overhead is `~2.5 ms/ep` (~7.2%). By contrast, `rocprofv3` on Gungnir adds `~24.5 ms/pass` (`3,300 ms` across 151 cycles, dropping essay decode from `69.95` to `37.60 tok/s`).
- **Gungnir's SSE & sync structure (`src/engine/server.cpp:510-550`, `src/engine/batch.cpp:163`, `src/qwen4/qwen4_engine.hip`):**
  - On single-stream `--parallel 1`, `server.cpp` calls `generate_m4` directly (2 syncs/cycle; async rollback/kv_fill overlaps with `on_token` SSE send). When warm (zero PLE page faults), `mode-mtp.json` proves Gungnir's native host+sync overhead is tiny (`~0.05 ms/cycle`), and HTTP short decode (`69.97 tok/s` in `q4-none-short.log` rep 3, `70.03` in `repeat-B3`) matches native `mode-mtp.json` (`69.95 tok/s`) within `0.1%`!
  - On C4 (`--parallel 4`), `BatchScheduler` adds a **3rd synchronous `hipStreamSynchronize`** at `qwen4_engine.hip:3437` (eliminating async rollback/`kv_fill` overlap), runs `draft_spans` **ungraphed**, and stalls the entire 4-stream cohort whenever `stage_ple_rows` hits major page faults on mmap'd `per_layer_token_embd` shard-2.

---

## 3. Why Loom Multi-Stream DFlash2 Runs 4×4=16 Rows in C4 vs. Gungnir's 4×2=8 MTP — and Why Gungnir's DFlash2/Hybrid Trials Lagged

### 3.1 Why 4×4=16 Works in Loom C4 (Both DFlash2 and MTP!) but Crashes in Gungnir C4

In `docs/history/11-13-verification/phase12-schedule.md` (GUNG-316), Gungnir explicitly tested widening C4 from `4×2=8` to `4×4=16` rows and had to revert because steady throughput **dropped from 125–129 tok/s to 95–105 tok/s**. Meanwhile, Loom runs `4×4=16` capacity in C4 at **218.77 tok/s** (`auto` multi-stream DFlash2) and **219.73 tok/s** (forced `mtp`). Four quantitative differences explain the opposite scaling slopes:

1. **Target verification cost scaling (`8 → 16` rows):**
   - **Gungnir (`docs/history/11-13-verification/phase12-controls.md:116-118`, `width-B1.json`):** Moving from 8 to 16 rows adds **+17.42 ms** of target GPU time (`40.21 → 57.63 ms` on fixed prompts; unprofiled `width-B1.json` jumps from **42.20 ms/cycle** at width 8 to **65.50 ms/cycle** at width 16 = **+23.3 ms/cycle, +55%**!). Routed MoE alone explodes from `18.07 → 30.38 ms` (+12.31 ms) because 4-entry groups leave 38.7/54.9 groups partial and use integer dot loops. To break even at 16 rows under Gungnir's acceptance (`441` vs `325` commits in 48 cycles = `+35.7%` commits), 16-row cycles had to finish below `57.2 ms`, missing by `+8.3 ms/cycle`.
   - **Loom (`fine-c4.irpf` `cb=41+40`):** Loom's `q4_s4_{gate,down}_0ulp` (32 channels/wave FP16 WMMA handling 1, 2–8, and 9–16 expert uses inline), `q8_dec_m16`, `hc_up_s4_16f`, and `head_q6_k_wmma_m16` verify the entire **16-row capacity** cohort in **32.60 ms GPU sum** (`0.90` L0 + `31.70` L1..39; `15.93 ms` routed — **24% faster than Gungnir's 8-row 20.90 ms routed!**).
2. **Adaptive per-stream draft pruning vs. blind fixed depth 3:**
   - When Gungnir widened C4 to `4×4=16`, it had no confidence cutoff or EVICT controller, so it proposed 3 drafts on every stream every pass (`4,368` drafted → `1,695` accepted = **38.8% acceptance**), forcing all 16 rows through the expensive target every pass.
   - Loom uses **EVICT `gsurv10`** (`dflash_evict_multi=1` in `auto`, `49.5%` acceptance, ~1.92 drafts/stream/pass → **~11.7 live rows/pass average**, routed time histogram peaks at 14–17 ms instead of max 21 ms!) or **`minimum_probability = 0.85`** (in forced MTP C4, **55.4–56.1% acceptance**, ~1.58 drafts/stream/pass → **~10.3 live rows/pass average**, `33.94 ms/epoch` → **219.73 tok/s**!).
3. **4-stream drafting cost (`2.52 ms` batched vs. ungraphed serial):**
   - Loom's `dfl_prop_ms` (`cb=39`) executes all 4 streams × 8-token blocks (`M=32` rows) in a single `wmma_m32` pass (`1.85 ms` 5L backbone + `0.10 ms` LDS split-K WMMA SWA attention) and reads the **56.82 MiB Q2S 2-bit sketch ONCE** for all 28 masked rows (`0.465 ms` total head + top-64 exact rescore) = **2.523 ms total (0.63 ms/stream)**.
   - Gungnir's `draft_spans` (`qwen4_engine.hip:2852`) is ungraphed, runs 3 sequential rounds across 4 streams, and reads 110.1 MB Q6_K per round.
4. **GDN state commit scaling (`0.166 ms` vs. `755 MB` snapshots):**
   - Widening Gungnir C4 to `4×4=16` requires **12 rejectable prefixes × 62.91 MB = 754.97 MB** of FP32 snapshot writes per pass (`gdn_fwd` rises from `2.50 → 3.72 ms` + `restore_snapshot` on rejected streams).
   - Loom's deferred fold ring (`gdn_commit_fused_5l`) writes zero snapshots during verify and commits all 4 streams in **0.166 ms** (`gdn_fwd + commit = 2.01 ms`).

### 3.2 Six Root Causes Behind Gungnir's Failed/Lagging DFlash2 & Hybrid Trials

Auditing `src/qwen4/qwen4_engine.hip:1280-1393, 3539-3634`, `mode-hybrid.json`, `docs/history/09-10-baselines/phase9-dflash2.md`, `docs/history/09-10-baselines/phase9-hybrid-int.md`, and `docs/history/09-10-baselines/phase10-dflash.md` isolates why Gungnir's DFlash2 gained +44–52% on synthetic counting/JSON (`154.6 tok/s`) but **regressed on real prose (`68.91 vs 69.95 tok/s` in `mode-hybrid.json`), code (`−7.7%`), and math (`−7.1%`)**:

1. **Full 417.18 MB Q6_K draft LM head (`qwen4_engine.hip:1383`):** `project_dense(head, d.quant, d.scale, d.logits, 7)` reads the entire 417 MB target head for 7 rows (~1.9–2.2 ms) and writes 6.95 MB of FP32 logits for `df2::top16` (~1.08 ms) = **~3.0 ms head cost alone**, vs Loom's **0.361 ms** Q2S 2-bit WMMA sketch + top-64 exact rescore (**8× faster**).
2. **Ungraphed, unfused 5-layer DFlash2 backbone (`qwen4_engine.hip:1348-1393`):** Mainline `d471c24` has zero `hipGraphLaunch` in `propose()` (Phase 10.7 `4a52484` graphed it for only +0.54% on Numbers because the Q6_K head and verify dominated, and was never merged). Every call launches >100 individual kernels with 3 separate `draft_quant` passes per layer and separate `gate`/`up` matmuls, costing **6.30 ms/cycle** (`mode-hybrid.json`: `63.0 ms / 10 cycles`) vs Loom's **1.86 ms** (`dfl_prop_s1`) + **0.33 ms** (`hybrid_warm`) = **2.19 ms** (**2.9× faster**).
3. **No EVICT adaptive verify-width controller (`qwen4_engine.hip:3541`):** Gungnir always verifies all `rows = 1 + 7 = 8` tokens on every DFlash2 cycle. On `mode-hybrid.json` (printing-press essay), those 10 depth-7 cycles spent **39.77 ms/cycle** verifying (`397.7 ms` total) + **6.30 ms/cycle** drafting = **46.1 ms/cycle** while accepting only `19/70` drafts (`dflash_accepted_by_position = [8, 2, 2, 2, 2, 2, 1]`, `2.90 tok/cycle` = **62.9 tok/s**, slower than MTP's `69.95 tok/s`). Loom's EVICT cuts uncertain positions to `w=1..3` (`20.1 ms` verify), turning the same DFlash2 checkpoint into **98.0 tok/s**.
4. **7× FP32 GDN snapshots (`440.4 MB/pass`) + `0.524 ms` rollback (`docs/history/09-10-baselines/phase9-hybrid-int.md:43`):** Writing 7 full GDN snapshots every cycle inflates Gungnir's 8-row verify time, and 9/10 prose cycles trigger `restore_snapshot`.
5. **Harsh probation fallback + double sequential warm (`qwen4_engine.hip:3585-3604`):** Gungnir falls back to MTP permanently once `spec_cycles >= 4 && spec_accepted < 2 * spec_cycles` (`< 3.0` emitted tok/pass, stricter than Loom's `< 2.50` after 8 passes), and runs `warm_draft` and `prefill_mtp_kv` sequentially—so on prose it pays `+65 ms` of unrecovered 8-row penalty across the first 10 cycles before switching to MTP (`4,415.7 ms` vs `4,350.6 ms`).
6. **Single-slot architectural lock (`qwen4_engine.hip:848`):** DFlash2 explicitly rejects `parallel > 1`, preventing any multi-stream amortization in C4.

---

## 4. Complete Millisecond-by-Millisecond Wall-Clock Reconciliation (Target GPU Sum → HTTP Wall tok/s)

Every table below accounts for **100% of elapsed milliseconds** from summed target GPU kernels to measured HTTP wall-clock throughput.

### 4.1 Short Decode (300 output tokens = 1 prefill + 299 decoded tokens)

| Accounting Stage | Loom `auto` Profiled (`fine-full.irpf`, 139 passes) | Loom `auto` Unprofiled (`ctrl13` / `A3`, 139 passes) | Loom Forced `mtp` Profiled (`single-full`, 146 passes) | Gungnir P13 `mtp` Profiled (`1917627`, 151 passes) | Gungnir P13 `mtp` Unprofiled (`mode-mtp` / `q4-none-short`, 151 passes) |
|---|---:|---:|---:|---:|---:|
| **Target body GPU sum** (L0..39: routed, dense, HC, GDN fwd, QSA, shared, route, PLE, embed) | **2,666.81 ms** (19.19/p) | ~2,510 ms (~18.06/p) | **2,756.39 ms** (18.88/p) | **3,748.65 ms** (24.83/p) | **~3,620 ms** (~23.97/p) |
| **Target LM head + argmax** (Loom: screened; Gungnir: full 248K Q6_K) | **126.95 ms** (0.91/p) | ~120 ms (~0.86/p) | **136.97 ms** (0.94/p) | **275.16 ms** (1.82/p) | **~273 ms** (~1.81/p) |
| **Subtotal: Target Verify GPU Sum** | **2,793.76 ms** | **~2,630 ms** | **2,893.36 ms** | **4,023.81 ms** | **~3,893.5 ms** (`verify_ms`) |
| **Accept + State Commit / Rollback** (Loom: `accept` + `gdn_commit_fused_5l` + PLE/QSA; Gungnir: `restore_snapshot` × 92) | **10.81 ms** (0.078/p) | ~10.5 ms (0.076/p) | **12.62 ms** (0.086/p) | **48.17 ms** (0.319/p) | **~48.2 ms** (incl. in `draft_ms`) |
| **Drafting GPU Sum** (Loom: `dfl_prop_s1` or `mtp_prop_m1`; Gungnir: 307 MTP steps) | **259.43 ms** (1.866/p) | ~250 ms (~1.80/p) | **258.65 ms** (1.772/p) | **324.03 ms** (2.146/p) | **~324.0 ms** (incl. in `draft_ms`) |
| **Drafter Warm + PLE Begin** (Loom: `hybrid_warm` + `ple_begin`; Gungnir: `kv_fill_graph` included above) | **47.65 ms** (0.343/p) | ~46 ms (~0.33/p) | **46.33 ms** (0.317/p) | (in above 324.03 ms) | (in above `draft_ms`) |
| **Total GPU Dispatch Sum (Decode)** | **3,111.65 ms** | **~2,936.5 ms** | **3,210.96 ms** | **4,396.01 ms** | **~4,265.7 ms** |
| **Intra-CB / Intra-Graph Dispatch Bubble** | **75.80 ms** (0.545/p) | ~45 ms (no IRPF ts) | **97.03 ms** (0.665/p) | **3,556.28 ms** (`rocprofv3`!) | (absorbed in `verify_ms`/`draft_ms`) |
| **Inter-CB / Host / PLE I/O Gaps:** | **73.52 ms** (0.529/p) | **~58–69 ms** | **167.86 ms** (1.150/p, cold PLE) | (in above) | **~8.8 ms** (7.2 ms sync + 1.6 ms `commit_submit_ms`) |
| ↳ *`ver_prefix → ver_suffix` (PLE I/O stall past L0)* | *44.73 ms (0.322/p)* | *~35 ms* | *137.41 ms (0.941/p)* | *0 (pre-warmed native)* | *0 warm native / +0–900 ms cold HTTP* |
| ↳ *`warm → next propose` (host spin + SSE + router)* | *22.44 ms (0.163/p)* | *~20 ms* | *23.66 ms (0.163/p)* | *—* | *~7.2 ms (Sync #1/#2)* |
| ↳ *other CB chains (`prop→ple→L0`, `suf→warm`)* | *6.35 ms (0.046/p)* | *~6 ms* | *6.79 ms (0.046/p)* | *—* | *1.60 ms (`commit_submit_ms`)* |
| **Decoded Wall Time (299 tok)** | **3,260.97 ms** (`3,255` HTTP) | **3,040–3,051 ms** | **3,475.85 ms** (3,050 unprof.) | **7,952.29 ms** | **4,274.52 ms** (native & warm HTTP) |
| **Resulting Decode tok/s** | **91.86 tok/s** | **98.00–98.36 tok/s** | **86.02** (98.0 unprof.) | **37.60 tok/s** | **69.95–69.97 tok/s** |
| **Prefill (TTFT) + HTTP Framing/Tokenize** | 72.08 ms pf + 1.4 ms | 72.0 ms pf + **4.5 ms** HTTP | 74.36 ms pf + 3.9 ms HTTP | 76.40 ms pf | 75.91 ms pf + **~0.6–4 ms** HTTP |
| **Full Request Wall Time** | **3,334 ms** | **3,114–3,124 ms** (`A3`/`ctrl13`) | **3,546.5 ms** (`3,127` unprof.) | **8,028.7 ms** | **4,350.4–4,355 ms** |

*Unprofiled Loom verification:* `A3-auto-2` measured `3,114.3 ms` HTTP total vs `3,109.9 ms` server `model_duration` (**4.4 ms** HTTP/tokenize overhead), minus `72 ms` TTFT = **3,038 ms** decode (`98.4 tok/s`). `ctrl13-full.log` rep 2/3 streaming measured `98.04 / 98.00 tok/s` (`3,050–3,051 ms` decode).

### 4.2 2K Decode (4 prompts × 256 output tokens = 1,020 decoded tokens)

| Accounting Component | Loom `auto` (`ctrl13-full.2k` & `isolated.2k`) | Gungnir P13 `mtp` (`q4-none-2k.log` rep 2 / rep 3) | Delta / Explanation |
|---|---|---|---|
| **Decode passes (4 samples)** | **423** (`122, 112, 114, 75`) | **~460–490** (sample 3 capped at MTP depth ≤3) | Loom saves ~40–65 passes, led by sample 3 Markdown ToC (**75 passes, 3.40 tok/pass, 134.3 tok/s** vs Gungnir **94.1 tok/s**) |
| **Mean decode wall / pass (unprofiled)** | **22.44 ms/pass** (`20.99 / 22.18 / 22.37 / 25.32 ms` on samples 0–3) | **~28.5–30.5 ms/pass** (`3,608 / 3,479 / 3,759 / 2,711 ms` in rep 3) | **~6.5–7.5 ms/pass** target + draft + commit gap |
| **Sparse QSA penalty (>2,051 tok)** | Minor (~0.1–0.2 ms/pass; `qsa` already fused in Loom) | **+1.57 ms/pass** (`26.42 → 27.99 ms` width-3 in `phase13-profile.md:139`, +50 dispatches/pass) | Gungnir crosses the `2,051`-token QSA threshold right at 2K decode |
| **PLE disk paging / cold stalls** | `455–464 MiB` total row reads (overlapped with L0); TTFT `0.57–0.71 s` | **`4,859.5 MiB` read, `23,832` major faults, `3.23 s` full PSI**; rep 1 collapses to **51.02 tok/s** (sample 2: 21.51 tok/s, TTFT 5.78 s!) | Synchronous mmap faults on shard-2 hurt Gungnir rep 1–2 severely |
| **HTTP overhead** | `115.8 ms` across 15 reqs (**7.7 ms/req**) | ~1–4 ms/req (warm) | Negligible once page cache is warm |
| **Median Decode tok/s** | **101.28–101.33 tok/s** | **69.12** (rep 2) / **71.98** (rep 3, warm) | **1.41–1.47× Loom lead** |

### 4.3 32K Decode (128 output tokens, 127 decoded tokens — Pure MTP Control on Both Engines)

At `kv_pos >= 8192`, `hybrid_router.loom` routes Loom to **pure MTP**, providing a clean apples-to-apples non-DFlash2 comparison:
- **Loom (`ctrl13-long.32k` / `isolated.32k`):** `65` decode passes (`62/114 = 54.39%` accepted, `1.954 tok/pass`), `92.11–92.20 tok/s` → **`1,378 ms` decode wall = `21.20 ms/pass`** (`~18.7 ms` target verify + `~1.8 ms` Q4_0 compact MTP draft + `~0.3 ms` warm + `~0.4 ms` gaps).
- **Gungnir (`q4-none-32k.log`):** `70.20–70.28 tok/s` warm (`58.55` rep 1 cold with `84,601` major faults / `8.71 GB` read) → **`1,809 ms` decode wall = `~28.3 ms/pass`** (~64 passes × (`~25.5 ms` sparse target verify + `~2.5 ms` MTP draft/rollback + `~0.3 ms` sync/PLE)).
- **Takeaway:** Even with **identical MTP-only speculation and nearly identical pass counts (~65 vs ~64)**, Loom beats Gungnir by **7.1 ms/pass (+31%)** purely on target verify + Q4_0 compact MTP + deferred GDN commit.

### 4.4 C4 Steady-State (4 Concurrent Streams × 400 Output Tokens)

Steady-state overlap window (`concurrent::overlap` in `bench/gungnir_concurrent.cpp:508`, measuring the interval where all 4 streams are simultaneously generating):

| Accounting Stage (Per Steady-State Epoch, 4 Active Streams) | Loom C4 `auto` Profiled (`fine-c4.irpf`, 196 M16 ep) | Loom C4 `auto` Unprofiled (`ctrl13-c4`, ~196 ep) | Gungnir P13 Native Width-8 (`width-B1.json`, 0 faults) | Gungnir P13 HTTP C4 (`repeat-B3/B4`, ~243 ep) |
|---|---:|---:|---:|---:|
| **Capacity / Live rows per epoch** | 16 cap (~11.7 live via EVICT) | 16 cap (~11.7 live) | 8 (4×2 fixed) | 8 (4×2 `multi_cap=1`) |
| **Tokens committed per epoch (4 streams)** | **7.78 tok/ep** (`1,524.9 / 196`) | **7.60–7.78 tok/ep** | **6.96 tok/ep** (`167 / 24`, early essay) | **6.45–6.58 tok/ep** (`1,565 / 243`) |
| **Target verify GPU sum (body + head):** | **32.39 ms** (`0.90` L0 + `31.49` L1..39) | **~30.4 ms** | **~38.5–39.5 ms** (early prompt; P12 was 40.21) | **~43.0–43.5 ms** (full 400-tok essay; P12 was 43.80) |
| ↳ *Routed MoE (40 layers)* | *15.93 ms* | *~15.0 ms* | *~17.8 ms* | *~20.8 ms* |
| ↳ *Dense Q8 (incl. GDN input)* | *7.64 ms* | *~7.2 ms* | *~7.4 ms* | *~7.7 ms* |
| ↳ *Hyperconnections* | *2.87 ms* | *~2.7 ms* | *~4.0 ms* | *~4.1 ms* |
| ↳ *Target LM head (`Q6_K` WMMA, unscreened in both)* | *1.93 ms* | *~1.85 ms* | *~3.2 ms* | *~3.25 ms* |
| ↳ *GDN forward* | *1.84 ms* | *~1.75 ms* | *~2.5 ms* | *~2.63 ms* |
| ↳ *QSA + Shared + Route + PLE/misc* | *2.18 ms* | *~1.9 ms* | *~4.1 ms* | *~4.7 ms* |
| **Accept + State Commit / Rollback GPU:** | **0.201 ms** (`0.006` acc + **`0.168` `gdn_commit_fused_5l`** + `0.027` PLE/QSA) | **~0.19 ms** | **~0.75 ms** (`restore_snapshot` × ~1.44 rejected streams) | **~0.75 ms** (`restore_snapshot` × ~1.44 rejected streams) |
| **Drafting + Warm GPU (all 4 streams):** | **2.944 ms** (`2.523` `dfl_prop_ms` + `0.405` `warm` + `0.016` `ple_begin`) | **~2.75 ms** | **~2.2–2.5 ms** (`draft_spans` 4×1 + `kv_fill`) | **~2.4–2.6 ms** (`draft_spans` 4×1 + `kv_fill`) |
| **Subtotal: GPU Dispatch Sum / Epoch** | **35.81 ms** (96.1%) | **~33.34 ms** | **~41.8 ms** | **~46.4 ms** |
| **Intra-CB / Intra-Graph Bubble** | **0.842 ms** (0.74 µs/ds × 1,141 ds) | **~0.55 ms** | **~0.4 ms** | **~0.6 ms** (ungraphed `draft_spans` + graph) |
| **Inter-CB / Host Spin / Sync / PLE Paging:** | **0.599 ms** (`0.30` PLE past L0 + `0.25` host spin + `0.05` CB chains) | **~0.55–0.85 ms** | **~0.0–0.2 ms** (0 major faults, 0 reads) | **~3.1–4.5 ms** (**102K–107K major faults**, `1.14–1.63 GB` PLE reads + **3× `hipStreamSynchronize`** + SSE lock/wake) |
| **Total Wall Time / Steady Epoch** | **37.25 ms** (`7,301.6 ms / 196`) | **34.74 ms** (`6,808.8 ms / ~196`) | **42.20 ms** (`width-B1.json`) | **50.1–51.5 ms** (`12,121 ms / ~242`) |
| **Steady-State Aggregate Throughput** | **208.24 tok/s** (`7,322.7 ms` HTTP window) | **218.77 tok/s** (`ctrl13-c4`) | **164.72 tok/s** (warm native fixed) | **127.43–130.11 tok/s** (HTTP C4) |

*Note on Loom C4 HTTP vs IRPF reconciliation:* `fine-c4.log` rep 1 measured `window_s = 7,322.74 ms` for `1,524.86` steady tokens (`208.24 tok/s`), matching the exact `7,301.55 ms` device-tick span of the first 196 M16 epochs in `fine-c4.irpf` to within `21.2 ms` (`0.29%`). Across all 25 requests in `ctrl13-c4`, Loom's server `model_duration` (`46.03 s` across 1,296 epochs = `35.52 ms/epoch` including prefills) matches HTTP client wall time (`46.16 s` start-to-end) to within `~130 ms` across 6 full C4 waves!

---

## 5. Actionable Priority Ranking (Independent of Target Routed WMMA)

While target routed MoE (`−2.8 ms/pass` short, `−5.0 ms/pass` C4) remains the largest single kernel gap, this audit identifies **five high-leverage, orthogonal wins** in speculation, commit, drafting, and runtime overlap:

1. **Deferred GDN Capture + 5-Layer Fused Commit + 8-Slot Lazy Fold Ring (`gdn_fold_defer` / `gdn_lazy_fold`):**
   - Eliminates `62.91 MB/prefix` snapshot writes during verify and `523.6 µs/stream` `restore_snapshot` rollbacks.
   - **Expected savings:** **~0.35 ms/pass** short (`+1.5%`), **~1.4 ms/pass** C4 width-8 (`+3.0%`), and removes the `755 MB` snapshot wall that blocks widening C4 to 12–16 rows.
2. **Async PLE Staging Overlapped with Layer 0 + Eliminate Synchronous Page Faults in `BatchScheduler`:**
   - Recovers the **~3.1–4.5 ms/cycle** paging/sync gap separating Gungnir's HTTP C4 (`129 tok/s`) from its own warm native width-8 (`165 tok/s`), and eliminates the `5.8 s` (2K) / `18.6 s` (32K) first-use stalls.
3. **Load-Time Compact Q4_0 MTP Draft Head (75.8 MB) + Confidence Early-Stop (`p >= 0.85`) + Graphed `draft_spans`:**
   - Cuts MTP draft head from `0.483 ms/step` (110.1 MB Q6_K) to `~0.35 ms/step` (75.8 MB Q4_0), trims wasted low-confidence draft steps, and removes ungraphed host launch overhead + Sync #3 in C4 (**~1.0–1.5 ms/cycle** in C4, **~0.5 ms/cycle** single-stream).
4. **Userspace Spin Wait + Async Commit Overlap in `BatchScheduler` (Cut 3× → 1–2× Syncs):**
   - Replacing Sync #3 (`qwen4_engine.hip:3437`) with async commit/warm overlap (matching single-stream `generate_mtp`) and enabling HSA userspace spin (`completion_spin_ns` equivalent) cuts inter-pass bubbles.
5. **Conditional (After Cheaper 16-Row Verify): Q2S 2-Bit Sketch Head + EVICT `gsurv10` for DFlash2:**
   - Do **not** widen C4 to 16 rows or re-enable blind depth-7 DFlash2 until 16-row target verify approaches `~35 ms` and EVICT / confidence pruning prevents verifying low-probability tail drafts. Once verify scales, a 56.8 MiB Q2S sketch (`0.36–0.47 ms` head vs `3.0 ms`) + graphed WMMA backbone (`1.5 ms`) + EVICT makes DFlash2 strictly net-positive on prose (`−12` passes) and transformative on structured 2K/C4 workloads.
