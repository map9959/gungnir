# GUNG-362: packed routed gate/up

`51d1cd9` vs `d9c0c92`, gfx1151, Clang 22 Release, Qwen4-35B-A3B UD-Q4_K_XL.
Phase 14 width-eight rocprof traces averaged 268/274 µs per Q4_K/Q5_K
gate/up dispatch. Stage each packed consumer's Q8 words, scale and integer
sum once for 32 rows and both projections. Preserve lane ownership, FP32
accumulation, wave reduction and Q8 hidden quantization. No FP16 path.
Code object: 92/99 VGPRs, zero scratch, 16,896 B LDS (three blocks per
64 KiB by LDS alone). Solo AR and down projection are unchanged.

`qwen4-kernels` passed, including packed vs union bytes and scales at
fanouts 1–4 for both formats. Frozen M4 essay 300/300, zero KLD and
max error. Wide MTP passed 16 rows and three rejected spans (AR KLD 0).
Corrected replay matched every baseline trace line:

| Workload | Forced /704 | Mean KL | p95 KL |
|---|---:|---:|---:|
| story | 690 | .00456739 | .02481841 |
| source | 700 | .00163240 | .00644804 |
| ledger | 700 | .00549351 | .01593480 |

## Initial screen (`263b0d8`)

`gungnir-verify-width MODEL 16`, ABBA under `--bench`, four warm samples
per arm, ms/cycle median [min–max]. Identical commit counts per step;
zero warm major faults and storage reads.

| Width | Baseline | Staged | Δ |
|---:|---:|---:|---:|
| 1 | 17.771 [17.770–17.773] | 17.774 [17.772–17.785] | +0.02% |
| 2 | 21.864 [21.851–21.869] | 22.321 [22.315–22.327] | +2.09% |
| 3 | 25.170 [25.147–25.192] | 25.363 [25.360–25.377] | +0.77% |
| 4 | 28.855 [28.786–28.928] | 28.689 [28.656–28.772] | −0.57% |
| 8 | 36.217 [36.211–36.231] | 34.693 [34.679–34.718] | −4.21% |
| 12 | 45.808 [45.593–45.908] | 42.733 [42.698–42.754] | −6.71% |
| 16 | 54.782 [54.668–54.900] | 50.258 [50.165–50.368] | −8.26% |

Widths two and three regressed with staging at all grouped widths.

## Wide dispatch (`51d1cd9`)

Use separate staged Q4_K/Q5_K instantiations at eight or more grouped
rows. The narrow kernels retain 512 B LDS; `llvm-objdump` instruction
encodings matched Phase 14 for both formats after stripping symbol
annotations. Both variants have zero scratch. All correctness gates above
passed again, including byte-identical per-step FP32 replay logs.

Paired ABBA under `--bench`. Printing press essay (M4 depth 3, 65,536
draft vocabulary, one warmup, three reps per leg): leg medians 78.196,
78.207 → 78.273, 78.246 tok/s; ranges 78.153–78.257 → 78.222–78.287.
Every leg produced 300 tokens in 149 cycles with 150/301 drafts accepted.

`gungnir-verify-width`, warm ms/cycle, four samples per arm. Commit counts
matched at every step, with zero warm major faults or storage reads.

| Width | 16 cycles A → B median | 96 cycles A median [range] | 96 cycles B median [range] | 96 Δ |
|---:|---:|---:|---:|---:|
| 1 | 17.774 → 17.752 | 17.813 [17.798–17.829] | 17.781 [17.780–17.782] | −0.18% |
| 2 | 21.865 → 21.846 | 22.063 [22.048–22.078] | 22.055 [22.027–22.067] | −0.04% |
| 3 | 25.164 → 25.143 | 25.626 [25.592–25.658] | 25.599 [25.561–25.651] | −0.11% |
| 4 | 28.809 → 28.854 | 29.131 [29.067–29.162] | 29.118 [28.994–29.145] | −0.05% |
| 8 | 36.222 → 34.651 | 38.188 [38.064–38.189] | 37.368 [37.359–37.372] | −2.15% |
| 12 | 45.781 → 42.714 | 48.101 [47.878–48.122] | 45.754 [45.747–45.784] | −4.88% |
| 16 | 54.726 → 50.255 | 57.377 [57.198–57.414] | 53.373 [53.299–53.457] | −6.98% |

Keep the wide dispatch. Width four's 0.16% short-run increase had overlapping
ranges and did not recur at 96 cycles. No sustained narrow regression.
