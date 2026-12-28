# Matched Qwen4 comparisons with Loom

## Short prefill, adaptive draft filter and MTP updates (`0325986`)

Compare `0325986` with Loom 0.3.0 on the same gfx1151 using the
original Q4_K_XL weights, FP16 KV, automatic drafting, greedy
generation, thinking off and no prefix caching. Gungnir used ROCm
Clang 22 Release and the original Q8_0 DFlash2 drafter. Loom used
`vision-mtp-32k` with a 29,184 MiB budget. The cold chunk merge and
[stop trimming](qwen4-proposals.md#stop-proposals-on-natural-answers)
came later and are absent from this comparison.

Gungnir passed 43/43 CTests, prefix replay, paired prefill bounds
with and without MTP, and 716/716 frozen tokens with zero top-k KL
and maximum logit error. All 52 short and packed-boundary logit
rows were finite and matched, as did the 832 continuation IDs.

### Complete answers

Run the [frozen 200 prompts](phase41.md#natural-answers-gung-563)
over non-streaming HTTP, with 8,192 context in Gungnir. Start a fresh
server for each leg, in Loom, Gungnir, Gungnir, Loom order. All 800
responses returned HTTP 200 and reproduced the respective frozen
content, natural stop and usage. Each leg used 87,513 input tokens.
Gungnir generated 8,282 tokens and Loom 8,850. The original grades
still apply (158 vs 151, one-sided 95% upper deficit bound 2.60
percentage points). The rerun adds no independent quality samples.

| Summed client seconds | n | L1 | G1 | G2 | L2 | Mean G / L | G faster by mean / in both pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full panel | 200 | 103.284 | 103.229 | 101.819 | 102.759 | 102.524 / 103.021 | 64 / 58 |
| Identical answers | 138 | 47.379 | 50.368 | 50.252 | 47.373 | 50.310 / 47.376 | 33 / 28 |
| Different answers | 62 | 55.905 | 52.861 | 51.567 | 55.386 | 52.214 / 55.645 | 31 / 30 |
| Retrieval (within identical) | 20 | 23.181 | 25.003 | 25.020 | 23.204 | 25.011 / 23.192 | 0 / 0 |

Gungnir took **0.48% less time overall**. The first pair differed
by only 55 ms across 200 answers. Both Gungnir legs took 2,456
passes, but verification time fell from 54.36 to 52.95 s, accounting
for nearly all of the 1.41 s variation. Loom finished first on
129 prompts in both pairs. On identical answers, both engines
produced 2,872 tokens per run and Gungnir took **6.19% longer**.
Retrieval accounts for 1.82 s of that 2.93 s deficit. Keep measuring
the full panel separately from this short-answer subset.

### Fixed work

Repeat the [fixed-work protocol](phase43.md#fresh-comparison-with-loom-030)
in Gungnir, Loom, Loom, Gungnir order. Gungnir used 4,096 context.
All 224 measured requests passed, with the same prompt lengths,
512 output tokens each and 511 passes plus accepted drafts per
request. Both Gungnir runs matched the earlier Gungnir content
deltas and reported zero major decode faults. The two engines can
produce different continuations. Peak device-wide VRAM plus GTT
sampled during Loom was 29.33 GiB (29.15 GiB on natural answers).

Divide total tokens after the first by summed HTTP decode seconds.
Pass and proposal counts sum both legs per engine. The last column
includes drafting, verification, commit and delivery.

| Work | G1 tok/s | L1 | L2 | G2 | Pooled G / L | Passes G / L | Proposals G / L | ms/pass G / L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 50 | 106.69 | 105.56 | 107.09 | 108.15 | 107.41 / 106.32 | 20,129 / 21,410 | 51,378 / 51,134 | 23.63 / 22.45 |
| Original code | 126.68 | 133.63 | 135.63 | 128.41 | 127.54 / 134.63 | 1,600 / 1,636 | 5,314 / 4,796 | 25.04 / 23.20 |
| Original tables | 187.82 | 203.05 | 203.88 | 188.65 | 188.23 / 203.46 | 944 / 914 | 5,040 / 4,958 | 28.76 / 27.48 |
| Additional code | 143.43 | 147.86 | 148.98 | 145.46 | 144.44 / 148.42 | 788 / 826 | 3,356 / 3,286 | 26.94 / 25.01 |
| Additional tables | 222.39 | 229.68 | 230.05 | 224.91 | 223.64 / 229.87 | 444 / 454 | 2,880 / 2,900 | 30.88 / 29.38 |
| All 56 | 111.32 | 110.45 | 111.98 | 112.84 | 112.07 / 111.21 | 21,361 / 22,690 | 57,614 / 57,320 | 23.91 / 22.68 |

Gungnir won the same 28 of the original 50 in both pairs (+1.03%
pooled). Excluding five non-Latin prose requests gives 112.45 vs
112.71 tok/s. The 112 tok/s target applies to the original 50;
at unchanged yield it requires saving 0.97 ms per pass. Both engines
ran faster in their second legs. Use isolated paired trials to
attribute individual changes.

Code trailed by 5.26% despite 36 fewer passes. Tables trailed by
7.48% with 30 more passes. Gungnir won one of five code requests
and none of five tables in both pairs. Mean Gungnir draft / verify
intervals were 3.14 / 21.80 ms on code and 3.48 / 25.15 ms on tables.
Parity at current yield needs 1.32 and 2.15 ms less per pass,
respectively. Both tasks remain open.
