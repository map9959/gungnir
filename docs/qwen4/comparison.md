# Matched Qwen4 comparisons with Loom

## Short prefill, adaptive draft filter and MTP updates (`0325986`)

Compare `0325986` with Loom 0.3.0 on the same gfx1151 using the
original Q4_K_XL weights, FP16 KV, automatic drafting, greedy
generation, thinking off and no prefix caching. Gungnir used ROCm
Clang 22 Release and the original Q8_0 DFlash2 drafter. Loom used
`vision-mtp-32k` with a 29,184 MiB budget. The cold chunk merge and
[stop trimming](proposals.md#stop-proposals-on-natural-answers)
came later and are absent from this comparison.

Gungnir passed 43/43 CTests, prefix replay, paired prefill bounds
with and without MTP, and 716/716 frozen tokens with zero top-k KL
and maximum logit error. All 52 short and packed-boundary logit
rows were finite and matched, as did the 832 continuation IDs.

### Complete answers

Run the [frozen 200 prompts](../history/34-43-serving/phase41.md#natural-answers-gung-563)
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

Repeat the [fixed-work protocol](../history/34-43-serving/phase43.md#fresh-comparison-with-loom-030)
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

### Where the fixed-work gaps come from

For each prompt, pool the two runs of each engine. Let `p` be its
mean number of passes per run and `c` its pooled milliseconds per
pass. The time difference equals the pass-count difference times
the average of the two costs, plus the cost difference times the
average of the two counts. This splits the interaction equally.
Positive values below mean Gungnir took longer. Costs include
drafting and HTTP delivery. The two engines may generate different
text and verify different numbers of rows on a pass.

| Original prompt (`0325986`) | Passes G / L | Count effect, ms | Cost effect, ms | Total gap, ms |
|---|---:|---:|---:|---:|
| Rust CSV parser | 140 / 204 | −1,556 | +829 | −727 |
| Python priority queue | 189 / 200 | −249 | +441 | +192 |
| C++ interval tree | 195 / 153 | +984 | −163 | +820 |
| Go merge | 151 / 145 | +151 | +215 | +365 |
| TypeScript forest | 125 / 116 | +241 | +164 | +404 |
| **Code** | **800 / 818** | **−430** | **+1,484** | **+1,055** |
| Unit conversion | 88 / 90 | −57 | +209 | +152 |
| Squares and cubes | 77 / 78 | −30 | +119 | +89 |
| Amortization | 88 / 86 | +56 | +140 | +196 |
| Fibonacci | 120 / 113 | +187 | +170 | +357 |
| Dates | 99 / 90 | +254 | −32 | +222 |
| **Tables** | **472 / 457** | **+410** | **+606** | **+1,016** |

Sum the unrounded contributions per prompt. The parser alone
accounts for more passes saved than the net advantage on code.
On tables, Fibonacci and dates account for 16 extra passes between
them. The [predictor handoff test](proposals.md#measured-cost-of-switching-predictors-after-48-blocks)
shows why a lower pass count can still leave elapsed time unchanged.

## Cold chunk merge and natural stops (`73fea66`)

Repeat the [complete-answer comparison](#complete-answers) with
the [cold merge](latency.md) and [shorter stop verification](proposals.md#stop-proposals-on-natural-answers).
This build predates the medium router and HC grids, longer packed
reader, batched encoder, prompt screen and early streaming callback.
It passed 43/43 CTests, prefix replay, both prefill bounds checks,
716 frozen tokens with zero top-k KL and maximum error, and the
52 logit rows and 832 continuation IDs.

All 800 HTTP requests returned 200 and reproduced the respective
frozen content, natural stop and usage. Input and output totals
were unchanged. The same quality grades apply. Peak sampled VRAM
plus GTT during Loom was 29.15 GiB.

| Summed client seconds | n | L1 | G1 | G2 | L2 | Mean G / L | G faster by mean / in both pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full panel | 200 | 101.878 | 101.503 | 100.109 | 101.459 | 100.806 / 101.669 | 101 / 96 |
| Identical answers | 138 | 46.941 | 48.837 | 48.835 | 46.904 | 48.836 / 46.923 | 65 / 63 |
| Different answers | 62 | 54.937 | 52.666 | 51.274 | 54.555 | 51.970 / 54.746 | 36 / 33 |
| Retrieval (within identical) | 20 | 23.178 | 24.327 | 24.342 | 23.176 | 24.335 / 23.177 | 0 / 0 |

Gungnir finished the panel **0.85% sooner** and took **4.08% longer**
on identical answers. Loom won 97 prompts in both pairs, including all
20 retrieval prompts. Each Gungnir leg took 2,456 passes with 8,089
proposals. Prefill took 39.62 s in each. Verification fell from
53.20 to 51.84 s, accounting for most of the 1.39 s difference.
Decode storage reads fell from 129 MB to zero. Neither leg recorded
a major decode fault.

| Category | n | Mean summed seconds G / L | G faster by mean |
|---|---:|---:|---:|
| Code | 30 | 16.22 / 15.94 | 6 |
| Repair | 20 | 11.93 / 13.47 | 4 |
| Math | 25 | 4.59 / 5.79 | 23 |
| Logic | 20 | 2.33 / 2.18 | 18 |
| Structured | 25 | 3.66 / 3.54 | 13 |
| Multilingual | 25 | 2.43 / 2.72 | 25 |
| Retrieval | 20 | 24.33 / 23.18 | 0 |
| Conversation | 15 | 2.06 / 1.88 | 1 |
| Writing | 20 | 33.27 / 32.98 | 11 |

## Combined draft network changes (`187e2b8`)

Repeat the [fixed-work comparison](#fixed-work) after early callback
delivery and [both draft optimizations](proposals.md#combined-draft-network-comparison).
This build predates sparse MTP deferral and PLE overlap. It passed
43/43 CTests, both prefix replays and six paired prefill bounds.
All 716 oracle tokens matched with zero top-k KL and maximum error.
All 73 finite logit rows and 1,168 continuation IDs matched.

All 224 measured requests passed. Prompt lengths matched, and each
response had 512 tokens with 511 passes plus accepted proposals.
Gungnir reproduced its frozen continuations in both legs. Each leg
used 3,489 input and 28,672 output tokens. Gungnir reported 24.88 GiB
allocated at startup. Peak sampled VRAM plus GTT during Loom was
28.82 GiB. Gungnir recorded no major decode faults, with 799 and
112 MB of decode storage reads. These included 5.59 MB on code and
7.88 MB on tables across both legs.

| Work | G1 tok/s | L1 | L2 | G2 | Pooled G / L | Passes G / L | Proposals G / L | ms/pass G / L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 50 | 107.94 | 105.75 | 106.89 | 109.04 | 108.48 / 106.31 | 20,123 / 21,410 | 51,415 / 51,134 | 23.41 / 22.45 |
| Original code | 130.48 | 134.02 | 134.90 | 129.81 | 130.14 / 134.46 | 1,602 / 1,636 | 5,316 / 4,796 | 24.51 / 23.23 |
| Original tables | 191.93 | 203.08 | 203.97 | 191.09 | 191.51 / 203.53 | 944 / 914 | 5,040 / 4,958 | 28.27 / 27.47 |
| Structured records | 160.40 | 163.99 | 165.41 | 160.87 | 160.64 / 164.70 | 1,222 / 1,196 | 4,946 / 5,674 | 26.03 / 25.94 |
| Additional code | 148.16 | 148.00 | 148.27 | 147.46 | 147.81 / 148.14 | 788 / 826 | 3,356 / 3,286 | 26.32 / 25.06 |
| Additional tables | 226.63 | 230.22 | 230.09 | 227.60 | 227.11 / 230.16 | 444 / 454 | 2,880 / 2,900 | 30.41 / 29.34 |
| Additional six | 179.18 | 180.18 | 180.33 | 178.97 | 179.07 / 180.26 | 1,232 / 1,280 | 6,236 / 6,186 | 27.79 / 26.58 |
| All 56 | 112.74 | 110.64 | 111.76 | 113.80 | 113.27 / 111.20 | 21,355 / 22,690 | 57,651 / 57,320 | 23.66 / 22.68 |

Gungnir led by **2.04% on the original 50**, winning 28 prompts
in both pairs. Excluding five non-Latin prose prompts gives 113.45
vs 112.71 tok/s. The full original set needs another 0.74 ms/pass
at this yield to reach 112 tok/s.

Code trailed by 3.21% and tables by 5.90%, winning one and zero
of five prompts twice. The additional code and tables trailed by
0.22% and 1.32%. Apply the [same decomposition](#where-the-fixed-work-gaps-come-from)
to the original groups. Draft and verify times come from Gungnir
server counters; gap estimates use client decode times.

| Group | Draft / verify ms per pass | Count effect, ms | Cost effect, ms | Gap, ms | Saving needed per pass, ms |
|---|---:|---:|---:|---:|---:|
| Code | 2.95 / 21.46 | −394 | +1,024 | +630 | 0.79 |
| Tables | 3.18 / 24.96 | +406 | +381 | +787 | 1.67 |

The interval tree still took 195 vs 153 passes (+751 ms overall).
Fibonacci and dates accounted for 16 extra table passes and 443 ms
combined. The two Gungnir runs took the same number of passes on
each code and table prompt. The priority queue used 495 vs 493
proposals in 190 passes.

### Interrupted natural-answer run at `187e2b8`

**Exclude the timings.** In L/G/G/L order, the first three legs
returned 600 HTTP 200 responses matching frozen content, natural
stops and usage. Each used 87,513 input tokens. Loom generated
8,850 output tokens and Gungnir generated 8,282 per leg. The two
Gungnir legs repeated all per-request counts: 2,456 passes, 8,089
proposals and 5,699 acceptances each. No major faults.

The last Loom warmup returned an empty reply (`curl` 52) before
any measured request. Registration was ready, admission open
and compilation reported zero errors. Peak sampled VRAM plus GTT
was 28.68 GiB in this leg, below the 32 billion byte cutoff.
The only server log entry reported readiness. The cause remains
unknown.

### Complete answers at `187e2b8`

Repeat all four legs in L/G/G/L order with the same settings and
additional diagnostics on warmup failure. Both Loom warmups succeeded.
All 156 source, test, benchmark and build configuration files matched
`187e2b8`. Gungnir allocated 25.33 GiB at startup. Peak sampled VRAM
plus GTT during Loom was 29.15 GiB.

All 800 non-streaming HTTP replies returned 200 and matched the
respective frozen content, natural stops and token counts. Each leg
used 87,513 input tokens. Gungnir generated 8,282 tokens and Loom
8,850. The [original quality grades](../history/34-43-serving/phase41.md#natural-answers-gung-563)
still apply. Both Gungnir legs matched the interrupted run's counts
on every request, including 2,456 passes, 8,089 proposals and
5,699 acceptances per panel.

| Summed client seconds | n | L1 | G1 | G2 | L2 | Mean G / L | G faster by mean / in both pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full panel | 200 | 102.480 | 100.061 | 99.001 | 102.575 | 99.531 / 102.527 | 115 / 108 |
| Identical answers | 138 | 47.240 | 47.931 | 47.976 | 47.433 | 47.954 / 47.336 | 77 / 73 |
| Different answers | 62 | 55.240 | 52.130 | 51.025 | 55.142 | 51.578 / 55.191 | 38 / 35 |
| Retrieval (within identical) | 20 | 23.286 | 23.970 | 23.995 | 23.294 | 23.982 / 23.290 | 1 / 1 |
| Other identical answers | 118 | 23.954 | 23.961 | 23.981 | 24.139 | 23.971 / 24.047 | 76 / 72 |

Gungnir finished the full panel **2.92% sooner** with 568 fewer
output tokens. On identical answers both engines used 83,408 inputs
and 2,872 outputs. Gungnir took **1.30% longer** there, losing both
pairs. Retrieval alone cost an extra 693 ms on average, more than
the 617 ms deficit. This build predates the [three retrieval
changes](../PLAN.md#retrieval-verification-and-scheduling-changes).

Gungnir recorded no major faults. G1 read 0.51 MB in prefill and
153.88 MB in decode; G2 read nothing. Verification took 53.24 and
52.16 seconds respectively. Excluding requests with over 1 MB
combined reads in either Gungnir leg leaves 174 prompts at 58.426
vs 59.770 seconds, with Gungnir ahead in both pairs. All 138
identical answers remain in that subset. The original interrupted
comparison stays excluded.

## Dense verification overlap (`0738177`)

Repeat the [fixed-work comparison](#fixed-work) in G/L/L/G order
after the three retrieval changes and [overlap of layer zero with
PLE reads](proposals.md#overlap-solo-verification-with-ple-reads).
All 156 source, test, benchmark and build configuration files matched
`0738177`. The [integration checks](proposals.md#integration-through-0738177)
passed. All 224 timed HTTP requests had matching prompt lengths,
512 outputs and 511 passes plus accepted proposals. Both Gungnir
legs reproduced all 56 frozen continuations. Each leg used 3,489
input and 28,672 output tokens.

| Work | G1 tok/s | L1 | L2 | G2 | Pooled G / L | Change vs Loom | G faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 50 | 108.908 | 105.428 | 106.632 | 110.422 | 109.660 / 106.026 | +3.43% | 30/50 |
| Original code | 129.529 | 133.531 | 134.745 | 131.019 | 130.270 / 134.135 | −2.88% | 1/5 |
| Original tables | 192.140 | 203.188 | 202.361 | 192.324 | 192.232 / 202.774 | −5.20% | 0/5 |
| Structured records | 160.920 | 164.208 | 164.408 | 165.119 | 162.993 / 164.308 | −0.80% | 3/5 |
| Additional code | 147.685 | 147.680 | 148.474 | 148.964 | 148.322 / 148.076 | +0.17% | 1/3 |
| Additional tables | 226.573 | 229.547 | 228.771 | 227.696 | 227.133 / 229.158 | −0.88% | 1/3 |
| Additional six | 178.815 | 179.730 | 180.077 | 180.101 | 179.456 / 179.903 | −0.25% | 2/6 |
| All 56 | 113.669 | 110.314 | 111.504 | 115.198 | 114.428 / 110.906 | +3.18% | 32/56 |

**Both original-50 pairs beat Loom; neither reached 112 tok/s.**
Gungnir used 20,092 passes against 21,410. At the same yield,
reaching 112 requires saving 0.485 ms per pass. Excluding five
non-Latin prose prompts gives 114.68 vs 112.40 tok/s. Pooling
original and additional prompts by category gives 136.50 vs
139.04 on code and 203.99 vs 211.92 on tables.

Gungnir allocated 24.88 GiB at startup. Loom's peak sampled VRAM
plus GTT was 29.33 GiB. Neither Gungnir leg had major decode
faults. Decode storage reads differed (1,468 vs 99 MB), including
126.28 vs 7.24 MB on code and 22.90 vs 8.68 MB on tables. The
YAML request alone accounted for 27 of the 28 fewer passes in G2
(199→172). The fixed panel measures the integrated build against
Loom. Use the isolated paired trial for the contribution of PLE
overlap.

Apply the [per-prompt decomposition](#where-the-fixed-work-gaps-come-from)
to the two original groups. Counts sum both legs. Time effects are
per five-prompt run; draft and verify intervals use server counters.

| Group | Passes G / L | Proposals G / L | G draft / verify ms per pass | Count effect, ms | Cost effect, ms | Gap, ms | Saving needed per pass, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 1,602 / 1,636 | 5,318 / 4,796 | 2.95 / 21.41 | −399 | +965 | +565 | 0.71 |
| Tables | 944 / 914 | 5,040 / 4,958 | 3.16 / 24.85 | +406 | +285 | +691 | 1.46 |

The interval tree cost 726 ms more at 195 vs 153 passes per run.
The Rust parser saved 849 ms at 140 vs 204. Fibonacci and dates
accounted for 16 extra passes and 405 ms together. All ten prompts
repeated their respective pass counts in both engines. The priority
queue was the only one to change Gungnir's proposal count (494→496).

## Complete answers at `bef330f`

Repeat the [interrupted natural panel](latency.md#interrupted-natural-panel)
in G/L/L/G order. Both Loom warmups succeeded. All 800 non-streaming
requests returned HTTP 200 and reproduced each engine's frozen text,
natural stop and usage. Each leg used 87,513 input tokens. The
[quality grades](../history/34-43-serving/phase41.md#natural-answers-gung-563) still apply.
Loom's peak sampled VRAM plus GTT was 29.33 GiB.

| Summed client seconds | n | G1 | L1 | L2 | G2 | Mean G / L | G faster by mean / in both pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full panel | 200 | 98.707 | 103.119 | 102.125 | 98.015 | 98.361 / 102.622 | 133 / 125 |
| Identical answers | 138 | 47.114 | 47.396 | 47.432 | 47.111 | 47.112 / 47.414 | 93 / 86 |
| Different answers | 62 | 51.594 | 55.723 | 54.694 | 50.904 | 51.249 / 55.208 | 40 / 39 |
| Retrieval (within identical) | 20 | 23.236 | 23.328 | 23.313 | 23.236 | 23.236 / 23.321 | 13 / 13 |

Gungnir finished the full panel **4.15% sooner** with 8,282 vs
8,850 output tokens. The 62 different answers accounted for 3.959
of the 4.261 seconds saved. On identical answers, both engines used
83,408 inputs and 2,872 outputs. Gungnir finished **0.64% sooner**,
saving 283 and 321 ms in the two pairs.

| Domain | Identical / total | Output tokens G / L | Mean seconds G / L | G faster by mean |
|---|---:|---:|---:|---:|
| C++ generation | 21 / 30 | 2,763 / 2,886 | 15.793 / 16.191 | 9 |
| C++ repair | 12 / 20 | 1,455 / 1,676 | 11.654 / 13.576 | 5 |
| Mathematics | 11 / 25 | 434 / 669 | 4.528 / 5.845 | 24 |
| Logic | 14 / 20 | 90 / 48 | 2.301 / 2.202 | 19 |
| Structured data | 23 / 25 | 278 / 268 | 3.587 / 3.580 | 16 |
| Multilingual | 25 / 25 | 78 / 78 | 2.393 / 2.753 | 25 |
| Retrieval | 20 / 20 | 140 / 140 | 23.236 / 23.321 | 13 |
| Conversation | 12 / 15 | 67 / 65 | 1.920 / 1.897 | 10 |
| Writing | 0 / 20 | 2,977 / 3,020 | 32.949 / 33.258 | 12 |

The 25 multilingual answers saved 359 ms. The other 113 identical
answers together cost about 57 ms more. C++ used 344 fewer output
tokens and won only 14 of 50 requests by mean. Keep the fixed-work
coding target separate.

Both Gungnir legs matched `187e2b8` per request, with 2,456 passes,
8,089 proposals and 5,699 accepted. Neither recorded major faults.
Decode reads differed (293.26 vs 23.27 MB) and verification took
52.587 vs 51.988 s. Excluding requests with over 1 MB of combined
prefill and decode reads in either Gungnir leg retained 159 answers.
Gungnir finished these in 50.616 vs 51.715 s (−2.12%), ahead in
both pairs. All 138 identical answers remained, with 5.02 and
0.32 MB read in total.
The [two-order streaming comparison](latency.md#reverse-order-streaming-at-bef330f)
measures a separate endpoint.

### Non-streaming completion in both orders

Repeat the comparison at `bef330f` in L/G/G/L order. All 800
responses reproduced each engine's frozen text, natural stop and
usage. Across both orders the same 138 answers matched between
engines, including 2,872 generated tokens per leg. Gungnir repeated
its per-request proposal counts. Reverse-order prefill recorded
zero storage reads; decode read 126,976 and zero bytes, with no
major faults. Loom's peak sampled VRAM plus GTT was 29.15 GiB.

| Order | Identical 138, mean seconds G / L | G time saved per pair, ms | Full 200, mean seconds G / L |
|---|---:|---:|---:|
| G/L/L/G | 47.112 / 47.414 | 283 / 321 | 98.361 / 102.622 |
| L/G/G/L | 47.100 / 47.197 | 136 / 59 | 97.847 / 101.660 |
| Both | 47.106 / 47.306 | 200 on average | 98.104 / 102.141 |

**Gungnir finished the identical panel faster in all four pairs**
(−0.42% pooled). It finished 90 of 138 requests faster by mean
and 83 faster every time. All 138 survived the storage check across
four Gungnir legs. The full panel improved 3.95%, with 568 fewer
generated tokens per leg. The 159 requests surviving the same
storage check took 50.588 vs 51.578 s (−1.92%).

The lead depends on the request mix. The 25 multilingual answers
saved 346 ms on average (2.392 vs 2.738 s), winning every comparison.
The other 113 identical answers together took 147 ms longer
(44.714 vs 44.567 s). The 33 identical C++ replies took 13.806 vs
13.404 s (+3.00%), with five faster by mean. Retrieval saved 52 ms
on average (23.239 vs 23.291 s), just 5 ms in the last pair. These
are repeat measurements of one frozen panel. Check newer integrated
builds separately.

## Fixed continuation capture at `cad2f6c`

The integrated [padded attention transpose](latency.md#retrieval-with-padding)
passed 43 CTests, both prefix replays, six paired multi-prefill
bounds and the scheduler checks. All 716 oracle tokens matched
with zero top-k KL and maximum error. The 73 finite logit rows and
1,168 continuation IDs matched. Each of three 196-cycle four-slot
runs reproduced all 1,315 IDs and 784 counts.

**Exclude the timing comparison.** The second Loom warmup in
G/L/L/G order returned `curl` 52 with an empty response. Status
before warmup showed ready, admission open and zero compilation
errors. The log contained only the ready event. Peak sampled
VRAM plus GTT in that leg was 28.66 GiB. The last sample came
5.93 s after the first above 2 GB VRAM. The cause remains unknown.
The completed Loom leg also recorded 1.046 GB of process reads
across the client run, including the client warmup. Gungnir had
zero timed decode reads or major faults.

### Same token count, different text

Keep the two completed legs for a diagnostic. Both produced
56 responses of 512 tokens, with 3,489 prompt tokens per leg.
Passes and accepted proposals summed to 511 on each request. Gungnir
matched all frozen content deltas. For each engine concatenate
the decoded JSON content strings before comparing: one stream
can group several tokens into an event. Count the common prefix
in Unicode code points, without normalizing whitespace.

Only **six of 56** continuations matched exactly: the order CSV,
triangle, squares and cubes, and all three additional tables.
None of the eight code continuations matched. These are single
observations per engine. Equality of visible text does not prove
equality of token IDs.

| Original prompt | Common prefix | Passes G / L |
|---|---:|---:|
| Rust parser | 304 | 140 / 204 |
| Priority queue | 20 | 189 / 200 |
| Interval tree | 58 | 195 / 153 |
| Event streams | 354 | 151 / 145 |
| Forest | 6 | 125 / 116 |
| Conversion | 189 | 88 / 90 |
| Squares and cubes | 680 (identical) | 77 / 78 |
| Amortization | 258 | 88 / 86 |
| Fibonacci | 3 | 120 / 113 |
| Dates | 0 | 99 / 90 |

For the dates request, Gungnir began with an introduction and
Loom opened a Markdown fence. Fibonacci diverged after “To ”.
These two requests account for 16 extra passes here, as in the
[earlier comparison](#dense-verification-overlap-0738177).
The captures establish different histories on this run only.
The throughput targets still apply to the entire fixed panel.
Repeat all four legs on the integrated build with diagnostics
on warmup failure.

### Fixed-work warmup failure at `15f2974`

The merged recent-ID build passed 43 CTests, both checkpoint
replays, six multi-prefill bounds, the oracle and continuation
checks, and scheduler and width-eight parity. The first 56 fixed
responses matched the reference deltas. All 10,578 passes plus
18,038 acceptances accounted for the 28,616 decode tokens. The
server recorded 4,751,360 bytes of decode reads and no major faults.

**Exclude this comparison.** The first Loom warmup returned no
answer. The post-failure status reproduced [the streaming warmup
error](latency.md#interrupted-streaming-comparison-at-1b1c573):
registration changed from ready to failed, code 8, “model residency
is waiting for capacity”. Both failures reported a peak retained
allocation of 29,504,909,312 bytes against the 30,601,641,984-byte
elastic pool limit. The peak sampled VRAM plus GTT here was
28.68 GiB. The samples do not establish which allocation failed.
Keep the budget and warmup unchanged for a fresh four-leg comparison.

## Reverse-order fixed work at `ee52fac`

The integrated build through shared packed FFN inputs passed 43 CTests,
both prefix replays, six multi-prefill bounds, oracle and continuation
checks, and scheduler cancellation and reuse. Three 196-cycle repetitions
matched all 1,315 commits and 784 counts. This comparison predates the
third-step confidence change. Both Loom warmups succeeded with the same
29,184 MiB budget. Run in L/G/G/L order after the unrelated trace
analysis stopped.

All 224 responses had 512 output tokens, with 3,489 prompt tokens and
28,616 timed decode tokens per leg. Gungnir matched every frozen content
delta. Both engines independently reproduced their own visible text,
passes, proposals and acceptances per request. Gungnir took 10,578
passes per leg with 28,897 proposals and 18,038 accepted.

| Decode tok/s | L1 | G1 | G2 | L2 | Pooled G / L | G faster both times |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 132.796 | 133.868 | 134.012 | 135.120 | 133.940 / 133.948 | 2/5 |
| Original tables | 202.945 | 193.316 | 193.480 | 203.528 | 193.398 / 203.236 | 0/5 |
| Original 50 | 105.005 | 111.227 | 111.487 | 107.114 | 111.357 / 106.049 | 33/50 |
| Additional code | 147.096 | 149.178 | 149.697 | 148.432 | 149.437 / 147.761 | 1/3 |
| Additional tables | 229.606 | 228.505 | 228.470 | 229.925 | 228.488 / 229.765 | 1/3 |
| All 56 | 109.884 | 115.997 | 116.266 | 111.989 | 116.131 / 110.926 | 35/56 |

**The original 50 improved 5.00% over Loom but missed 112 tok/s
in both pairs.** With 9,962 passes per run, reaching 112 requires
saving another 0.132 ms per pass on average. The extra six requests
remain outside that goal.

Coding finished 154 ms ahead in the first pair and 156 ms behind in
the second. The [per-prompt decomposition](#where-the-fixed-work-gaps-come-from)
attributes 853 ms saved to fewer passes (781 vs 818) and 854 ms lost
to higher costs. The priority queue used 173 passes in both Gungnir
legs, also seen in the earlier `15f2974` capture. Its 195 ms advantage
offset a 196 ms deficit on the other four. The Rust parser saved 888 ms
and the interval tree lost 622 ms. Pooling all eight code prompts gives
139.359 vs 138.814 tok/s, again with opposing pair results. Repeatable
coding parity remains open.

Tables took 640 ms longer per panel, 404 ms from extra passes
(472 vs 457) and 236 ms from higher costs. Fibonacci and dates cost
247 and 138 ms more respectively. The eight tables pooled at 205.217
vs 212.434 tok/s. Matching the original five at unchanged yield needs
1.355 ms less per pass.

Across engines, the same [six visible continuations](#same-token-count-different-text)
matched in both pairs as in the earlier capture. None of the eight code
answers matched. The four matching tables pooled at 226.748 vs 229.014
tok/s. Different greedy histories limit conclusions about kernel speed
from the other comparisons.

Gungnir allocated 24.88 GiB at startup, with no major faults and
7.95 / 0.05 MB of timed decode reads. Loom peaked at 28.82 GiB sampled
VRAM plus GTT. Its process read 1,066 / 228 MB across the two client
runs, including client warmup. Those totals cannot be attributed to
individual requests. Check the next integrated build in the other order.

## Fixed work with six-bit drafting at `93561b5`

Repeat in G/L/L/G order with the same Loom preset and budget. Relative
to `ee52fac`, only the [draft FFNs](proposals.md#six-bit-weights-for-the-dflash2-feed-forward-layers)
use lower precision. Target weights, FP16 KV and greedy verification
are unchanged. This build predates the compact third-step rule.
All 224 replies passed the fixed-work checks. Each engine reproduced
its own visible text on every prompt. The six cross-engine matches
and every common prefix length were unchanged from `ee52fac`. Only
Gungnir request 15 varied in proposal counts between legs: 550 vs
553 proposed, 305 vs 303 accepted and 206 vs 208 passes.

| Decode tok/s | G1 | L1 | L2 | G2 | Pooled G / L | G faster both times |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 135.597 | 133.799 | 133.619 | 133.913 | 134.750 / 133.709 | 2/5 |
| Original tables | 196.357 | 204.214 | 201.955 | 195.092 | 195.722 / 203.078 | 0/5 |
| Original 50 | 111.605 | 106.237 | 105.379 | 111.719 | 111.662 / 105.806 | 34/50 |
| Additional code | 150.963 | 147.312 | 148.057 | 149.312 | 150.133 / 147.684 | 1/3 |
| Additional tables | 230.732 | 230.080 | 229.255 | 230.120 | 230.426 / 229.667 | 2/3 |
| All 56 | 116.453 | 111.100 | 110.274 | 116.501 | 116.477 / 110.685 | 37/56 |

The original 50 beat Loom by 5.53%. Reaching 112 at 9,937 passes
per run still requires 0.070 ms less per pass. Coding finished 253
and 42 ms ahead. The priority queue saved 240 ms on average while
the other four together lost 93 ms. All eight pooled at 140.134 vs
138.628 tok/s, ahead twice. None of the eight visible continuations
matched across engines. Check coding again in reverse order.

The five tables lost 473 ms: [347 ms from counts and 126 ms from
costs](#where-the-fixed-work-gaps-come-from). Fibonacci accounted for
232 ms. All eight tables averaged 207.438 vs 212.295 tok/s. The four
identical continuations averaged 228.619 vs 228.875 tok/s, one win each.

Gungnir allocated 24.88 GiB, with no major faults. Timed decode read
667 / 584 MB, including 0 / 78 MB on original code and 0 / 19 MB on
original tables. Loom peaked at 29.33 GiB sampled VRAM plus GTT and
read 840 / 764 MB including client warmup. Storage activity limits
comparisons of small changes across runs. The [warmed comparison](proposals.md#warmed-http-comparison-of-six-bit-draft-ffns)
and [streamed completion](proposals.md#six-bit-drafting-with-recent-id-recovery-and-packed-prefill)
support retaining six-bit drafting. `f15bd14` combines it with
compact third-step confidence for the reverse check.

## Isolate compact third-step confidence at `8c5f4a2`

This parallel comparison adds only the [compact confidence rule](proposals.md#warmed-http-comparison-of-third-step-confidence)
to `ee52fac`. It predates six-bit drafting and numeric forecasting.
The same G/L/L/G protocol produced 224 valid replies. Both Gungnir
legs agreed on all 56 texts and per-request counts, with 10,670
passes, 28,182 proposals and 17,946 accepted. The six cross-engine
text matches and all common prefix lengths were identical to those
in the six-bit comparison.

| Decode tok/s | G1 | L1 | L2 | G2 | Pooled G / L |
|---|---:|---:|---:|---:|---:|
| Original 50 | 111.878 | 106.559 | 107.009 | 111.888 | 111.883 / 106.783 |
| Original code | 134.070 | 134.713 | 135.055 | 134.076 | 134.073 / 134.883 |
| Original tables | 193.402 | 204.748 | 204.889 | 193.475 | 193.438 / 204.819 |
| All 56 | 116.643 | 111.490 | 111.924 | 116.655 | 116.649 / 111.706 |

Gungnir beat Loom by 4.78% on the original 50 but exceeded the
228.125 s budget by 250 and 229 ms. Coding lost 91 and 138 ms:
the priority queue saved 152 ms on average and the other four
cost 267 ms. Across all eight, code reached 139.538 vs 139.975
tok/s. No code continuations matched between engines.

The five tables lost 734 ms per panel, 403 ms from pass counts
and 331 ms from per-pass costs. Fibonacci accounted for 268 ms.
All eight tables reached 205.219 vs 213.881 tok/s; even the four
identical continuations trailed twice at 226.695 vs 230.340 pooled.

Gungnir allocated 24.88 GiB, recorded no major decode faults and
read 1.90 / 0.15 MB during timed decode. Loom peaked at 28.82 GiB
sampled VRAM plus GTT and read 107 / 5 MB including client warmup.

## Non-streaming completion at `746376c`

Combine wider numeric forecasts, full-vocabulary MTP fallback and
the four-slot draft vocabulary. Verify all 142 source and test files.
The build passed 43 CTests, the 300-token oracle with zero top-k KL
and maximum error, 47 exact sweeps, 104 prefill seeds, both prefix
checks, six prefill bounds, cancellation, reuse and mixed histories.
The two fixed four-slot essays reproduced all counts and IDs over
196 cycles (1,327 and 1,289 commits). The 13 forecast calls matched
5,750 tokens in 651 passes, including 100 twelve-row and 50 sixteen-row
passes.

Run G/L/L/G with 8,192 context on Gungnir and the same 29,184 MiB
Loom budget, preset and warmup. All 800 responses reproduced their
engine's frozen text, stop and token counts. This verifies the existing
[quality result](../history/34-43-serving/phase41.md#natural-answers-gung-563) on the same
200 prompts. It adds no independent samples.

| Completion seconds | G1 | L1 | L2 | G2 | Mean G / L | Change |
|---|---:|---:|---:|---:|---:|---:|
| All 200 | 96.672 | 102.564 | 102.209 | 97.988 | 97.330 / 102.386 | −4.94% |
| Identical 138 | 46.433 | 47.187 | 47.276 | 46.800 | 46.616 / 47.232 | −1.30% |
| Identical C++ (33) | 13.652 | 13.325 | 13.406 | 13.657 | 13.655 / 13.365 | +2.17% |
| Retrieval (20) | 22.883 | 23.279 | 23.249 | 23.306 | 23.095 / 23.264 | −0.73% |

The identical replies saved 754 and 476 ms with 83,408 inputs and
2,872 outputs per leg. Both Gungnir legs accepted 2,258 of 2,699
proposals in 514 passes on this subset. Across all requests Gungnir
generated 8,282 tokens versus Loom's 8,850. Only C++ request 47
changed Gungnir counts between legs: 115→126 passes, 335→273 proposals
and 212→204 accepted. Its text differed from Loom's in both pairs.

Gungnir allocated 25.34 GiB. Loom peaked at 29.15 GiB sampled VRAM
plus GTT. Gungnir reported no major faults but read 24.08 and 191.03 MB
across prefill and decode. Excluding requests with over 1 MB in either
leg retains 173 requests at 56.304 vs 58.455 s (−3.68%), including
all 138 identical answers. The latter read 5.55 and 4.33 MB total.
Treat the full-panel times cautiously, especially for writing, which
accounted for 154.19 MB in G2. This comparison covers one order.

## Combined forecast and fallback checks at `bc68b54`

Use the compact four-slot MTP head. For solo requests combine the
full-vocabulary fallback, inactive ranges, wider numeric forecasts
and both extensions of high-confidence seven-token drafts. Check
the 204-file build manifest and compare all 142 source and test
files to Git. The ROCm Clang 22 Release build passed all 43 CTests
on gfx1151. The five reference runs matched 300, 128, 128, 128 and
32 tokens with zero top-k KL and maximum logit error.

All 47 sweeps and 104 prefill seeds passed, along with both prefix
checks, all six paired prefill bounds, stalled readers, cancellation,
slot reuse and mixed histories. Four two-row spans reproduced the
same IDs and per-slot commit counts in three 96-cycle repetitions
on each fixed essay (650 printing press, 630 lighthouse).

The `gungnir-forecast-test` regression returned
5,750 tokens over 13 calls and 633 passes, including 112 twelve-row
and 66 sixteen-row passes. All four cancelled calls matched the
eight-row greedy prefixes:

| Maximum rows | Visible outputs | Passes | Twelve-row passes | Sixteen-row passes |
|---:|---:|---:|---:|---:|
| 12 | 110 | 15 | 1 | 0 |
| 12 | 233 | 27 | 9 | 0 |
| 16 | 110 | 15 | 1 | 0 |
| 16 | 233 | 24 | 4 | 5 |

The nine completed calls covered reset and a dense-to-sparse
transition. A separate repeated-fragment test cancelled after 321,
351, 390 and 412 outputs. Each of its five complete runs produced
the same 512 IDs in 136 passes with four partial wide hits.

### Fixed work in L/G/G/L order

Compare `bc68b54` against Loom using the same preset, 29,184 MiB
budget and warmup as in the [six-bit run](#fixed-work-with-six-bit-drafting-at-93561b5).
Each leg generated 56 × 512 tokens, with 511 timed commitments per
request and 25,550 across the original 50. Pool by elapsed decode
time. All 224 replies passed. Each engine repeated its own text,
and all six cross-engine matches and 56 common prefix lengths were
unchanged from `93561b5`. The table reports execution order.

| Decode tok/s | L1 | G1 | G2 | L2 | Pooled G / L | G faster both times |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 133.850 | 136.037 | 136.041 | 134.054 | 136.039 / 133.952 | 2/5 |
| Records | 164.278 | 171.160 | 172.032 | 164.398 | 171.595 / 164.338 | 4/5 |
| Original tables | 204.309 | 208.930 | 208.930 | 203.532 | 208.930 / 203.919 | 2/5 |
| Original 50 | 105.578 | 113.230 | 114.176 | 106.015 | 113.701 / 105.796 | 38/50 |
| Additional code | 146.229 | 151.354 | 151.234 | 147.326 | 151.294 / 146.776 | 1/3 |
| Additional tables | 230.653 | 274.958 | 274.845 | 229.786 | 274.902 / 230.219 | 3/3 |
| All 56 | 110.431 | 118.566 | 119.486 | 110.880 | 119.024 / 110.655 | 42/56 |

Both Gungnir legs cleared 112 tok/s, with 2.48 and 4.35 seconds
to spare. The original code group saved 307 and 278 ms. Gungnir
used 781 passes against 818, accepting 1,774/2,623 vs 1,737/2,398.
The Rust CSV parser saved 1.024 s on average, while the C++ interval
tree lost 593 ms. The latter used 197 passes as in `e905d06`,
five more than in the isolated repeated-fragment test. Relative to
`e905d06`, the extensions saved five passes on the original code
and seven across all eight. All eight averaged 141.385 vs 138.489
tok/s. None had identical text across engines.

The original tables saved 277 and 324 ms. Gungnir used 431 passes
against 457, accepting 2,124/2,483 vs 2,098/2,479. Fewer passes
saved an estimated 803 ms, offset by 503 ms of higher cost per pass.
Unit conversion and integer powers saved 374 and 291 ms on average.
The other three lost a combined 365 ms. All eight averaged 229.592
vs 213.046 tok/s. The four with identical text averaged 271.565 vs
229.653, ahead by 1.36 and 1.39 s.

Gungnir allocated 24.88 GiB and had zero major faults. Decode reads
were 670.27 / 2.41 MB, including 164 / 0 kB for code, zero for tables
and zero for all six additional prompts. Loom sampled up to 28.82 GiB
and read 1,335.22 / 109.82 MB including client warmup. Excluding
requests with more than 1 MB read in either Gungnir leg leaves only
14 originals, including all ten code and table requests. They saved
1.95 and 2.00 s. This subset cannot establish the original-50 rate
on its own. Five Gungnir requests varied in proposal counts between
legs, all outside code and tables. Confirm in the opposite order.

### Interrupted natural-answer comparison at `bc68b54`

Exclude timings from the first G/L/L/G attempt. Gungnir returned
200 HTTP 200 responses with the frozen content, stops, 87,513
input tokens and 8,282 outputs. All per-request proposal counts
matched the first `746376c` leg: 2,461 passes, 8,074 drafts and
5,691 accepted. There were no major faults.

Loom's first warmup returned an empty reply (`curl` 52) before
any timed request. Registration reported ready and compilation
reported zero errors. The sampled VRAM plus GTT peak was 28.68 GiB,
below the cutoff. The only server log entry reported readiness.
This run did not establish the cause of the failure.

### Interrupted fixed-work comparison at `bc68b54`

Exclude the first G/L/L/G fixed-work attempt as well. All 56
Gungnir responses reproduced their frozen deltas. The 10,572 passes
and 18,044 accepted proposals accounted for 28,616 commitments.
Decode read 48.35 MB with no major faults.

The first Loom warmup returned `curl` 52. This time the post-failure
status showed registration had changed from ready to failed, code 8,
“model residency is waiting for capacity”. Peak retained allocation
was 29,504,909,312 bytes against a 30,601,641,984-byte limit, the same
as in the [earlier fixed-work failure](#fixed-work-warmup-failure-at-15f2974).
Sampled VRAM plus GTT peaked at 28.62 GiB. Keep the matched settings
and repeat all four legs.

### Non-streaming completion in L/G/G/L order at `bc68b54`

All 800 responses matched frozen text, natural stops and usage, with
87,513 input tokens per leg. The original [paired quality result](../history/34-43-serving/phase41.md#natural-answers-gung-563)
therefore carries over: 158/200 vs 151/200, with a 2.60 percentage
point upper bound on the deficit. Repetition adds no independent
samples. Gungnir generated 8,282 outputs and Loom generated 8,850.
Both Gungnir legs matched all 200 per-request counts from the first
`746376c` leg, including 5,691 acceptances from 8,074 proposals.

| Completion seconds | L1 | G1 | G2 | L2 | Mean G / L | Change |
|---|---:|---:|---:|---:|---:|---:|
| All 200 | 101.402 | 96.534 | 96.151 | 101.403 | 96.343 / 101.403 | −4.99% |
| Identical 138 | 46.941 | 46.315 | 46.245 | 47.014 | 46.280 / 46.978 | −1.49% |
| Identical C++ (33) | 13.221 | 13.644 | 13.628 | 13.226 | 13.636 / 13.224 | +3.12% |
| Retrieval (20) | 23.180 | 22.826 | 22.814 | 23.224 | 22.820 / 23.202 | −1.65% |

The 138 identical answers saved 626 and 770 ms. Each leg used
83,408 inputs and 2,872 outputs on these requests. Gungnir took
514 passes with 2,258/2,699 accepted. Its memory allocation was
25.34 GiB and Loom's sampled peak was 29.15 GiB. Gungnir had no
major faults and read 6.62 / 0 MB across prefill and decode.
Only request 47 exceeded 1 MB. Excluding it leaves 199 requests
at 93.518 vs 97.535 s (−4.12%), including all identical answers.

### Fixed work in G/L/L/G order at `bc68b54`

Repeat the entire [Loom-first panel](#fixed-work-in-lggl-order) with
the same settings. All 224 responses passed. The six exact text
matches and all 56 common prefix lengths repeated. Use unrounded
decode intervals for pooling. The last column combines both complete
orders, keeping the slower legs.

| Decode tok/s | G1 | L1 | L2 | G2 | This order G / L | Both orders G / L |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 132.219 | 133.652 | 135.315 | 135.701 | 133.937 / 134.479 | 134.980 / 134.215 |
| Records | 170.660 | 164.489 | 165.213 | 171.544 | 171.101 / 164.850 | 171.348 / 164.594 |
| Original tables | 207.268 | 204.265 | 203.978 | 208.431 | 207.848 / 204.121 | 208.388 / 204.020 |
| Original 50 | 112.925 | 105.464 | 106.922 | 114.023 | 113.471 / 106.188 | 113.586 / 105.992 |
| Additional code | 149.788 | 148.089 | 149.092 | 150.900 | 150.342 / 148.589 | 150.816 / 147.677 |
| Additional tables | 273.583 | 230.443 | 230.090 | 274.538 | 274.060 / 230.266 | 274.480 / 230.242 |
| All 56 | 118.202 | 110.373 | 111.823 | 119.323 | 118.760 / 111.093 | 118.892 / 110.874 |

**Original 50 and tables met their goals.** Across the two orders,
all four Gungnir legs exceeded 112 (112.925–114.176 vs Loom's
105.464–106.922). Tables won all four pairs (207.268–208.930 vs
203.532–204.309). This order saved 181 and 268 ms on five tables:
the 431 vs 457 passes saved an estimated 805 ms on average, offset
by 580 ms in pass costs. The four identical tables across the eight
averaged 270.698 vs 229.637 tok/s. All eight pooled across both
orders reached 229.072 vs 213.122. Records and the three additional
tables also finished ahead four times each.

**Coding split in this order.** Original code lost 207 ms in pair one and
saved 54 ms in pair two. The priority queue changed from 191 to 173
passes (320/484 to 338/503 accepted), taking 4.414 vs 4.086 seconds.
Its verification time fell from 3,887 to 3,562 ms. The other four
kept the same counts and together trailed Loom by 124 and 135 ms.
Across both orders original code ranged from 132.219 to 136.041
vs 133.652 to 135.315. The three additional prompts won all four
pairs. All eight pooled at 140.513 vs 138.965, but none produced
identical text across engines.

Gungnir allocated 24.88 GiB with no major faults. It read 63 / 0 MB
during prefill and 1,171 / 155 MB during decode, including 115 / 12 MB
on original code and 45 / 3 MB on original tables. All 50 originals
exceeded 1 MB of reads in G1. Loom peaked at 29.33 GiB and read
1,380 / 218 MB including client warmup. The priority queue read
29.21 / 3.65 MB. Elapsed time affects the block draft budget; the
request counters alone cannot identify the switch position or
attribute the pass change to storage. See the [warm recheck](#warm-coding-comparison-at-bc68b54).

### Sensitivity of the priority queue to predictor cost

Replay the [six-bit block capture](proposals.md#six-bit-replay-of-numeric-extensions)
through `bc68b54`'s `BlockBudget`. Optimized and sanitized C++ agreed
on the trace checks, including all 1,855 visited starts. The priority
queue and interval tree made no new forecast offers. Charge captured
draft and verification times, excluding commit. Compare warm timing
throughout with the production estimate for the first block, then
scale the measured intervals uniformly. This isolates the decision;
the capture does not time the subsequent MTP steps.

After block 136 the queue had advanced 355 tokens, allowing 3,195 ms
at 9 ms per token. The captured work took 3,163.14 ms, or 3,165.03 ms
with the first-block estimate. Without extra delay it reached block
172 and advanced 510 tokens. At just 1% higher measured cost the
first-block estimate put it over budget at block 136. For comparison,
the other four original code requests with unchanged pass counts took
1.14% longer together in G1 than G2, and 1.39% longer than their
Loom-first Gungnir mean. Applying these two slowdowns to the queue
triggered fallback at blocks 136 and 135 respectively in both replays.
The interval tree switched at block 48 in all cases.

A small timing change can therefore alter the number of verification
passes substantially. The live server did not record the switch
position. Keep the elapsed-time policy pending evidence that a change
also benefits other mixed workloads.

### Non-streaming completion in both orders at `bc68b54`

Repeat the [Loom-first comparison](#non-streaming-completion-in-lggl-order-at-bc68b54)
in G/L/L/G order. All 800 new responses matched the frozen text,
stop and usage. Across the two complete orders, all 1,600 checks
passed. Each engine used 87,513 inputs per leg. Gungnir generated
8,282 tokens and Loom 8,850. The last column averages four legs
per engine.

| Completion seconds | G1 | L1 | L2 | G2 | Both orders G / L | Change |
|---|---:|---:|---:|---:|---:|---:|
| All 200 | 96.840 | 103.160 | 101.577 | 96.946 | 96.618 / 101.886 | −5.17% |
| Identical 138 | 46.251 | 47.352 | 47.138 | 46.281 | 46.273 / 47.112 | −1.78% |
| Identical C++ (33) | 13.619 | 13.411 | 13.379 | 13.645 | 13.634 / 13.310 | +2.44% |
| Retrieval (20) | 22.802 | 23.237 | 23.191 | 22.812 | 22.813 / 23.208 | −1.70% |

All four pairs favored Gungnir on the identical answers, saving
626, 770, 1,101 and 857 ms. C++ trailed in all four. The only
per-request proposal counts that varied between orders belonged to
request 47, outside the identical set. In both new legs it took 126
passes with 204/273 accepted, versus 115 with 212/335 accepted in
both earlier legs. Each new leg took 2,472 passes with 5,683/8,012
accepted overall.

Gungnir allocated 25.34 GiB. Loom's sampled peak was 29.33 GiB.
Gungnir had no major faults and read 251.11 / 201.67 MB. Excluding
requests with more than 1 MB of reads in either new Gungnir leg
retained 162 requests at 50.356 vs 52.549 s (−4.17%). These included
all 138 identical answers, with 0.08 / 4.44 MB of reads in total.

### Warm coding comparison at `bc68b54`

To separate first-use effects from repeated work, start each engine
fresh with the [fixed-work settings](#fixed-work-in-gllg-order-at-bc68b54).
After the ordinary warmup, run the original five and additional three
coding requests twice in the same order. Report the first eight as
warmup and time the second eight. Each pass has 446 inputs and
4,096 outputs. Check every 512-token response against that engine's
frozen text, with 511 timed commitments per request. Each Loom prefill
counter increment matched the full prompt length. No coding texts
matched across engines.

| G/L/L/G, tok/s | G1 | L1 | L2 | G2 | Pooled G / L |
|---|---:|---:|---:|---:|---:|
| Warmup, original five | 132.023 | 133.938 | 133.990 | 135.796 | 133.883 / 133.964 |
| Warmup, all eight | 137.948 | 139.000 | 139.008 | 141.084 | 139.498 / 139.004 |
| Timed, original five | 136.117 | 135.942 | 134.508 | 136.242 | 136.179 / 135.221 |
| Timed, additional three | 151.505 | 149.821 | 148.506 | 151.524 | 151.515 / 149.160 |
| Timed, all eight | 141.507 | 140.834 | 139.437 | 141.597 | 141.552 / 140.132 |

All 64 responses matched. The original five saved 24 and 242 ms
in the timed pairs. The priority queue accounted for 170 and 237 ms
of savings. The other four together lost 146 ms then saved 4 ms.
G1 needed 191 passes on the queue during warmup (320/482 accepted),
then 173 timed (338/503). All other counts matched the Loom-first
fixed reference throughout, including both queue runs in G2.
The first five took 781 vs 818 passes per timed leg.

Gungnir allocated 24.88 GiB and had no major faults. Warmup read
211.01 / 17.57 MB. The only timed reads were 589,824 bytes on the
G1 queue. Loom peaked at 29.33 GiB and read 151.59 / 31.01 MB
across both passes per server. The warmed result leaves the original
full-panel loss in the record.

### Warm coding in both orders at `bc68b54`

Repeat the same two passes per fresh server, this time starting with
Loom. All 64 responses matched their respective references, bringing
the total to 128. Every leg processed 892 input tokens across the two
passes. All timed per-request pass, draft and acceptance counts matched
within each engine across both orders. Rates pool by elapsed decode time.

| L/G/G/L, tok/s | L1 | G1 | G2 | L2 | This order G / L | Both orders G / L |
|---|---:|---:|---:|---:|---:|---:|
| Warmup, original five | 132.647 | 132.404 | 136.164 | 135.539 | 134.258 / 134.077 | 134.070 / 134.021 |
| Warmup, all eight | 137.749 | 138.307 | 141.535 | 140.398 | 139.902 / 139.061 | 139.700 / 139.032 |
| Timed, original five | 135.676 | 136.148 | 136.195 | 135.724 | 136.172 / 135.700 | 136.175 / 135.460 |
| Timed, additional three | 149.575 | 151.565 | 151.569 | 149.614 | 151.567 / 149.595 | 151.541 / 149.377 |
| Timed, all eight | 140.574 | 141.547 | 141.580 | 140.620 | 141.564 / 140.597 | 141.558 / 140.364 |

**GUNG-559 met the warmed throughput goal.** The original five saved
65 ms in each reverse pair. All four timed pairs favored Gungnir on
the original five (136.117–136.242 vs 134.508–135.942), additional
three (151.505–151.569 vs 148.506–149.821) and all eight combined
(141.507–141.597 vs 139.437–140.834). The pooled gains were 0.53%,
1.45% and 0.85% respectively. Only two of the original five and one
of the three additional prompts were faster individually. The priority
queue averaged 125.395 vs 119.664 tok/s. The other four originals
together averaged 139.167 vs 140.083.

G1 again needed 191 passes on the queue during warmup (320/484
accepted) and 173 timed (338/503). The first warmup pair lost 35 ms
on the five and the second saved 87 ms. Gungnir allocated 24.88 GiB,
had no major faults and read 139.46 / 0 MB in warmup. Only the G1
queue read storage during timing (548,864 bytes). Loom peaked at
29.33 GiB and read 251.48 / 19.53 MB over the two passes per server.
These results establish repeatability after warmup. The mixed panel
still lost one of four pairs, and the [identical C++ answers](latency.md#streaming-in-both-orders-at-bc68b54)
remain slower to complete.
