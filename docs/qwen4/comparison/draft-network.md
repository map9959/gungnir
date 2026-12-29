# Draft network and dense verification

[Qwen4 history](../README.md) · [Matched Qwen4 comparisons with Loom](../comparison.md)

## Combined draft network changes (`187e2b8`)

Repeat the [fixed-work comparison](early-prefill.md#fixed-work) after early callback
delivery and [both draft optimizations](../proposals/draft-network.md#combined-draft-network-comparison).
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
0.22% and 1.32%. Apply the [same decomposition](early-prefill.md#where-the-fixed-work-gaps-come-from)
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
8,850. The [original quality grades](../../history/34-43-serving/phase41.md#natural-answers-gung-563)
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
changes](../../PLAN.md#retrieval-verification-and-scheduling-changes).

Gungnir recorded no major faults. G1 read 0.51 MB in prefill and
153.88 MB in decode; G2 read nothing. Verification took 53.24 and
52.16 seconds respectively. Excluding requests with over 1 MB
combined reads in either Gungnir leg leaves 174 prompts at 58.426
vs 59.770 seconds, with Gungnir ahead in both pairs. All 138
identical answers remain in that subset. The original interrupted
comparison stays excluded.

## Dense verification overlap (`0738177`)

Repeat the [fixed-work comparison](early-prefill.md#fixed-work) in G/L/L/G order
after the three retrieval changes and [overlap of layer zero with
PLE reads](../proposals/switching.md#overlap-solo-verification-with-ple-reads).
All 156 source, test, benchmark and build configuration files matched
`0738177`. The [integration checks](../proposals/switching.md#integration-through-0738177)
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

Apply the [per-prompt decomposition](early-prefill.md#where-the-fixed-work-gaps-come-from)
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

---

[Previous: Short prefill, merged chunks and natural stops](early-prefill.md) · [All chapters](../comparison.md) · [Next: Identical answers and fixed continuations](matched-answers.md)
