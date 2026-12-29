# Qwen 4 draft vocabulary and exact verification (GUNG-268, GUNG-273)

## Scope

Single-request M4, Qwen4-35B-A3B-UD-Q4_K_XL, original Q6_K output weights,
`gfx1151`, 100 W, ROCm Clang 22.0.0, baseline `7e9c8c1`. Depth 3 is an
upper bound: the engine adapts after acceptance and rejection. The standard
23-token chat prompt asks for a two-sentence explanation of GPU megakernels.
For reproducibility, 128 output tokens includes generation after EOG. Repeated
text in this workload can boost acceptance. Shortlist coverage measures how
often the **full draft** winner is available. The target can disagree with a
perfectly reproduced draft, and changing a draft can change subsequent inputs.

One 2,048-column Q6_K row costs 8 × 210 = 1,680 bytes. A 65,536-row draft
reads 110.10 MB and the full 248,320-row verifier reads 417.18 MB for up to
four queries together. At 220 GB/s, the respective floors are 0.50 and
1.90 ms. `rocprofv3 --kernel-trace --stats` via `run_gpu.sh --profile`
completed without emitting trace files, including on a focused 24-output run.
A subsequent working baseline trace (M4, 2,048 prompt + 24 output) separates
the prefill projection from the 17 draft launches by grid size. Prefill took
2.214 ms; 65,536-row drafts took 0.567 ms median (0.551–1.115 ms, 40 VGPRs).
Full verification took 2.493 ms for three queries (64 VGPRs) and averaged
2.508 ms for four (5 calls, 2.501–2.515 ms, 72 VGPRs). All had zero LDS
and scratch. The two argmax stages averaged only 4.97 and 1.64 microseconds.

## Exact target screening

An MQ4 sketch reads 1,152 bytes per row. Even assuming free metadata, perfect
compaction and peak bandwidth on scattered rereads, an MQ4 first pass plus
original Q6_K rescoring must skip more than 68.57% of rows to save bytes. For
multiple verifier queries, the relevant rescore set is the union across rows.

For an argmax-only call, let `x` be the dequantized Q8 input, `w` the original
row and `s` the sketch. In real arithmetic an upper bound is
`dot(s,x) + norm2(w-s) * norm2(x)`. Recompute promising candidates using the
original kernel to seed the incumbent. Rescore every row whose upper bound
could meet or exceed it, preserving the lower-ID tie rule. A production
certificate would also need upward rounding of the norms and bound, allowance
for both kernels' reduction errors, and a full scan on nonfinite or uncertain
inputs. Comparing with the **true** winning score gives screening its most
favorable threshold. A top-k recall measurement alone cannot certify a winner.
Full-logit consumers always require the original complete projection.

## Coverage protocol

The frozen 65,536-prefix M4 oracle contains 45, 37, 17 and 7 token IDs outside
prefixes of 8,192, 16,384, 32,768 and 65,536, respectively (128 generated
positions, including repeats). This measures target opportunities; a token
outside the shortlist can still be emitted as a verified correction or bonus.

To isolate the head, capture the Q8 inputs and scale vectors immediately before
projection for every draft in a full-vocabulary run and for the verification
row producing the next committed token in each cycle. Replay both projections
in C++ using original Q6_K values and a draft-only MQ4 sketch (FP16
`max_abs / 7` per 32 values, rounded signed nibbles). Check the Q6_K winner
against the device ID before interpreting the sketch. This is a fixed-query
experiment: the trunk, target and predictor keep their original weights.
The CLI `--repack mq4` changes other matrices too and cannot isolate draft
precision.

The `repack` and `qwen4-kernels` operator gates passed. A temporary capture
build under `--bench` measured 16 consecutive `project_dense` launches per
shape with HIP events. Means in ms, excluding argmax:

| Q6_K queries | 16,384 | 65,536 | 248,320 |
|---|---:|---:|---:|
| 1 | 0.1234 | 0.5795 | 2.2087 |
| 4 | 0.1266 | 0.7067 | 2.6436 |

The 65,536-row single-query scan reached 190 GB/s. Reducing it to 16,384
could save about 0.46 ms per draft before gather cost or acceptance changes.
The capture run generated 128 tokens with 71/122 accepted drafts across 56
cycles. Its extra copies and event probes preclude end-to-end timing claims.
All 178 Q6_K winners matched device IDs in replay.

| Row budget | Prefix hits | Frequency hits | Context hits |
|---|---:|---:|---:|
| 8,192 | 88 | 103 | 96 |
| 16,384 | 95 | 110 | 116 |
| 32,768 | 109 | 114 | 118 |
| 65,536 | 115 | 116 | 119 |

Counts are out of 122 full draft winners. The frequency ranking counted
linewise tokenizer IDs in the repository README, top-level Markdown docs and
Qwen 4 sources in the capture build. It saw only 4,781 distinct IDs, so the
lower-ID tiebreak fills much of each list; this is a small technical corpus.
The context variant keeps a prefix and one winner per consecutive 32-ID
bucket from the remaining vocabulary, scored by the last committed target
row. With budget L and vocabulary V, use `ceil((V-L)/31)` buckets and fill
the remaining slots with prefix IDs. Replay counted only prefix hits before
the first verification; the GPU candidate can use the last prefill row too.
The same shortlist serves the entire speculative chain.

MQ4 draft top-1 agreed on 114/122. All 122 original winners appeared in the
sketch's top eight. Even a perfect full MQ4 sketch reads 286 MB per draft,
versus 27.5 MB for the 16,384-row Q6_K subset. The optimistic exact target
bound retained 48,611 of 13,905,920 scores (0.35%) across the 56 captured
verification queries. These are single committed rows; speculative siblings
could increase the union substantially.

## Sketch and fallback replay

A second pass seeded the incumbent by rescoring the single MQ4 winner with
Q6_K. It missed the target winner 4/56 times before screening. The C++ probe
used this padded upper estimate for each row:

```
dot(s,x) + 1.001 * norm2(x) * (norm2(w-s) + 0.001 * (norm2(w) + norm2(s))) + 1e-20
```

Recompute all original scores meeting or exceeding the incumbent by this
estimate, retaining ties and nonfinite bounds. Above 8,192 survivors, fall
back to the full original projection. The replay used cached original scores
to simulate recomputation, checking bounds against every score. It found
zero violations, 56,181 survivors, a maximum of 29,268, one full fallback,
and 275,233 rescore rows including fallback (1.98%, excluding seed work).
Final IDs matched **56/56**. Separately, original rescoring of the eight
highest sketch draft scores matched **122/122**.

These are empirical margins. They do not certify every possible input or
HIP reduction. No target screening is enabled: a production implementation
needs the numerical certificate above, a measured multi-query union including
rejected rows, and a separate graph path for callers needing full logits.
The context shortlist also consumes an entire previous distribution. Combining
it with target screening would require preserving those scores or separately
validating sketch-based bucket selection. The original target remains the
fallback for every request.

The byte savings also have a small end-to-end ceiling on the captured prose
workload. Even with **zero** rescoring, a sketch would save at most
`248320 × (1680 − 1152)` bytes per full verification. At 220 GB/s this
corresponds to 0.596 ms of streaming traffic per cycle. Across the
[51 cycles for 96 outputs](phase9.md#prose-decode-profile), that is
0.317 ms per output, before compaction, certification and rescoring.
This is a bandwidth estimate, not a predicted speedup. Retain the full
Q6_K target and use the smaller original-weight shortlist for drafting.

## Context shortlist GPU trial

A is the original 65,536-ID prefix, B the contextual 16,384-row draft. With
248,320 vocabulary rows, B retains 8,902 prefix IDs and 7,482 bucket winners.
The GPU forms the map once before each draft chain, from the last prefill row
or the verification row at the accepted depth. The gathered projection uses
the original Q6_K weights; the compact argmax maps back to vocabulary IDs.

`repack` and `qwen4-kernels` passed, including the partial-bucket gather and
argmax remap test. Against A's frozen 23+128 oracle, B matched 128/128 greedy
tokens with prompt top-64 KLD and maximum absolute difference both zero.
`run_gpu.sh --bench`, one warmup and two timed repetitions per process, ABBA:

| Prompt + output | A median [min, max] tok/s | B median [min, max] tok/s | A → B accepted/drafted |
|---|---:|---:|---:|
| 23 + 128 | 67.66 [67.38, 68.05] | 68.49 [68.31, 68.83] | 70/121 → 69/122 |
| 2,048 + 40 | 95.41 [82.19, 102.63] | 73.78 [72.78, 74.00] | 29/29 → 24/36 |

### Printing-press essay

For `Write a detailed 300-word essay about the history of the printing press.`
(29 prompt tokens, `--stop-eos --max-tokens 300`), all variants reached 300
output tokens. Both 16K variants matched the original 65K prefix oracle on
300/300 greedy tokens with zero prompt top-64 KLD and maximum absolute
difference. The final build also passed `qwen4-kernels` and `repack`.

Each comparison used its own prefix → contextual → contextual → prefix run,
with one warmup and one timed generation per process under the benchmark lock.
The baseline was `7e9c8c1` and the candidate was `70ec654`.

| Prefix budget | Prefix median [min, max] tok/s | Contextual 16K median [min, max] tok/s | Change |
|---|---:|---:|---:|
| 16,384 | 60.570 [59.833, 61.307] | 65.496 [65.146, 65.845] | +8.1% |
| 65,536 | 64.745 [64.693, 64.796] | 65.392 [65.006, 65.777] | +1.0% |

At the same budget, context raised acceptance from 143/310 to 157/303 and
cut verification cycles from 156 to 142. The 65K prefix accepted 159/301 in
140 cycles. The larger prefix comparison is a small win on a single essay;
keep the 65K policy unchanged. Only single-request Qwen 4 Q6_K drafting
with `--draft-vocab 16384` selects the contextual path. Full vocabulary,
other budgets, batched speculation, MQ4 heads and Qwen 3.6 retain their
existing selection policies.

### Repetitive input and budget sensitivity

On `--prompt-tokens 2048 --max-tokens 40`, the context candidate matched
40/40 oracle tokens with zero prompt top-64 KLD and maximum absolute
difference. The repeating prompt strongly favors 65K: perfect acceptance
required only 10 verification cycles, versus 15 with contextual 16K. The
22.7% decode loss versus 65K rules out switching that policy to a smaller
shortlist. Shortening the draft alone does not ensure faster generation.

For the 23+128 case, a separate original 16K prefix control reached 54.44
[54.11, 54.76] tok/s, 49/127 accepted, 78 cycles. This was one warmup and
two timed repetitions outside the original ABBA pair.

At fixed 16K budget, a separate warm ABBA on the same 2,048+40 workload
(one warmup and two timed repetitions per process) improved from 67.40
[66.82, 67.76] to 73.54 [73.41, 74.08] tok/s (+9.1%). Acceptance rose
from 22/38 to 24/36 and cycles fell from 17 to 15. Context thus improves
both tested same-budget ABBA workloads while the larger prefix remains the
faster option on the repeated input.
