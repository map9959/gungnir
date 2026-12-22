# Qwen4 single-stream draft depth

`generate_mtp` treats the requested depth as a ceiling. Depth zero still
selects ordinary AR. Each speculative request starts at depth two (or one
if capped) and keeps independent estimates for depths 0–3. The estimate
is the ratio of elapsed milliseconds to committed tokens, decaying both
totals by 0.75 on each new sample at that depth. A rejection still commits
one target token. The host timer spans draft through verification and state
update submission, excluding callbacks and prefill. It adds no GPU fence:
asynchronous cleanup can spill into the next sample. Skip timings for new
trunk graphs and ignore tail cycles shortened by the token budget.

Until the first pause the usual acceptance rule handles mixed text:
grow on full acceptance, drop one level on a miss or one of three
accepted. After sampling AR, full acceptance tries a deeper graph unless its measured cost per token
exceeds the current estimate by over 3%. Retry on the third such success.
A complete miss drops one level. One accepted draft at depth three drops
to two if two is cheaper or lacks a measurement.

After eight consecutive misses, sample eight AR steps. Continue with a
one-draft probe. If it misses and speculation still costs over 3% more
than AR, double the pause up to 32 steps. Accepting a draft resets the
backoff. During each pause, the KV-only graph pairs the input token with
the previous target hidden state before replacing it with the current
one. This keeps the draft cache ready for the next probe. Target
verification, rollback, batched decoding and Qwen3.6 are unchanged.

## Validation

Baseline `7e9c8c1`, gfx1151, ROCm Clang 22.0.0, original
Qwen4-35B-A3B-UD-Q4_K_XL weights, 24.516 GiB reported GPU allocation.
Both `qwen4-kernels` and `qwen4-depth` passed in Release. Against frozen
baseline M3 outputs, M4 matched 64/64 greedy tokens on each case below.
Prompt top-64 KLD and max absolute difference were zero in all three.
The low and prose cases use the same 23-token default prompt and AR
reference. Only the draft vocabulary differs.

Baseline `--profile` runs showed 1/31 accepted drafts with a 256-row
shortlist (32 outputs), versus 29/29 with 65,536 rows at synthetic
pp2048 (40 outputs). The rocprofv3 output directories were empty;
these are application counters. No hardware counter attribution.

Warm ABBA: `--mode m4 --depth 3 --max-tokens 64 --warmup 1 --reps 1`
per invocation, one block per case under `--bench`. Report decode
tok/s as median [min, max] across the two samples per binary.

The first candidate compared all depths immediately and paused after
four misses. It improved low acceptance by 21%, but prose dropped from
31 to 26 accepted drafts and its 55.69 tok/s fell within a noisy
49.60–61.30 baseline range. To preserve the existing mixed-text path,
defer cost-based depth comparisons until the first AR sample and
require eight misses.

| Final case | Baseline | Adaptive |
|---|---:|---:|
| Low, draft vocab 256 | 39.558 [39.529, 39.587] | 46.828 [46.718, 46.938] |
| High, pp2048, draft vocab 65536 | 102.013 [101.984, 102.041] | 101.952 [101.928, 101.975] |
| Prose, draft vocab 65536 | 60.966 [60.409, 61.522] | 61.487 [61.453, 61.521] |

Keep for the low-acceptance gain (+18.4%, median total latency 1669 to
1420 ms, 63 to 18 drafts). High acceptance (47/47) and prose (31/65)
retained their draft counts; the changes of −0.06% and +0.86% are too
small to draw conclusions from two samples. The low case deliberately
restricts the vocabulary. Recovery timing is covered by the CPU test;
the integrated benchmark's `--spec-stats` reports totals per depth,
including depth zero for AR. No MQ4,
Qwen3.6 or long-generation measurements in this run.

## Follow-up: 300-token printing-press essay

Before the [split-KV correction](phase9-kv-parity.md), the 256-row
adaptive run matched M3 for 300/300 tokens. It recorded 281 AR cycles,
17 one-draft cycles and one two-draft cycle, with no drafts accepted.
Both baseline M4 references (256 and 65,536 rows) diverged from M3 at
token 61. The apparent 60/300 regression against baseline M4 was thus
agreement with M3 after the policy switched to AR. Neither the contextual
16,384 nor the 65,536 run paused; both matched the old M4 reference for
all 300 tokens. These runs generated different suffixes, so they cannot
measure the throughput effect of the pause policy on identical text.

## Corrected verification

With `5250f55` and the experimental sparse replay patch, M4 matched all
300 M3 essay tokens at each of `--draft-vocab 256`, `16384` and `65536`
with both FP16 and Q8 KV. The Q8 runs used a separate `--mode m3 --kv-q8`
reference. All six prompt top-64 KLD and maximum logit differences were
zero. These checks compare each cache format with its own reference.

The same build passed 34/34 CTests and the six frozen 512/2048/4096
Qwen4 and Qwen3.6 checks (384/384 tokens, zero prompt KLD). The long
MQ4/FP16 mixed test passed all four transition depths with zero KLD,
including rollback of a pooled block. Its separate contiguous-versus-
chunked long prefix matched 6/10. [Sparse replay](phase9-qsa.md) was
subsequently dropped after the performance comparison.
