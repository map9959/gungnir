# Phase 43: verification and proposal traffic

Baseline `727c6d2`, gfx1151, ROCm Clang 22 Release, original
Q4_K_XL and Q8_0 DFlash2 files, FP16 KV, greedy verification,
32 GiB cap and 2 GiB reserve. [Phase 42](phase42.md) identified
an extra 2.03 ms per pass on code and 2.25 ms on tables versus
Loom. The comparison includes both proposal and verification.

## Profile a sustained wide request

Use the CSV sensor prompt from [Phase 39](../../benchmarks/prompts/phase39-prompts.txt),
line 4. Run `gungnir-bench --model "$model" --dflash2 "$draft"
--prompt "$prompt" --max-tokens 512 --reps 1 --warmup 0 --spec-stats`
under separate `rocprofv3` trace and `FETCH_SIZE` runs. Both
used 65 eight-row passes and one four-row pass, 458 proposals
and 445 accepted. All 61,121 dispatches matched by ID, kernel
and grid. Exclude prefill and the four-row pass from target
measurements. Divide the draft filter by 66 calls.

| Kernel | ms/pass | Raw MB/pass |
|---|---:|---:|
| Q4_K gate/up | 5.327 | 492.52 |
| Q5_K gate/up | 4.365 | 452.18 |
| Q6_K down | 3.493 | 391.62 |
| Q5_K down | 2.009 | 191.03 |
| GDN input and attention QKV | 4.605 | 507.92 |
| Block output | 1.832 | 179.24 |
| Shared down | 0.306 | 32.89 |
| HC up | 1.145 | 101.02 |
| HC down | 1.015 | 94.65 |
| Four-bit target filter | 1.114 | 119.48 |
| Three-bit draft filter | 0.934 | 103.52 |

Raw MB are counter KiB × 1,024 / 10⁶. Do not interpret them as
physical bandwidth. Each GDN input consumes 26.88 MB in 120.37 µs
(223 GB/s of logical weights). Across each wide verification,
695 dispatches from embedding up to the deferred commit summed
to 28.63 ms of device work. Profiled elapsed times include tracing
overhead. Use unprofiled runs for throughput.

## Can the verifier drop low-confidence tail rows?

The four routed projections cost 15.19 ms/pass. Consider keeping
the eight-row dense kernels but omitting expert work for a suffix
of discarded proposals. Test the potential saving before adding
partial routing and rollback handling. Walk the [Phase 28](../27-33-drafting/phase28.md)
histories with [the Phase 41 replay](../../../bench/verification_cost.cpp).
For a seven-proposal block, stop before the first proposal in
positions five through seven whose cumulative confidence is below
the threshold. Advance through the actual accepted prefix plus one.
Charge the usual eight-row cost less 1.4 ms per removed row, an
estimate allowing for shared experts. Leave narrow blocks unchanged.
No MTP fallback, no overhead charged for changes in scheduling.

| Threshold | C++ | Scheduling | CSV reader | Tournament | Calendar | Book exchange |
|---|---:|---:|---:|---:|---:|---:|
| 0.1 | +0.04% | +0.07% | +0.03% | 0 | 0 | 0 |
| 0.2 | +0.30% | −1.02% | +0.30% | +0.13% | +0.04% | −0.87% |
| 0.3 | −0.96% | −0.46% | +1.33% | −0.38% | −0.32% | −0.81% |
| 0.4 | −1.39% | −1.79% | −0.98% | −0.44% | −0.92% | −0.74% |

At 0.1 the four held-out requests dropped only one row in total.
All four lost at every threshold from 0.4 to 0.7 in 0.1 steps.
Keep the existing verification widths.

## Adaptive DFlash2 draft filter

The seven mask rows scan a 206.60 MB filter on each block.
Among the 8,192 Phase 42 native output IDs on code and tables,
only three were at or above 98,304. The [Phase 31](../27-33-drafting/phase31.md)
unconditional prefix experiments lost coverage on other workloads.
Try narrowing only after 16 outputs, provided the most recent
32 or fewer all lie in the covered set. Check again after every
pass, including the target's bonus token.

`14033af` scores the first 98,304 IDs and the last 512 containing
control tokens. At 832 bytes per row, skipping 149,504 IDs
saves 124.39 MB per eligible block, about 0.56 ms at 220 GB/s.
Write sentinel IDs for skipped partitions so stale logits cannot
enter the candidate merge. Preserve the per-mask Q6_K rescore,
assisted selection, full target vocabulary and exact verification.
Test window boundaries, stale winners and control IDs separately.

### Native screen

Alternate code and table prompts as in Phase 42. Depth seven, 4,096
context, ignore EOS for 512 outputs per prompt. All 8,192 generated
IDs per leg matched A1. The candidate passed 43/43 CTests and the
300-token oracle with zero top-k KL and maximum absolute difference.

| tok/s | A1 | B1 | B2 | A2 | Pooled change |
|---|---:|---:|---:|---:|---:|
| Code | 133.10 | 135.00 | 135.42 | 132.99 | +1.63% |
| Tables | 195.77 | 199.81 | 200.31 | 195.64 | +2.23% |
| Combined | 158.46 | 161.14 | 161.59 | 158.34 | +1.87% |

Both builds took 3,778 passes across two legs. The priority queue
request remained on DFlash2 longer in B (110 and 117 blocks vs 60
in A), with 190 passes throughout. All other requests matched in
passes and DFlash2 blocks. Total draft intervals fell from 15.26 to
13.36 seconds. A CPU analysis of the earlier trace overlapped part
of this job. Treat these timings as a screen only. Use the separate
locked HTTP comparison for the decision.

### HTTP decision

**Keep the adaptive filter.** Start one fresh server per leg, context
4,096, with request statistics and automatic drafting. Warm up on
the usual essay, then issue all 50 [Phase 36](../../benchmarks/prompts/phase36-prompts.txt)
requests followed by the six [Phase 39](../../benchmarks/prompts/phase39-prompts.txt) additions.
Use the same client for both builds. Collect serialized content deltas
in memory and save after the timed request. Each of the 224 requests
passed the fixed-work checks (512 outputs, no cache hit, no retry).
Every delta sequence matched A1 byte for byte. These comparisons
do not repeat the separate natural-stop quality panel.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A / B |
|---|---:|---:|---:|---:|---:|
| Original code | 127.30 | 129.48 | 129.47 | 127.42 | 127.36 / 129.47 |
| Original tables | 184.55 | 188.93 | 188.88 | 184.40 | 184.47 / 188.90 |
| Records | 157.78 | 159.25 | 159.91 | 157.65 | 157.72 / 159.58 |
| Original 50 | 108.37 | 109.11 | 109.30 | 108.37 | 108.37 / 109.21 |
| Additional code | 142.85 | 146.34 | 146.64 | 142.97 | 142.91 / 146.49 |
| Additional tables | 217.52 | 222.28 | 222.45 | 217.61 | 217.57 / 222.37 |
| All 56 | 112.86 | 113.77 | 113.96 | 112.87 | 112.87 / 113.86 |

The candidate was faster on 45/56 prompts. The original panel gained
0.77%, with code up 1.66% and tables up 2.40%. Original tables used
944 total passes per build. Their draft intervals fell from 4.12 to
3.54 seconds and verification intervals from 23.46 to 23.39 seconds.
On code, passes rose from 1,598 to 1,602 but drafting fell from 5.88
to 5.21 seconds. European languages fell 79.00→78.87 tok/s and
non-Latin prose 77.773→77.765. The six faster additions change the
mix; the 112 tok/s goal still applies to the original 50.

### Fresh comparison with Loom 0.3.0

Run the retained solo engine against Loom on the same device in
Gungnir, Loom, Loom, Gungnir order. Repeat the 56 prompts and warmup,
thinking off. Follow [Phase 42](phase42.md#matched-verification-passes)
for proposal and pass accounting. Loom used `vision-mtp-32k` and
29,184 MiB. Gungnir used 4,096 context and reported 24.87 GiB allocated.
Loom's device-wide VRAM plus GTT sample peaked at 28.82 GiB. The
measurements have different scopes.

All 224 fixed samples passed. Prompt lengths matched on every
request, and both Gungnir legs reproduced the recorded content.
Loom may generate different text. Divide total tokens after the
first by summed HTTP decode seconds, including delivery.

| tok/s | G1 | L1 | L2 | G2 | Pooled G / L |
|---|---:|---:|---:|---:|---:|
| Code | 129.51 | 135.69 | 135.72 | 129.51 | 129.51 / 135.71 |
| Reasoning | 146.75 | 148.54 | 148.35 | 146.63 | 146.69 / 148.45 |
| Fiction | 87.95 | 89.06 | 88.93 | 87.90 | 87.92 / 88.99 |
| Non-Latin prose | 77.83 | 71.20 | 71.12 | 77.82 | 77.83 / 71.16 |
| Records | 160.34 | 166.06 | 165.58 | 160.32 | 160.33 / 165.82 |
| Explanation | 108.72 | 105.81 | 105.76 | 108.96 | 108.84 / 105.79 |
| Tables | 188.98 | 205.06 | 204.82 | 188.91 | 188.95 / 204.94 |
| European languages | 78.98 | 75.13 | 75.10 | 78.98 | 78.98 / 75.11 |
| Translation | 105.01 | 101.09 | 101.08 | 104.93 | 104.97 / 101.08 |
| Planning | 101.71 | 98.00 | 97.91 | 101.68 | 101.70 / 97.96 |
| Original 50 | 109.29 | 107.38 | 107.28 | 109.29 | 109.29 / 107.33 |
| Additional code | 146.70 | 149.57 | 149.54 | 146.61 | 146.65 / 149.56 |
| Additional tables | 222.62 | 230.92 | 230.96 | 222.54 | 222.58 / 230.94 |
| All 56 | 113.96 | 112.29 | 112.20 | 113.95 | 113.95 / 112.24 |

On the original 50, Gungnir won the same 29 prompts in both
comparisons. The +1.83% pooled lead depends on workload mix.
Non-Latin prose accounted for 6.15 of 8.55 seconds saved across
the two runs. Removing those five prompts leaves 114.43 vs 113.75
tok/s (+0.60%). The measured change due to the filter alone is
the +0.77% from the preceding comparison.

Code still trails by 4.57% even with fewer passes (1,602 vs 1,636):
each pass averaged 24.63 vs 23.02 ms. Tables trail by 7.80% on
944 vs 914 passes at 28.65 vs 27.28 ms. At unchanged yield, parity
requires saving another 1.12 ms per code pass and 2.24 ms per table
pass. Both additional groups also trail. Keep both tickets open.

### Complete answers

Repeat the [Phase 41 quality panel](phase41.md#natural-answers-gung-563)
in Gungnir, Loom, Loom, Gungnir order with thinking disabled. Each
fresh server answered all 200 requests over non-streaming HTTP.
Gungnir used 8,192 context and automatic drafting. All 800 responses
returned HTTP 200 and reproduced their respective Phase 41 content,
stop reason, prompt length and completion length. The original grades
therefore still apply: 158/200 vs 151/200, with a one-sided 95% upper
deficit bound of 2.60 percentage points. This repeats the same items
and supplies no additional independent quality samples.

Summed client seconds were 104.614, 101.722, 101.667 and 104.536.
Including prefill and each answer's own output length (8,282 vs
8,850 tokens per panel), **Gungnir took 2.83% longer**. Averaging
the two runs for each prompt, Gungnir finished first on 36/200.
It finished first in both pairs on 33, Loom on 162.

| Workload | Prompts | Mean summed seconds G / L | Faster on G |
|---|---:|---:|---:|
| Code | 30 | 16.28 / 15.98 | 7 |
| Repair | 20 | 12.15 / 13.48 | 3 |
| Math | 25 | 4.84 / 5.79 | 8 |
| Logic | 20 | 2.58 / 2.19 | 1 |
| Structured | 25 | 3.91 / 3.55 | 0 |
| Multilingual | 25 | 2.75 / 2.73 | 6 |
| Retrieval | 20 | 26.57 / 23.20 | 0 |
| Conversation | 15 | 2.15 / 1.85 | 0 |
| Writing | 20 | 33.34 / 32.91 | 11 |

Retrieval accounts for 3.37 seconds of the overall 2.88-second
deficit. Gungnir spent 25.46 seconds on prefill for 75,708 retrieval
input tokens and generated only 140 tokens. Even eliminating decode
would leave Gungnir behind on retrieval. The other 180 prompts took
78.01 vs 78.49 seconds in total, with substantial per-prompt variation.

For a diagnostic that holds answer length and content constant, select
the 138 prompts where the two engines returned identical text. These
include all 20 retrieval prompts. The two engines generated 2,872 tokens
each on this subset. Gungnir took 52.22 seconds vs Loom's 47.04. On the
53 prompts with different output lengths, Gungnir generated 568 fewer
tokens and took 49.75 vs 52.20 seconds. The remaining nine had equal
length but different text. The text-matched subset is selected after
generation and favors short answers; keep the full panel as the primary
comparison.

## GUNG-562: width-16 expert locality

[Phase 42](phase42.md) now reaches 16 rows regularly on concurrent
tables. [The route census](../19-21-projections/phase21-461.md) found 19% of logical
expert bytes repeated across split groups at 16 rows. Four-consumer
groups from the same expert can be far apart in the grid. In the
[Phase 30 replay](../27-33-drafting/phase30.md), gate/up and down together took
19.28 ms per 16-row pass. A 5% saving would recover 0.96 ms.

Trial `743b763` applies the existing eight-row scheduling and
streaming kernels to 16 rows. One atomic reservation per expert
keeps up to four groups contiguous. Stream gate/up via registers
instead of staging the activations in LDS, and use 32-row down
stripes. Keep the original token/rank destinations, integer dot
products and ordered FP32 reductions. Leave other widths alone.
Extend GPU tests through 16 consumers and check that the final
partial group follows its full groups.

Repeat the Phase 42 comparison with the automatic scheduler on
both sides. Separate timestamped essays from fixed prompts. Use
the [four-prompt client](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
to reproduce the latter without modifying the benchmark source.

| Group | Windows/build | Baseline mean (range) tok/s | Candidate mean (range) tok/s | First text ms, A / B |
|---|---:|---:|---:|---:|
| Essays | 10 | 220.88 (216.89–227.77) | 220.33 (216.19–226.74) | 219.95 / 220.11 |
| Tables | 4 | 266.19 (265.26–267.39) | 282.35 (280.88–283.53) | 299.36 / 299.65 |
| Code | 4 | 219.56 (219.02–219.99) | 219.56 (218.86–220.05) | 220.77 / 220.93 |
| Additional tables | 4 | 287.96 (286.87–289.18) | 308.12 (306.84–309.21) | 304.67 / 304.22 |
| Additional code | 4 | 240.64 (239.07–241.91) | 242.50 (241.17–244.82) | 221.94 / 223.29 |

**Keep the 16-row change.** The table groups gained 6.07% and 7.00%
over Phase 42 in this comparison, with both pairs positive. The
changing essay test did not reach 16 rows. Essay throughput per
stream was 52.55–59.09 vs 53.06–57.66 tok/s. The aggregate ranges
overlap and the 230 tok/s mean remains open.

All 208 timed streams completed 400 tokens. Code streams had
388–400 events with the same counts by prompt across legs. All
servers reported 23.91 GiB at startup. No scheduler errors or
cancellations were logged. All 6,400 native output IDs matched
the prior references. `gungnir-batch-test "$model" --four --mtp`
reported zero maximum KL and absolute error, infinite SNR, and
zero AR KL after seven rejected spans. The combined engine passed
43/43 CTests and matched 716/716 oracle tokens on the essay, code,
JSON, reasoning and 16K fixtures with zero top-k KL and maximum
absolute difference.

## GUNG-570: cold retrieval prefill

At 3,235 rows, a trace of one synthetic prefill and one output
shows 142 ms in 40 wide Q8 input projections, 105 ms in 80 HC
combines and 110 ms in HC up/down. The long path amortizes weight
conversion over the entire grid and fuses the routed residual
update. Test these kernels at 2,048–3,839 rows. A 15% reduction
in those three groups alone would save about 54 ms per 3,235-row
request. Preserve the two-chunk merge threshold and routed tile
size. Check exact logits and continuations across both boundaries.

Baseline `5ee2c31`, `gungnir-bench --model "$model" --dflash2 "$draft"
--ctx 8192 --prompt-tokens 3235 --max-tokens 1 --reps 1 --warmup 0`.
The kernel trace and separate `FETCH_SIZE` run matched all 6,732
dispatch IDs, names and grids. Raw fetch counts for the groups above
were 21.11 GB, 5.36 GB and 7.78 GB respectively. The standalone
routed expert combine accounted for another 32 ms and 2.65 GB.
Exclude MTP head preparation at initialization from prefill costs.

The trial uses the existing packed dense, HC and shared expert
projections with fused routed HC updates. Keep the 160-row routed
tiles at 3,840 and the larger chunk merge at 7,936. At the new lower
bound, the 4,096 floats per token in the consumed GDN Z buffer
provide 32 MiB for the 16 MiB expanded output matrix. No persistent
weight copy is needed.

### Boundary checks

Trial `1e49f3d` passed 43/43 CTests including exact, finite projection
comparisons at 2,048, 2,135 and 3,235 rows. The five oracle checks
matched 716/716 greedy IDs with zero top-k KL and maximum absolute
difference. Run `gungnir-batch-test "$model" --prefill-bounds --long`
both with and without `--mtp`. Serial vs paired prefill and subsequent
generation agreed at 2 × 1,024 rows in a 2,048-row arena and 2 ×
1,920 rows in a 4,096-row arena. A four-stream fixed table smoke run
completed 400/400 tokens per stream.

For a cross-build check, use the `Shelf` fixture from
[`prefix_boundaries.cpp`](../../../bench/prefix_boundaries.cpp) with
12,288 context, prefix caching off and a 65,536-row draft prefix.
Take the first 2,047, 2,048, 2,049, 2,135, 2,560, 3,072, 3,235,
3,839, 3,840, 6,144, 7,935 and 7,936 tokens. Save the control's entire
`eval_last_logits` row and 16 greedy IDs from `generate_m4` ignoring
EOS for each length. Check against MTP depth three and separately
DFlash2 depth seven. All 24 rows matched exactly and were finite;
all 384 continuation IDs matched. The last three lengths exercise
partial second chunks and the merge boundary.

### Paired timings

**Keep packed prefill from 2,048 rows.** Run A1/B1/B2/A2 under the
benchmark lock. Each fresh server received the 20 retrieval prompts
in order, without a session key. All 80 requests reproduced the
original answer, stop reason and usage. Every leg took 35 decode
cycles and reported 24.97 GiB allocated at startup.

| Summed HTTP seconds | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 2,134–2,136 tokens | 4.050 | 3.709 | 3.717 | 4.055 |
| 3,234–3,236 | 5.891 | 5.288 | 5.293 | 5.905 |
| 4,334–4,336 | 7.179 | 7.185 | 7.182 | 7.196 |
| 5,434–5,436 | 9.127 | 9.128 | 9.130 | 9.147 |
| All 20 | 26.247 | 25.310 | 25.321 | 26.303 |

The ten affected requests won both pairs, 9.951→9.004 seconds
combined (−9.52%). The longer prompts retain the same 4,096-row
first chunk and short remainder. Across all 20, client time fell
3.65% (26.275→25.316 seconds) and internal prefill fell from 25.175
to 24.212 seconds. Compare within this experiment: starting with
retrieval changes the preceding workload relative to the full panel.

Repeat the native boundary checks in the same build order. Time only
`eval_last_logits`, including a cold prefill on each call. These are
the two-run means; the last columns show the change in elapsed time.

| Tokens | DFlash2 ms A / B | DFlash2 | Plain MTP |
|---:|---:|---:|---:|
| 2,047 | 669 / 669 | +0.14% | +0.07% |
| 2,048 | 662 / 584 | −11.84% | −12.37% |
| 2,049 | 668 / 593 | −11.11% | −11.16% |
| 2,135 | 712 / 639 | −10.33% | −10.58% |
| 2,560 | 865 / 756 | −12.64% | −12.86% |
| 3,072 | 1,014 / 887 | −12.57% | −12.99% |
| 3,235 | 1,072 / 952 | −11.23% | −11.87% |
| 3,839 | 1,283 / 1,115 | −13.11% | −13.29% |
| 3,840 | 1,099 / 1,099 | −0.03% | −0.05% |
| 6,144 | 1,889 / 1,812 | −4.05% | −4.42% |
| 7,935 | 2,518 / 2,351 | −6.64% | −6.95% |
| 7,936 | 2,333 / 2,335 | +0.08% | −0.12% |

### Where identical answers take longer

On the integrated engine, replay the 138 text-matched prompts in
their original order with streaming and usage enabled. Run Gungnir,
Loom, Loom, Gungnir. Time from the HTTP call to the first nonempty
content delta, then from that arrival through HTTP completion.
This includes request handling, tokenization and delivery. The
second interval includes the stop decision, even for a one-token
answer. Require a natural stop, reassemble the content deltas and
compare the result and both usage counts to the frozen response.
All 552 streams passed. Loom reported zero cached tokens; Gungnir
omitted the count and ran without prefix caching.

| Input tokens | n | First text s G / L | Remaining s G / L | Total s G / L |
|---|---:|---:|---:|---:|
| Up to 64 | 73 | 6.00 / 5.74 | 3.56 / 3.34 | 9.55 / 9.07 |
| 65–2,047 | 45 | 5.37 / 4.79 | 10.71 / 10.06 | 16.08 / 14.85 |
| 2,134–2,136 | 5 | 3.49 / 3.33 | 0.26 / 0.19 | 3.75 / 3.53 |
| 3,234–3,236 | 5 | 5.12 / 4.68 | 0.24 / 0.23 | 5.35 / 4.91 |
| 4,334–4,336 | 5 | 7.07 / 6.40 | 0.24 / 0.25 | 7.31 / 6.64 |
| 5,434–5,436 | 5 | 8.87 / 7.83 | 0.32 / 0.28 | 9.19 / 8.11 |
| Total | 138 | 35.91 / 32.77 | 15.32 / 14.34 | 51.23 / 47.11 |

Average the summed seconds over two runs per engine. **First text
accounted for 76.2% of the 4.12-second difference.** Gungnir was
faster to first text on 2/138 and to completion on 10/138. The
median paired first-text penalty was 5.03 ms. The ten longest
requests contributed 1.70 seconds of first-text delay. On retrieval
alone Gungnir reported 24.49 seconds in prefill vs 24.54 seconds
to first text. Profile the 4,096-row chunk and its remainder
separately before changing either schedule. The earlier
[rechunking test](phase41.md#checkpoint-profiling-gung-565) found
that short tails can change logits.

### Final natural-answer comparison

Repeat the full 200-prompt non-streaming comparison with the packed
prefill change. Exclude two incomplete runs: Loom closed the warmup
connection after reporting ready, before any timed Loom request.
The completed Gungnir legs in those runs took 102.969 and 103.472
seconds. Restart in Loom, Gungnir, Gungnir, Loom order and allow
15 instead of five seconds from Loom readiness to its warmup.
Retain the same preset, 29,184 MiB budget and prompts. Peak sampled
device-wide VRAM plus GTT during the two Loom legs was 29.33 GiB.

| Summed HTTP seconds | L1 | G1 | G2 | L2 | Mean G / L |
|---|---:|---:|---:|---:|---:|
| All 200 | 102.521 | 104.798 | 102.979 | 102.851 | 103.89 / 102.69 |
| Retrieval | 23.182 | 25.597 | 25.577 | 23.248 | 25.59 / 23.22 |

All 800 answers again matched their graded Phase 41 content, finish
reason and token counts. The scores remain 158/200 vs 151/200.
Gungnir took **1.17% longer** overall. It finished first on 37/200
by mean time, 34 in both pairs; Loom won both pairs on 160. The
second pair was only 0.128 seconds apart over the entire panel.
Use the separate retrieval ABBA above to isolate the prefill change.

The same 138 prompts had identical answers across engines. Their
non-streaming totals were 51.26 vs 47.23 seconds (+8.54%). The 53
with different lengths took 50.02 vs 52.99 seconds, favoring the
shorter Gungnir responses. The other nine took 2.61 vs 2.47 seconds.
The 50-prompt fixed-work decode advantage does not establish faster
complete answers. Code, tables and steady four-stream essays also
remain below their respective throughput goals.

Continue with [Qwen4 experiments after Phase 43](../../qwen4/README.md)
for the follow-up measurements and decisions by task.
