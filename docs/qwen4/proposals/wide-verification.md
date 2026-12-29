# Twelve- and sixteen-row verification

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Verify longer forecasts in a single pass

On the [16 captured histories](draft-coverage.md#results-on-all-16-fixed-histories),
`3916e73` forecasts 139 blocks. Each still spends a median 27.79 ms
in eight-row table verification. Try sharing a traversal of the
target weights over 12 or 16 consecutive rows, using existing wide
projections. Extend a complete forecast by four tokens only when a
second forecast from the shifted prefix agrees on all three overlapping
tokens. Repeat once for 16 rows. Never consult unverified model output
when forming this prefix. Verify every proposed ID with the target.

| Allowed widths beyond eight | Original table passes | All table passes | Estimated saving, original / all |
|---|---:|---:|---:|
| 12 | 467→449 | 684→638 | 251 / 589 ms |
| 16 | 467→455 | 684→635 | 163 / 666 ms |
| 12 and 16 | 467→446 | 684→623 | 315 / 859 ms |

Optimized and sanitized replays agreed. With both widths, the
original five tables used 17 twelve-row and nine sixteen-row passes,
all full hits. Across all eight, one of 69 extended forecasts missed.
Code was unchanged. The estimates assume 36 and 42 ms respectively
for the wider passes; adding 4 ms to each leaves 211 and 583 ms
of savings. Timing must include graph creation, commit, rollback
and cache updates. Restrict the trial to dense positions with room
for the full pass and check partial acceptance, stops and slot reuse.

`aa585c1` implements both widths for dense single-request verification.
Only the target and its state capture widen. The neural drafter still
proposes at most seven IDs. The per-depth statistics grew to 16 entries
and prefix counters to 15, so rebuild all consumers of `GenerationResult`
with the corresponding header. The deferred sparse prompt backup still
starts after eight feature rows: it is live only past the dense boundary.

Compare the bounded history implementation with repeated full-history
forecasts at every position of the 16 captures using seven different
limits. Add three comparisons per randomized series over 50,000 series
with varying leading history, rounding, partial fields and corruption.
All 207,344 decisions and proposed IDs agreed under optimization and
ASan/UBSan, including 162 conflicting overlaps and 23,241 cases where
the next forecast declined. Check both output guards and the original
history on every call. These checks cover proposal construction only.

`aa585c1` passed 43 CTests, all 300 oracle IDs with zero top-k KL
and maximum error, 47 exact sweep rows, 104 prefill seeds, both
prefix replays, six prefill bounds and the four-slot scheduler test.
Three 196-cycle width-eight runs reproduced all 1,315 commits and
784 counts each. At 8,192 context, the cached check exercised 26
twelve-row and 45 sixteen-row passes on uncancelled requests,
including two rejected sixteen-row prefixes. Cancellation at outputs
110 and 233 and subsequent reuse reproduced the expected IDs. The
eight-row control never widened. These runs exclude timed comparisons.

At 2,304 context, run the sensor CSV prompt, reset, run a padded
version, reset and repeat the original. Do this separately with
8, 12 and 16 rows allowed. The six short runs matched all 512
saved IDs each. The padded prompt occupied 1,640 positions, so
664 generated tokens crossed into sparse attention and filled
the context exactly. Both wider runs matched all 664 IDs of the
eight-row run. Callbacks agreed with the returned tokens throughout.

| Row limit | Passes on 91-token prompt | Passes on padded prompt | Padded passes at 12 / 16 rows |
|---|---:|---:|---:|
| 8 | 67 | 86 | 0 / 0 |
| 12 | 52 | 76 | 19 / 0 |
| 16 | 46 | 73 | 3 / 12 |

The nine runs at `aa585c1` covered 5,064 outputs, 565 passes and
4,490 accepted proposals. Each reset restored the original pass
and acceptance counts. The padded reference checks consistency
between widths; it is not an independent logit oracle.

The manual regression from `73fc12d`, compiled against `aa585c1`,
reproduced all nine sets of pass and width counts. Four more calls
cancelled at 110 and 233 visible tokens with row limits 12 and 16.
The 13 calls covered 5,750 visible tokens and 651 passes, including
100 twelve-row and 50 sixteen-row passes. Callback prefixes matched
the eight-row reference. Verification can finish the current block
before cancellation, so its counters may include up to one block
minus one token beyond the visible prefix.

## Native timing of 12- and 16-row forecasts

Warm `3916e73` (A) and `aa585c1` (B) on all 16 prompts at 4,096
context without prefix caching. Run A/B/B/A with a fresh engine
per leg. Every leg matched all 8,192 reference IDs. Each build
repeated its pass, block and width counts from warmup. All six
legs had zero input blocks and major faults during generation.

| Native decode | A tok/s | B tok/s | Passes A / B | Saved ms by pair |
|---|---:|---:|---:|---:|
| Original tables | 200.494 | 205.319 | 465 / 444 | 299.7 / 299.2 |
| Eight tables | 214.271 | 225.612 | 682 / 621 | 960.3 / 957.9 |
| Original code | 135.447 | 135.416 | 781 / 781 | −9.8 / 1.1 |
| Eight code | 140.874 | 140.876 | 1,176 / 1,176 | −5.4 / 6.1 |

All 17 twelve-row and nine sixteen-row passes on the five original
tables matched through the last proposal. Conversion saved eight
passes, squares and cubes twelve, and Fibonacci one. Verification
saved 302 ms on average and drafting cost 3 ms more. Powers and
sensor records saved another 19 and 21 passes. Over all eight tables,
12 rows averaged 38.05 ms (23 passes per leg, no misses) and 16
averaged 40.99 ms (46 passes, one partial acceptance on sensor
records). None of the code requests widened.

## HTTP timing of 12- and 16-row forecasts

Compare the same `3916e73` (A) and `aa585c1` (B) over HTTP in
A/B/B/A order after a full warmup on each build. Both servers
allocated 24.88 GiB. All 336 replies reproduced the saved text.
Each leg generated 512 tokens per request with 511 timed commitments.

| HTTP decode | A tok/s | B tok/s | Passes A / B | Saved ms by pair |
|---|---:|---:|---:|---:|
| Original tables | 200.304 | 205.022 | 465 / 444 | 294.8 / 292.2 |
| Eight tables | 214.054 | 225.240 | 682 / 621 | 946.5 / 950.4 |
| Original records | 168.381 | 171.360 | 584 / 568 | 265.8 / 261.8 |
| Original code | 135.421 | 135.457 | 781 / 781 | 4.3 / 5.7 |
| Eight code | 140.827 | 140.843 | 1,176 / 1,176 | −0.2 / 6.8 |
| Original 50 | 112.415 | 112.683 | 9,935 / 9,898 | 547.5 / 533.8 |
| All 56 | 117.381 | 117.959 | 10,547 / 10,470 | 1,194.7 / 1,193.0 |

All six requests with fewer passes improved twice. On the five
original tables, 21 fewer passes saved 619 ms at the mean of the two
per-request pass costs. Higher cost per pass gave back 326 ms at the
mean pass count. The order CSV request alone went from 65 to 49
passes and 262.124 to 302.929 tok/s. It saved 263/262 ms, nearly
half the original panel gain. The four affected original prompts
together saved 559/554 ms. All eight coding prompts kept their counts.

No major faults occurred. The only timed read was 44 KiB during
decode on A1 request 6 (correlation and causation). This request
kept 209 passes throughout, with one fewer proposal in B2. Removing
it from all legs leaves 112.513→112.783 tok/s (+0.240%), saving
537/530 ms. The other 45 original prompts outside the four affected
requests lost 22/24 ms together.

The two B legs reached 112.689 and 112.677 tok/s on the original 50.
Both A legs also cleared 112. The table gain repeats across native
and HTTP runs. Confirm against Loom on the integrated build before
claiming parity.

## Integrated wider verification

`be6b126` combines the bounded forecasts from `d37eb89` with
`88933ff`. It passed all 43 CTests, the 300-token oracle with zero
top-k KL and maximum error, 47 exact sweeps, 104 prefill seeds,
both prefix checks, all six prefill bounds and the scheduler checks.
The cached cancellation and reuse runs, three width-eight repetitions
and nine context-boundary runs reproduced the earlier counts.

At 25.34 GiB the server reproduced the 200 frozen answers, stops
and token counts (87,513 inputs and 8,282 outputs). It took 2,461
passes and accepted 5,691 of 8,074 proposals. The 138 answers
shared with Loom took 514 passes and accepted 2,258 of 2,699.
Only C++ request 47 differed in counts from `e99f041`: 115 versus
127 passes. Its counts have varied between runs. Every request
matched the counts from `9575a1a` and `30d5b7a`. With 11,079,680
bytes read and no major faults, use this single run for correctness
only.

## Stream routed projections at twelve rows

`5383abf` applies the [sixteen-row policy](../../history/34-43-serving/phase43.md#gung-562-width-16-expert-locality)
to twelve rows: put groups for the same expert together, stream
gate/up inputs through registers and use 32-row down stripes. Saving
2 ms per pass would recover 34 ms on the original tables. Compare
against `d37eb89` in B/A/A/B order after a full warmup per build.

Both builds passed the GPU checks. The candidate matched the cached
and cancelled prefixes and all nine context runs. All six native
legs matched 8,192 IDs each. The candidate warmup used 190 passes
on the priority queue and read 920 input blocks on that prompt.
All four timed legs used 173 passes there, matched each other's
per-request pass and width counts and had zero reads and major faults.

| Native decode | Control | Trial | Saved ms by pair |
|---|---:|---:|---:|
| Twelve-row verification, 23 passes per leg | 38.028 ms/pass | 35.010 ms/pass | 69.6 / 69.2 |
| Original tables | 205.190 tok/s | 204.945 tok/s | −28.1 / −1.7 |
| Eight tables | 225.443 tok/s | 225.480 tok/s | −14.6 / 20.5 |
| Eight code | 140.563 tok/s | 140.842 tok/s | 50.4 / 64.9 |

The 17 twelve-row passes on the original tables saved 50.7/50.4 ms.
Squares and cubes accounted for 14 of them. Fibonacci lost 69 ms
in the first pair even though its single twelve-row pass saved 3 ms.
Amortization lost 64 ms in the second pair without a twelve-row
pass. No code prompt exercised the change. Keep the trial isolated:
the 7.94% reduction in twelve-row verification did not yield a
repeatable end-to-end gain. Measure four-slot costs separately before
using this result to price a wider essay cycle.

## Two isolated follow-ups for wider verification

At `00f4cbd`, extend the eight-row greedy head's exact screen to 12
and 16 queries. The mixed-bit filter reads 238.39 MB per pass versus
417.18 MB for dense Q6_K. At eight queries the measured screen took
1.214 ms including exact rescoring. The same WMMA instructions can
produce up to 16 dot products per column; additional scale operations
and a larger union of candidates can offset the savings. A local
Clang 18 gfx1100 compatibility build of the operator test emitted eight
static WMMA instructions per filter and no scratch at all three widths.
Ordinary eight-row essay cycles retain the same algorithm.

On gfx1151, `b775123` passed all 43 CTests including the Q6_K head
comparison, the 300-token oracle with zero top-k KL and maximum
error, 47 exact sweeps and 104 prefill seeds. Both `d37eb89` and
`b775123` reproduced the eight-row control. In the cached replay both
used 26 twelve-row and 45 sixteen-row passes on completed requests,
with zero and two partial acceptances respectively. They also matched
through cancellation at outputs 110 and 233 and subsequent reuse.
These checks establish correctness on the tested inputs. Measure
the cost of each width on the same histories in a separate timed run.

Separately, `0a58006` tries a wrapped additive sequence. If each term
is the sum of its two predecessors modulo a constant, every nonzero
difference between that sum and the observed term must equal the
modulus. Require at least seven terms, two wraps, agreement on all
observations and each value strictly below the modulus.

Optimized and ASan/UBSan tests agreed on 50,000 random sequences.
Of the 16 fixed histories only Fibonacci changed. All 44 changed
forecasts matched the reference, including overlapping starts.
On advancing replay, two more forecasts widened, reducing the pass
count from 119 to 117 and saving an estimated 34.6 ms at the costs
above. Keep this separate pending live results on the wider verifier.

---

[Previous: Formatted numbers and forecasts across lines](formatted-numbers.md) · [All chapters](../proposals.md) · [Next: Numeric extensions, repeated fragments and final blocks](extensions.md)
