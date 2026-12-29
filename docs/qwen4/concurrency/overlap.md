# Integrated HTTP throughput and the cost of extra predictions

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## Four-stream HTTP with the combined solo forecasts (`bc68b54`)

The [combined build](../comparison/integrated.md#combined-forecast-and-fallback-checks-at-bc68b54)
keeps the 65,536-ID compact MTP prefix at four slots. Start two
fresh servers with four predictors, up to 16 rows and 1,024 context.
Run three warmups, five changing essay windows and two windows per
structured group on each. Report the arithmetic mean of the overlap
rates. This measures the current level; the changes since `e905d06`
affect solo decoding.

| Workload | Windows | Server 1 | Server 2 | Mean tok/s | Range | Mean first text ms |
|---|---:|---:|---:|---:|---:|---:|
| Changing essays | 10 | 222.096 | 221.477 | 221.786 | 219.208–223.894 | 207.89 |
| Tables | 4 | 282.513 | 282.333 | 282.423 | 281.600–283.426 | 276.31 |
| Code | 4 | 219.310 | 219.046 | 219.178 | 217.796–220.296 | 209.80 |
| Additional tables | 4 | 308.631 | 310.294 | 309.462 | 307.195–313.392 | 279.60 |
| Additional code | 4 | 243.794 | 241.440 | 242.617 | 240.484–246.655 | 211.23 |

All 104 timed streams completed 400 tokens without errors or
cancellations. Essay streams produced 400 events each. Structured
event counts matched the earlier compact controls. Both servers
allocated 23.91 GiB. Essay rates by client averaged 54.49, 55.61,
55.40 and 55.34 tok/s; individual streams ranged from 53.17 to 58.01.
First text by client averaged 166.34, 233.00, 215.97 and 216.23 ms.

Including tails, the 40 essay streams accepted 6,271/9,792 proposals
over 9,689 slot steps at 29.850 ms/step. No window reached 230 tok/s.
At unchanged yield the 8.214 tok/s gap corresponds to roughly
1.066 ms/step, using the ratio of the overlap rates.

### Release the CPU during the middle of verification

The [blocking wait test](span-reservation.md#cpu-waiting-during-verification) changed
all synchronizations and lost 0.86 ms/cycle. In `b9f3b63`, change
only dense four-slot verification with two rows per slot. After
submitting the graph, query the stream. If still busy, let the host
sleep for two thirds of the previous readback interval, capped at
18 ms. Skip pauses below 2 ms. Keep the usual result copy and fence.
This tests whether reducing host CPU use frees enough of the shared
power budget to improve throughput without delaying completion.

Compare `bc68b54` (A) with B in A/B/B/A order, ROCm Clang 22
Release on gfx1151. Three CTests passed, along with 300 oracle
tokens at zero top-k KL and maximum error, scheduler, cancellation,
slot reuse, swapped histories and mixed slots. Every 96-cycle run
matched all IDs and counts, 650 commits on printing press and 630
on lighthouse. Omit the first repetition per process. The 16 timed
repetitions had zero storage reads and major faults.

| Essay | A median ms/cycle [range] | B median ms/cycle [range] | Throughput change by pair | User CPU seconds A / B |
|---|---:|---:|---:|---:|
| Printing press | 29.168 [29.098–29.266] | 29.163 [29.127–29.211] | +0.064% / −0.004% | 12.22 / 6.92 |
| Lighthouse | 28.898 [28.848–28.937] | 28.879 [28.827–28.946] | +0.056% / +0.032% | 12.10 / 6.70 |

CPU times cover the whole process, including loading and warmup.
System CPU time averaged 9.46 / 9.38 s and 9.47 / 9.77 s. Mean
cycle time fell by just 9 and 13 µs against the 1,066 µs gap.
Keep the normal fence. The split printing press pairs and small
effect do not justify an HTTP comparison.

### Estimate the value of partially filled verification tiles

The [earlier allocation replay](verification-width.md#redistribute-rows-when-choosing-between-eight-and-twelve)
filled every available row. Instead allow zero, one or two proposals
per stream, keeping all four anchors. Assume the dense paths can
use the next full tile and the routed kernels can skip unused rows.
Test savings of 1.00 and 1.37 ms per skipped row. The latter is an
optimistic one eighth of the [profiled routed kernel time](span-reservation.md#can-an-eight-row-verifier-skip-expert-work-on-uncertain-proposals).
Cap the saving above eight rows at one quarter of the measured tile
cost difference after subtracting 0.972 ms for the second round.

Price one millisecond at 0.23 tokens. Rank the first choices and
the two-step probability products, then take the prefix maximizing
expected hits minus this time charge. Check the result against
exhaustive enumeration, up to 81 layouts. Carry the original 3.25
first-round threshold forward unchanged. Also try always taking a
second round. Neither rule can consult that round before paying for it.

Estimate acceptance separately from the [older changing-prompt
captures](../../history/22-23-fusion/phase23-494.md#cost-and-observed-survival) using ten
equal-width probability bins and one pseudocount for each outcome.
Use 2,474/3,787 first hits from depth one and 947/1,765 conditional
second hits from depth three. On the separate 3,200 fixed starts,
the mean squared error for first and joint hit predictions fell
from 0.203 to 0.167 on printing press and 0.205 to 0.158 on
lighthouse. Optimized and sanitized C++ agreed throughout.

| Score and allocation | Printing press | Lighthouse |
|---|---:|---:|
| Raw, threshold, 1.00 ms | +1.02% | −0.51% |
| Raw, threshold, 1.37 ms | +1.59% | +0.80% |
| Calibrated, threshold, full tiles only | +1.58% | +1.12% |
| Calibrated, threshold, 1.00 ms | +2.71% | +0.47% |
| Calibrated, threshold, 1.37 ms | +2.66% | +1.66% |
| Calibrated, always two rounds, 1.37 ms | +3.18% | +1.86% |

These are advancing replay estimates at the [twelve-row routing
costs](verification-width.md#cost-of-routing-and-screening-at-four-slots). The last rule
needed 53 and 57 layouts, exceeding the 32-entry graph cache, even
before considering other batch sizes. Adding the separate screening
savings optimistically raised printing press to +4.20% but dropped
lighthouse to +1.10%. With the threshold, those estimates were
+3.56% and +1.93%. Neither accounts for mask handling, selection,
graph capture or changes to predictor state. The changing essay
goal requires +3.70%. Skip a live scheduler change on this evidence.

### Predict the value of another draft round

Use the earlier changing prompts to estimate how the next proposal's
confidence depends on the current one. Split at 0.25, 0.50, 0.75, 0.90,
0.99 and 0.999 to distinguish the high-confidence tail. The first
bin above 0.90 had 523/711 first hits, compared with 847/857 above
0.999. Use the same smoothing and conditional hit counts as above,
plus 450/947 third hits. Count 2,829 first-to-second and 2,828
second-to-third transitions, including proposals that later missed.

For each possible set of four next scores, find the best allocation
at 0.230 tokens/ms. Weight its value by the product of the four
conditional bin frequencies. Launch the next round only when that
average beats the current choice by more than the cost of the round.
The decision sees only scores already computed. Check the allocation
at each visited start against exhaustive enumeration. Both C++ builds
(optimized and ASan/UBSan) agreed.

Use the [measured costs](verification-width.md#cost-of-routing-and-screening-at-four-slots)
for eight rows, twelve with streamed routing, and sixteen with exact
screening. Charge 0.972 ms per extra round, subtracting the rounds
already included in the wider timings. These estimates assume each
width gets its faster dispatch in one build. Fill each tile. Compare
equal spans, moving at most one row between slots, and unrestricted
allocation. One transfer needs only 27 possible layouts: three equal
widths and 12 donor/recipient pairs at each of eight and twelve rows.

| Allowed choices | Printing press | Lighthouse | Distinct layouts used |
|---|---:|---:|---:|
| Equal spans | +2.34% | +0.05% | 3 / 3 |
| One transfer | +3.38% | +1.99% | 27 / 27 |
| Unrestricted, two rounds maximum | +1.56% | +1.39% | 20 / 18 |
| Unrestricted, three rounds maximum | +2.62% | +2.50% | 41 / 36 |

The one-transfer rule needed 166 / 162 second rounds and 53 / 35
third rounds. In a sensitivity check, charge 50 µs per round for
selection and 150 µs per unequal eight-row step for losing packed KV
catch-up. Recompute the choices with these charges. Gains fall to
2.17% and 0.71%. These charges are assumptions. Even without them,
the unrestricted three-round rule requires more than the 32 cached
graphs and falls short of the changing essay goal. Leave drafting
and scheduling unchanged.

### Does an extra hit save a later pass?

Taking an extra token now can move the next anchor past an easy
prediction. To estimate the cost of this shift, compute the number
of ordinary one-draft steps remaining from each position in each
400-position capture. For position `i` this is one plus the remaining
steps from `i+2` on a hit or `i+1` on a miss. For each reachable
first or second hit at starts 0–396, compare the remaining steps
before and after accepting that hit. Check each difference by walking
both continuations forward. Of 1,779 hits on printing press, 1,022
saved a step. On lighthouse, 931 of 1,537 saved a step.

Use only the **other** essay to estimate savings from the two
confidence bins. Count a miss as zero, value a saved step at
`1 + 2474/3787` tokens and include 24 observations at the earlier
calibrated hit rate as a prior per bin pair. Also test a simpler rule:
weight the first hit by that same step value minus the estimated
probability of a hit at the next anchor, using second-round confidence
as a proxy. Keep the ordinary joint estimate for the second hit.

Use the [expected gain from another round](#predict-the-value-of-another-draft-round)
to decide whether to pay for round two. Compare each possible
allocation to keeping one proposal per slot at the same scores.
The choices are the 19 eight-row layouts with at most two proposals
per slot and the equal twelve-row layout. Check every selected layout
by exhaustive enumeration. Optimized and sanitized replays agreed.

| Estimated change from ordinary eight rows | Printing press | Lighthouse |
|---|---:|---:|
| Calibrated hits | +1.56% | +1.39% |
| Discount easy next anchors | +2.67% | +0.99% |
| Saved steps estimated on the other essay | +2.94% | +1.16% |

Even with free selection, neither alternative improved on the earlier
rule on lighthouse. With 50 µs per round and 150 µs per unequal
eight-row catch-up, the last rule projected +2.00% and +1.56%.
It took 169 and 158 second rounds and widened 64 and 42 times.
The estimates depend on the captured histories and the assumed
round costs. Keep one proposal per slot on these workloads.

---

[Previous: Independent DFlash2 histories and the row budget](draft-histories.md) · [All chapters](../concurrency.md) · [Next: Expert scheduling and adjacent Q4_K loads](expert-layout.md)
