# Vocabulary coverage and verification width

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## Scan a larger draft vocabulary at four slots

In the [fixed essay captures](expert-traffic.md#rescore-compact-mtp-candidates-at-width-eight),
119 of the 132 targets outside the compact vocabulary fell in
`[65536, 98304)`. Full Q6_K recovered 65 of those 119. At `d56ef1a`,
use the existing mixed-bit bank to scan 98,304 IDs on four dense
two-row spans. Rescore 192 candidates and all 276 controls per slot
using Q6_K. This changes draft selection. The target continues to
verify against the entire vocabulary.

Compare against `e99f041` in A/B/B/A order at 1,024 context. Both
passed 43 CTests, the 300-token oracle with zero top-k KL and maximum
error, 47 exact sweeps and 104 prefill seeds. The new GPU test checks
slot independence, both cutoffs, ties, control IDs, scratch guards
and all gathered scores against dense Q6_K. Swapped histories, mixed
MTP slots, cancellation and reuse passed.

Run 220 eight-row cycles per repetition with fixed prefixes. Exclude
the first repetition of each process. Each timed repetition matched
the frozen greedy prefixes and repeated its build's commit counts.
Warmups incurred storage reads. All 16 timed repetitions had zero
reads and major faults.

| Fixed essay | A1 | B1 | B2 | A2 | Mean tok/s A / B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Printing press | 225.33 | 226.40 | 227.27 | 224.98 | 225.16 / 226.84 | +0.75% |
| Lighthouse | 216.21 | 219.75 | 220.12 | 216.57 | 216.39 / 219.94 | +1.64% |

Estimate prefix winners using the full Q6_K winner if covered and
the compact Q6_K winner otherwise. Advance each history independently.
Optimized and sanitized replays agreed on all 1,840 control counts
and on the analysis of both 880-decision candidate runs.

| Essay | Commits A / estimate / B | New range hits at B starts | Cycle ms A / B |
|---|---:|---:|---:|
| Printing press | 1,471 / 1,486 / 1,485 | 16 / 30 | 29.697 / 29.757 |
| Lighthouse | 1,423 / 1,444 / 1,447 | 23 / 34 | 29.892 / 29.906 |

At the candidate's starting positions, the new head gained 23 hits
and lost 15 against the compact head on printing press. It gained
34 and lost five on lighthouse. Those differences do not directly
predict total commits because each hit changes the next start.
More commits per cycle covered the additional 61 and 13 µs per
cycle respectively. The two fixed essays averaged 220.77→223.39
tok/s (+1.18%).

### Changing HTTP essays with the larger vocabulary

Compare `e99f041` (A) and `d56ef1a` (B) with four slots and 1,024
context. Both servers allocated 23.91 GiB. After three essay warmups
per leg, all 208 timed streams completed 400 tokens without errors
or cancellations. Every essay delivered 400 events. Event counts
for the fixed requests matched across builds. Average the individual
four-stream overlap rates, giving each window equal weight.

| Mean tok/s | Windows per build | A1 | B1 | B2 | A2 | A / B | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Changing essays | 10 | 220.90 | 222.63 | 221.75 | 220.43 | 220.67 / 222.19 | +0.69% |
| Tables | 4 | 281.49 | 278.35 | 280.58 | 281.83 | 281.66 / 279.46 | −0.78% |
| Code | 4 | 217.72 | 223.92 | 224.88 | 218.97 | 218.34 / 224.40 | +2.77% |
| Additional tables | 4 | 307.59 | 307.12 | 309.27 | 308.78 | 308.19 / 308.19 | +0.002% |
| Additional code | 4 | 243.55 | 248.91 | 246.88 | 245.00 | 244.27 / 247.89 | +1.48% |

Essay windows ranged from 217.14 to 225.98 tok/s on A (median
219.88) and 215.87 to 227.62 on B (median 223.30). Mean time to the
first event fell from 211.0 to 206.9 ms. Across 40 timed essay
streams per build, A accepted 6,265 of 9,843 proposals and B accepted
6,292 of 9,761. Summed decode time including tails fell from 290.252
to 288.657 slot-seconds. There were 9,695 versus 9,668 slot steps
at 29.938 versus 29.857 ms each. Only one of the 27 steps saved
came from the second pair. Timestamps vary between essay requests.

The first table group lost nine accepted proposals in each pair.
Across both pairs, prompts of length 63, 66, 70 and 78 lost eight,
four and seven hits and gained one, respectively. All reached 16
rows. Time per step fell slightly (41.766→41.730 ms); the extra
18 steps explain the loss. The two code groups saved 85 and 129
steps. These are concurrent controls; the single-request table and
code comparisons use a different draft path.

Carry the wider vocabulary forward for integrated testing. The
essay gain repeated in both pairs, though the mean remains 7.81
tok/s below the goal. At unchanged output per step, reaching 230
would require about 1.01 ms less per 29.86 ms step.

### Combined four-slot HTTP check at `746376c`

Compare `e905d06` (A) against `746376c` (B) in A/B/B/A order.
Both include wider forecasts and full-vocabulary fallback for solo
requests. B also uses the 98,304-ID draft scan at four slots.
Keep the same changing essay windows, structured groups and warmups.
All 208 timed streams completed 400 tokens without cancellation or
error. Every essay produced 400 events and fixed request event counts
matched across legs. Each server allocated 23.91 GiB.

| Mean overlap tok/s | A1 | B1 | B2 | A2 | A / B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Changing essays | 219.15 | 221.04 | 220.12 | 220.84 | 220.00 / 220.58 | +0.26% |
| Tables | 280.86 | 281.33 | 280.20 | 283.47 | 282.16 / 280.77 | −0.50% |
| Code | 217.39 | 223.79 | 224.83 | 219.53 | 218.46 / 224.31 | +2.68% |
| Additional tables | 308.60 | 308.80 | 309.73 | 308.86 | 308.73 / 309.26 | +0.17% |
| Additional code | 242.16 | 245.55 | 247.80 | 243.51 | 242.84 / 246.67 | +1.58% |

Each build contributed ten essay windows and four per fixed group.
Essay windows ranged from 217.03 to 225.48 on A and 217.40 to
223.90 on B. Per-stream rates ranged from 52.30 to 57.89 and 52.82
to 57.57 tok/s. First event times averaged 207.91 and 207.93 ms.
The four clients on B averaged 54.50, 55.07, 54.67 and 55.56 tok/s.

Including tails, accepted proposals rose from 6,216/9,853 to
6,281/9,835 across 40 timed essay streams per build. The 65 fewer
slot steps saved an estimated 1.95 slot-seconds at A's rate, but
mean time per step rose from 29.928 to 30.028 ms, costing 0.97
slot-seconds. The first pair saved 57 steps and the second only
eight. The first table group lost 12 and 16 acceptances; both
code groups gained in both pairs.

The essay pairs split. The 220.58 tok/s mean leaves 9.42 tok/s
to reach 230, equivalent to about 1.23 ms per step at unchanged
yield. Keep the broader four-slot scan isolated pending stronger
evidence. The [matched natural answers](../comparison/draft-precision.md#non-streaming-completion-at-746376c)
exercise the solo path.

## Select a common width from the four current proposals

The [earlier confidence tests](../../history/19-21-projections/phase21-470.md) allowed many different
span layouts. Here keep four equal spans, either two or three rows
each. If routing and screening bring twelve rows below 37 ms, test
whether the **current** four first probabilities are enough to select
the extra round. A second threshold on the sum of the four two-step
probability products can still cancel a wider verification after
paying for the second round. The measured four-slot draft graph
took 0.972 ms. At 36 ms, twelve rows have to recover roughly 1.5
additional tokens per pass. Compare to eight rows at 29.44 ms.

Use the [historical three-round lighthouse log](../../history/22-23-fusion/phase23-494.md)
as a preliminary screen. Check all 2,831 first, 2,829 second and
2,828 third proposals against the accepted prefixes and next anchors.
Remove the four incomplete cycles. Select thresholds in increments
of 0.25 on the first three groups (526 cycles); apply them unchanged
to the last group (178 cycles). Count commits at the original starts.
Pay 0.972 ms for a discarded second round and ignore the cost of
collecting scores, synchronization and graph capture. Optimized and
sanitized C++ replays agreed.

| Assumed twelve-row ms | First sum / product sum | Last group second rounds / wide passes | Extra hits | Estimated rate change, first three / last |
|---|---:|---:|---:|---:|
| 35 | 3 / 2 | 118 / 108 | 176 | +2.96% / +3.17% |
| 36 | 3.25 / 2.25 | 78 / 67 | 121 | +1.54% / +1.70% |
| 37 | 3.5 / 2.75 | 46 / 28 | 58 | +0.62% / +0.61% |
| 38 | 3.5 / 2.75 | 46 / 28 | 58 | +0.15% / +0.09% |

At 36 ms, using only the first threshold gives +1.26% / +1.24%;
always widening loses 1.37% / 1.22%. At the earlier 39.8 ms cost
the best rule never widens. For sixteen rows at an assumed 42 ms,
thresholds 3.5 / 3 yield +0.56% / +1.38%, broadening only 15 passes
in the last group. These are estimates on fixed starts. Check the
rules on advancing histories before any scheduler change. Use a
separate diagnostic build to record three proposals and probabilities
at every anchor. Require the ordinary one-proposal replay to match
the fixed controls, then check the effect of the changed starts on
both essays and price the extra rounds with measured width costs.

### Measured width costs and advancing replay

Capture all three proposals, their probabilities and the verified
prefix at each of 400 positions in four slots per essay. Commit
only one token per slot in the diagnostic. All 3,200 anchors, first
choices, first target IDs and second target IDs matched the earlier
captures. The ordinary eight-row run reproduced all 1,840 control
counts. Printing press matched through proposals one, two and three
at 1,128, 666 and 382 starts respectively. Lighthouse matched at
1,003, 548 and 282.

Measure `d37eb89` without instrumentation for 96 cycles at each
width. Discard a full first repetition and average the next two.
Both timed repetitions reproduced the same counts and frozen greedy
prefixes with zero reads and major faults.

| Essay | Rows | Commits | ms/cycle | Mean tok/s | Replay commits |
|---|---:|---:|---:|---:|---:|
| Printing press | 8 | 650 | 29.176 | 232.07 | 650 |
| Printing press | 12 | 801 | 38.995 | 213.97 | 802 |
| Printing press | 16 | 870 | 42.139 | 215.08 | 878 |
| Lighthouse | 8 | 630 | 28.881 | 227.23 | 630 |
| Lighthouse | 12 | 725 | 39.030 | 193.51 | 732 |
| Lighthouse | 16 | 769 | 41.399 | 193.49 | 767 |

Replay advances each slot by its own predicted count. At the actual
starts instead, twelve-row counts differed on 11/384 and 10/384
decisions; sixteen-row counts differed on 22/384 and 15/384.
Eight-row counts matched throughout. A real wider span can retain
MTP keys from speculative hidden states where the one-token capture
uses verified states. Treat changing-width estimates as approximate
even though all greedy IDs match.

Apply the previous thresholds unchanged until any slot reaches
position 399. Charge 0.972 ms for a discarded second round. Both
optimized and sanitized runs agreed. The 3.25 / 2.25 rule widened
99 of 207 cycles on printing press and 75 of 221 on lighthouse.
Break-even costs were 36.60 and 35.40 ms. At the measured costs
the modeled changes were −3.38% and −3.80%. The stricter 3.5 / 2.75
rule also lost on both (−0.98% and −1.92%). Sixteen rows at 3.5 / 3
gave +1.28% and −0.52%. These estimates omit the cost of collecting
confidence and selecting the graph. Keep the existing automatic
policy. Check whether faster routing and screening can bring
twelve-row costs below both break-even points.

### Cost of routing and screening at four slots

Repeat the 96-cycle measurements on the same histories for
[streamed expert routing and exact screening](../proposals/wide-verification.md#stream-routed-projections-at-twelve-rows)
separately. All IDs and counts matched `d37eb89` at each width.
Exclude repetition zero. The 24 timed repetitions had zero reads
and major faults. Use these costs for replay only; the builds ran
separately from the control.

| Build | Essay | 8 rows ms | 12 rows ms | 16 rows ms | Estimated change at 3.25 / 2.25 |
|---|---|---:|---:|---:|---:|
| Routing `5383abf` | Printing press | 29.185 | 36.242 | 41.792 | +0.53% |
| Routing `5383abf` | Lighthouse | 28.874 | 35.914 | 41.366 | −0.56% |
| Screening `b775123` | Printing press | 29.184 | 38.455 | 41.243 | −2.62% |
| Screening `b775123` | Lighthouse | 28.909 | 38.180 | 41.021 | −2.90% |

Routing crossed the twelve-row threshold on printing press only.
Assuming both savings add and holding the original eight-row cost
fixed gives 35.70 and 35.06 ms at twelve rows. The same advancing
replay estimates +1.32% and +0.37%, falling to +1.01% and +0.05%
with 100 µs of selection overhead per cycle. Optimized and sanitized
replays agreed. These estimates use the compact predictor histories.
Keep the scheduler unchanged. Neither isolated result justifies a
changing-essay HTTP run for this policy.

### Reassign the same eight rows on advancing histories

The [earlier transfer test](../../history/22-23-fusion/phase23-494.md#row-allocation-replay)
ranked drafts on fixed cycle starts. Repeat its choices on the new
traces, advancing each slot by its own accepted prefix plus the bonus.
Keep the four anchors. Use the recorded first probability and the
product of first and second probabilities to rank proposals. Compare
three rules without tuning on these essays:

* **Single transfer:** when the first probabilities span at least
  0.45, compute a second round for the strongest slot and all others
  at or above 0.80. Transfer at most one row at a margin above 0.30.
* **Best four:** compute both rounds and keep the four highest scores,
  taking each slot's first choice before its second. Check the sum
  against a full sort at every step.
* **Two transfers:** keep the same 0.30 margin and allow two disjoint
  transfers. Skip round two if even a perfect second probability could
  not clear the margin.

Charge 0.972 ms per second round. Assume no additional cost for
selection, graph changes or catch-up. Compare with the compact
eight-row controls above. Optimized and sanitized replays agreed.

| Essay | Rule | Commits / cycles | Second rounds | Transfers | Hits gained / lost at visited starts | Yield change | Estimated rate change |
|---|---|---:|---:|---:|---:|---:|---:|
| Printing press | Single transfer | 1,553 / 226 | 106 | 90 | 61 / 22 | +2.48% | +0.91% |
| Printing press | Best four | 1,573 / 225 | 225 | 280 | 169 / 114 | +4.27% | +0.90% |
| Printing press | Two transfers | 1,552 / 223 | 163 | 145 | 101 / 42 | +3.80% | +1.33% |
| Lighthouse | Single transfer | 1,537 / 231 | 138 | 121 | 83 / 27 | +2.40% | +0.38% |
| Lighthouse | Best four | 1,582 / 234 | 234 | 290 | 173 / 87 | +4.04% | +0.66% |
| Lighthouse | Two transfers | 1,527 / 229 | 177 | 162 | 103 / 34 | +2.62% | +0.02% |

Best four used all 19 possible layouts on both essays. At the modeled
round cost, it leaves 272 and 196 µs per cycle for all other overhead
before losing to the compact control. The broader vocabulary already
gained 1.64% on the fixed lighthouse essay. These compact traces do
not predict how a broader second round would rank the choices. Leave
the scheduler unchanged.

### Redistribute rows when choosing between eight and twelve

At the [measured routing costs](#cost-of-routing-and-screening-at-four-slots),
four more target rows cost 6.09 and 6.06 ms after paying for a second
round. At 230 tok/s that requires about 1.4 extra commits. Keep the
3.25 first-probability gate. Once the second round has run, try
recovering its cost even on cycles that stay narrow:

* Rank chains by their probability products, keeping every anchor.
  At eight rows, allow a second proposal to replace a weak first.
  At twelve, allow a third to replace a weak second. Alternatively
  use another first choice from the eight captured chunk winners,
  multiplying the first probability by the exponential of the score
  difference. Such a sibling can only recover a first miss.
* Compare the earlier 2.25 second gate with selecting twelve when
  its predicted extra hits cover the target cost at 230 tok/s.
  For third proposals charge the third round even on narrow passes
  if the decision uses its scores. Charge 0.972 ms per extra round.
  Ignore selection, graph capture and branch-state costs.

Advance the same two histories until one cursor reaches 399. Search
all valid allocations, either permitting one transfer or unrestricted
transfers. Unrestricted scores agreed with sorting the individual
probabilities. Optimized and sanitized C++ agreed. Estimated throughput
changes relative to ordinary eight-row verification, one transfer:

| Twelve-row choice | Gate | Printing press | Lighthouse |
|---|---|---:|---:|
| Third proposal | 2.25 | +1.03% | −0.61% |
| Third proposal | Marginal cost | −0.20% | −1.21% |
| Sibling | 2.25 | +0.87% | −1.01% |
| Sibling | Marginal cost | +1.44% | +0.20% |

The last rule recovered six first misses on each essay in 19 and 11
attempts. It left only 64 µs per lighthouse cycle for all omitted
costs. Unrestricted transfers did no better on lighthouse. Even with
the estimated additive screening savings, the best lighthouse gain
was 1.31%, below the 1.64% measured with the broader vocabulary alone.
Skip a live implementation. These are compact-history estimates;
no timing or branch-specific state is inferred from sibling matches.

---

[Previous: Proposal reuse, reranking and paired recurrence](proposal-reuse.md) · [All chapters](../concurrency.md) · [Next: Independent DFlash2 histories and the row budget](draft-histories.md)
