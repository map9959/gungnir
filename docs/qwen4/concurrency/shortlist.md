# Two-bit shortlisting and early rejection

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## Two-bit shortlisting for four dense MTP proposals

Revisit the [3,200 forced starts](expert-traffic.md#rescore-compact-mtp-candidates-at-width-eight).
Keep the compact Q4_0 winner unless the highest Q6_K score across
the **full** vocabulary belongs to `[65536, 98304)`. This swaps
37 predictions on printing press (26 hits gained, two displaced)
and 42 on lighthouse (39 gained, none displaced). The optimized
and ASan/UBSan replays agreed and reproduced all 1,840 ordinary
per-slot counts. Stop when one cursor reaches 399:

| Essay | Compact commits / cycles | Estimate | Yield gain | Extra time allowed at 29 ms/cycle |
|---|---:|---:|---:|---:|
| Printing press | 1,569 / 234 | 1,570 / 231 | +1.36% | 395 µs |
| Lighthouse | 1,579 / 243 | 1,565 / 238 | +1.20% | 347 µs |

The full draft traversal would cost too much. At `c423c9f`, scan
98,304 rows at two bits per weight plus a scale byte per 32 weights
(56.62 MB). Each slot nominates one ID per 256 rows. Score those
384 candidates and all 276 controls with Q6_K. Also score the
compact subset with Q4_0. Use the Q6_K winner when it lies in the
added range, otherwise the Q4_0 winner. Either ranking can miss
the winner of an exhaustive scan. The target still verifies over
all 248,320 IDs. The optional bank respects the memory cap and
reserve; without it the ordinary compact scan runs.

### Native comparison at `c423c9f`

Compare against `bc68b54` in A/B/B/A order on gfx1151, ROCm Clang
22 Release. Three CTests passed, including independent Q6_K and Q4_0
rescoring checks, both vocabulary cutoffs, controls, ties, scratch
guards and different slot inputs. The 300-token oracle matched at
zero top-k KL and maximum error. Stalled-reader cancellation, reuse,
swapped histories and mixed slots passed.

Each process ran 220 eight-row cycles three times at 1,024 context.
Every greedy prefix matched the frozen walk. Each build repeated
its own counts across all six runs per essay. Discard repetition
zero. The 16 timed repetitions had zero reads and major faults.

| Fixed essay | Commits A / B | Mean ms/cycle A / B | Median tok/s A [range] | Median tok/s B [range] | Mean tok/s change by pair |
|---|---:|---:|---:|---:|---:|
| Printing press | 1,471 / 1,493 | 29.653 / 29.591 | 225.494 [225.445–225.509] | 229.415 [229.064–229.459] | +1.749%, +1.668% |
| Lighthouse | 1,423 / 1,442 | 29.733 / 29.797 | 217.531 [217.385–217.713] | 219.970 [219.951–220.007] | +1.129%, +1.109% |

Mean throughput improved 1.709% and 1.119%. At 220 cycles the
predicted and observed commit totals agreed, though the paths
differed. At the candidate's visited positions it gained three hits
and lost eight relative to the estimate on printing press, gained
seven and lost six on lighthouse. None of the losses came from
the added vocabulary range. Optimized and sanitized C++ replays
agreed. Check changing HTTP prompts and structured responses next.

### Changing HTTP essays at `c423c9f`

Use the [same changing essay and structured groups](overlap.md#four-stream-http-with-the-combined-solo-forecasts-bc68b54)
in A/B/B/A order. Keep the ordinary client for essays. For the fixed
requests also save each nonempty serialized text delta, in client
order, after timing. All 128 timed fixed responses matched within
and across builds, including the text, 51,200 tokens in 50,984
events, and per-request prompt counts.

| Mean overlap tok/s | A1 | B1 | B2 | A2 | Mean A / B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Essays, all usage-valid windows | 220.32 | 223.32 | 221.87 | 217.98 | 219.15 / 222.60 | +1.57% |
| Tables | 280.78 | 280.62 | 281.85 | 279.74 | 280.26 / 281.23 | +0.35% |
| Code | 220.02 | 221.37 | 224.54 | 218.87 | 219.45 / 222.96 | +1.60% |
| Additional tables | 306.32 | 309.45 | 309.84 | 309.35 | 307.84 / 309.65 | +0.59% |
| Additional code | 246.43 | 238.50 | 237.80 | 241.13 | 243.78 / 238.15 | −2.31% |

All 80 timed essay streams completed 400 tokens without cancellation
or server error. **The stricter event check failed.** B1 repetition
two, client four, had 398 nonempty events. The other 79 streams
had 400 each. The [client](../../../bench/concurrent_window.hpp) prorates
reported tokens over nonempty events. The server can buffer text;
the essay log cannot establish why those two events were absent.
Excluding repetition two in all four legs gives 218.975 / 222.444
tok/s (+1.584%, pairs +1.200% and +1.972%). Retain both summaries
as diagnostics.

Across ten essay windows per build, ranges were 215.89–224.92 and
219.46–227.26, medians 219.62 and 221.95. First text averaged 207.37
and 207.68 ms. Including tails, accepted proposals rose from
6,199/9,867 to 6,267/9,761 and mean time per slot step fell from
29.914 to 29.709 ms. Allocation rose from 23.91 to 23.96 GiB.
All legs had zero major faults; essay reads including warmups were
221 / 179 / 165 / 137 MB.

Keep this build isolated. It missed 230 and lost both additional
code pairs. In that group all four legs reached 16 rows, but B
drafted 3,626 tokens versus A's 3,953, accepted 3,070 versus 3,265
and needed 195 more slot steps. The logs do not identify the exact
switch positions.

### How much routed work could early rejection save?

For each of the [five HTTP routing captures](../../history/24-26-accuracy/phase25-519.md#gateup-q4_k-24-layers),
remove every possible subset of the four proposal rows while retaining
all four anchors. Recount consumers by expert and form groups of up
to four. Check against an independent row mask over all 12,800
assignments. The unmodified maps have 6,578 distinct layer/expert
pairs across the captures, forming 7,049 groups. Removing one row
often leaves another consumer of the same weights.

Apply the frequency of each four-slot miss mask in the 220-cycle
`c423c9f` runs: 267 rejected proposals on printing press and 318 on
lighthouse. Assume every miss can be detected at the indicated layer
for free. Scale the [10.951 ms of routed projections](span-reservation.md#can-an-eight-row-verifier-skip-expert-work-on-uncertain-proposals)
by the fraction of groups eliminated in subsequent layers, or by
the fraction of distinct experts eliminated. The routing captures
come from other requests, so these are estimates of average savings.
Optimized and sanitized replays agreed.

| After layer | Press µs/cycle, groups / experts | Lighthouse µs/cycle, groups / experts |
|---|---:|---:|
| 8 | 845 / 704 | 1,014 / 848 |
| 16 | 621 / 507 | 747 / 613 |
| 24 | 414 / 332 | 499 / 402 |
| 32 | 209 / 165 | 251 / 199 |

At 222.599 tok/s and 29.709 ms per slot step, reaching 230 at the
same yield requires about 956 µs per step. Even the layer-eight
group estimate on lighthouse leaves only 58 µs for detection and
masking before accounting for lost hits.

### Test intermediate scores on the two-bit shortlist

Instrument `c423c9f` to run the final HC mix on a snapshot after
layers 8, 16, 24 and 32. Score the 660 draft candidates per anchor
with Q6_K at each point and after layer 40. Always finish verification,
then commit only the anchor. Three focused CTests, the 300-token
zero-KL oracle and the batch checks passed with instrumentation off.
With it enabled, both 400-position walks matched all 3,200 frozen
anchors and target IDs. Check the bonus following every reachable
hit, the winner reconstructed from both draft rankings, candidate
ranges and the final
layer ranking wherever the target was present (1,520 and 1,484
starts). Advancing replay reproduced all 1,760 commit counts per
build across both essays. Optimized and ASan/UBSan results agreed.

Let `gap` be the highest other intermediate score minus the proposal
score, and `lead` the proposal's advantage over the best alternative
under the Q6_K **draft** scores. Drop the proposal when
`gap − w × lead > t`. At each layer select `w` from 0, 0.25, 0.5, 1
and 2 and `t` from 0 to 12 in steps of 0.25 on printing press.
Price removed groups as above, charge nothing for detection, and
advance until a cursor reaches 399. Apply the selected rule unchanged
to lighthouse. Baselines were 1,564 commits / 230 cycles and
1,557 / 237, priced at 29.591 and 29.797 ms/cycle respectively.

| Layer | w / t | Press modeled gain | Lighthouse drops / hits lost | Lighthouse modeled gain |
|---|---:|---:|---:|---:|
| 8 | 0.25 / 8 | +0.011% | 5 / 2 | −0.083% |
| 16 | 0 / 8.75 | +0.022% | 5 / 4 | −0.169% |
| 24 | 2 / 5 | +0.031% | 8 / 2 | −0.223% |
| 32 | 2 / 9.5 | +0.033% | 15 / 2 | +0.034% |

**Reject early masking.** At layer 32 only 10 µs per cycle remain
on lighthouse, before the extra HC mix, scoring and mask handling.
The diagnostic did not time these operations.

Also regroup the 98,304 draft IDs into buckets by `(id / 16) % 384`
instead of `id / 256`, preserving original-ID ties and all controls.
Among all 1,600 starts the change gained six and lost seven hits on
printing press, and gained 17 and lost 11 on lighthouse. Advancing
yield changed by −0.178% and +0.129%. Keep consecutive buckets.

### A second proposal from the same stream without a second MTP round

Try moving a single weak first proposal's row to another slot.
Instead of [widening the tile](../../history/19-21-projections/phase21-470.md#scratch-designs), keep
eight total rows. Within each slot look for the longest match to the
suffix ending in its anchor and proposed ID. Allow matches as short
as the proposed ID alone. Choose the most frequent observed successor,
breaking equal counts by latest occurrence. An independent search
checked every continuation. Only the slot's own verified output is
available to the lookup.

On one essay estimate first-hit rates in five equal bins of Q6_K
draft probability over the 660 candidates. Estimate two-hit rates
also separating one-ID from longer matches, and ambiguous from unique
successors observed once or repeatedly. Add one observation of
each outcome per bin. On the other essay take the largest positive
difference between two-hit and displaced first-hit probability.
Swap essays and repeat, advancing each slot after every decision.

| Selection | Press transfers, hits gained / lost | Press yield change | Lighthouse transfers, hits gained / lost | Lighthouse yield change |
|---|---:|---:|---:|---:|
| Estimated rates | 1, 0 / 0 | 0 | 33, 6 / 13 | −0.62% |
| Perfect knowledge of continuation hits | 37, 37 / 19 | +1.18% | 26, 26 / 9 | +1.11% |
| Also require a known first miss | 26, 26 / 0 | +1.82% | 20, 20 / 0 | +1.54% |

The two hindsight checks use greedy choices at each step. Even with
no charge for selection or extra KV work, the usable policy lost
yield on lighthouse. Both optimized and sanitized replays agreed.
Skip a live implementation.

---

[Previous: Expert scheduling and adjacent Q4_K loads](expert-layout.md) · [All chapters](../concurrency.md) · [Next: Coding regressions and conditional shortlisting](conditional-shortlist.md)
