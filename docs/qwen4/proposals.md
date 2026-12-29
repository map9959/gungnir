# Reusing DFlash2 predictions after a rejection (GUNG-559, GUNG-560)

**Reject this approach on the archived traces.** A rejected proposal
sometimes has the verified replacement among its 16 candidates.
The selector can then recompute the next three choices using that
replacement, without another draft network pass. Even when those
choices are accurate, spending a four-row verification on them can
displace a more productive eight-row pass.

## CPU replay

Use the [all-position histories](../history/27-33-drafting/phase28.md#method), the assisted
selector and [historical cycle costs](../history/34-43-serving/phase41.md#verification-cost-gung-564).
At a rejection at mask `r` (one-based), require `r + 3` to fit the
available mask limit and locate the corrected anchor in mask `r`.
Starting with its index, select each of the next three candidates by
`unary + delta[predecessor]`, breaking ties by smaller ID. Use the
product of their three top-16 softmax probabilities for admission.
Only the corrected anchor is known at admission. Score subsequent IDs
against the reference after this decision.

On admission, verify all three proposals, advance by one plus the
accepted prefix, then resume normal drafting. Never chain two reused
blocks. Charge 25.645 ms less 3.75 ms per reused block, approximating
the [table drafting interval](../history/34-43-serving/phase43.md#http-decision) of 3.54 s
across 944 passes. Charge nothing for storing or reranking the
candidates. Exclude MTP fallback as in the original cost replay.

| Minimum probability | First six: modeled tok/s change | Last four: reused blocks | Accepted proposals | Total passes | Modeled tok/s change |
|---:|---:|---:|---:|---:|---:|
| Control | — | 0 | — | 650 | — |
| 0 | −3.57% | 198 | 211 | 713 | −5.01% |
| 0.25 | −1.45% | 108 | 172 | 696 | −3.68% |
| 0.50 | −0.32% | 46 | 100 | 673 | −1.72% |
| 0.75 | −0.34% | 20 | 47 | 659 | −0.48% |
| 0.90 | −0.19% | 9 | 20 | 655 | −0.41% |
| 0.95 | −0.18% | 5 | 11 | 652 | −0.14% |
| 0.99 | −0.17% | 0 | 0 | 650 | 0% |

The best break-even saving among rules that actually reused a block
on the last four prompts was 7.85 ms per reuse (threshold 0.75).
These are C++ CSV, tournament, Python calendar and book exchange
histories. The estimates do not establish live code or table throughput.

## Confidence before the MTP vote

The [sensor trace](../history/34-43-serving/phase43.md#profile-a-sustained-wide-request) spent
0.353 ms per pass in the 27 dispatches immediately before selector
execution, including the MTP vote. Replay the same histories using
the unassisted first mask when its top-16 probability exceeds a
threshold. Otherwise average both logits as usual. Recompute every
following mask from the resulting predecessor and advance by the
accepted prefix plus one. Deduct 0.345 ms per omitted vote and charge
0.040 ms per pass for a preliminary decision and readback. Keep KV
updates in both cases. These are estimates, excluding MTP fallback.

| Threshold | First six: change | Last four: votes skipped | Last four: passes | Last four: change |
|---|---:|---:|---:|---:|
| Always assist | — | 0 | 650 | — |
| 0.99 | +0.08% | 161 | 650 | +0.18% |
| 0.95 | +0.20% | 239 | 649 | +0.42% |
| 0.90 | +0.06% | 285 | 649 | +0.49% |
| 0.80 | −0.02% | 345 | 649 | +0.58% |
| 0.50 | −1.21% | 516 | 659 | −0.49% |
| Never assist | −3.74% | 672 | 674 | −1.66% |

In the last row the simulation still charges the preliminary check
and skips it only for the voting count at depth zero. The best
threshold on the first six changed two decisions on the last four.
The limited potential gain depends on an unmeasured extra host
synchronization. Keep assistance enabled on the existing dense path.

## Size the draft filter to the recent vocabulary

The [adaptive filter](../history/34-43-serving/phase43.md#adaptive-dflash2-draft-filter)
still reads 82 MB per covered pass. In the archived native ID streams,
six of eight table requests have at least 370 positions with all 32
recent IDs below 16,384. A 16,384-ID prefix can save another 68 MB or
0.31 ms per such pass. Test rounding the highest recent ordinary ID up
to a whole 2,048-ID partition with a floor of 16,384. Keep the original
full-vocabulary fallback on exclusions and retain all control IDs.

In native ABBA on the [16 alternating prompts](../history/34-43-serving/phase43.md#native-screen),
this raised total code passes from 2,388 to 2,436 and table passes from
1,388 to 1,400. Pooled rates changed from 133.34 to 132.82 and 198.45
to 200.10 tok/s respectively. Reject this general rule. Test requiring
64 consecutive covered outputs before using a fixed 16,384-ID prefix.
Seven table streams had such runs, while none of the eight code streams
did. All other requests retain the baseline filter.

The 64-token rule passed 43/43 CTests and the 300-token oracle with
zero top-k KL and maximum error. All 8,192 native IDs per leg matched.
Compare the same 16 prompts in ABBA order against `ec14d85`.

| Native tok/s | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Code | 135.295 | 135.357 | 134.875 | 135.285 |
| Tables | 200.036 | 201.414 | 201.024 | 200.095 |
| Both | 161.416 | 161.907 | 161.436 | 161.428 |

The number of verification passes was identical on every prompt
across all four legs. Total draft intervals fell from 13.37 to 13.12
seconds. The table gain was 0.58%; code varied by −0.13%.

### HTTP comparison

**Keep the 64-token rule for its table improvement.** Repeat the
[fixed-work HTTP comparison](../history/34-43-serving/phase43.md#http-decision) against
`ec14d85`. All 224 requests passed, with identical content deltas,
512 outputs each and no major decode faults. Original tables needed
472 passes per leg and additions 222. Summed draft time across the
two legs fell from 3.548 to 3.425 seconds on original tables and
1.680 to 1.554 seconds on the additions. Seven of eight table prompts
improved in both pairs. The remaining prompt lacked a 64-token run
in the native sample.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A / B |
|---|---:|---:|---:|---:|---:|
| Original tables | 188.47 | 189.46 | 189.69 | 188.72 | 188.60 / 189.58 |
| Additional tables | 222.21 | 224.21 | 223.68 | 222.28 | 222.25 / 223.94 |
| Original code | 129.51 | 128.72 | 129.41 | 129.42 | 129.47 / 129.07 |
| Additional code | 146.50 | 146.41 | 145.66 | 146.46 | 146.48 / 146.04 |
| Original 50 | 106.33 | 109.04 | 109.20 | 109.21 | 107.75 / 109.12 |
| All 56 | 111.07 | 113.72 | 113.84 | 113.86 | 112.45 / 113.78 |

Code took 801 and 394 passes per leg on the two groups. The small
regression (about 0.3%) includes 110 ms more verification in B1 than
A1 on original code and 55 ms more in B2 than A2 on the additions.
In the remaining 40 prompts, verification alone took 180.71 s on
A1 versus 174.47, 174.20 and 174.08 s on the following legs. The
overall change reversed between pairs. Do not attribute the pooled
panel gain to the smaller filter. Both code and tables remain below
the [matched Loom rates](../history/34-43-serving/phase43.md#fresh-comparison-with-loom-030).

## MTP cache updates during assisted decoding

In the [512-token sensor trace](../history/34-43-serving/phase43.md#profile-a-sustained-wide-request)
the Q5_K HC down, embedding/hidden projection and KV pair in the MTP
update took 119, 98 and 60 µs per pass. Raw fetch was 0.80, 3.01 and
0.75 MB. Most launches have only one 16-row tile, and each wave loads
a Q5_K header eight times. Load one 256-element block at a time,
decode its eight groups in registers and preserve the 16-wide WMMA
accumulation order. Saving half the interval would recover about
0.14 ms per assisted pass without skipping a vote.

Test this change alone against `e2fc372` in the same native ABBA.
All 43 CTests and the 300-token oracle passed with zero top-k KL
and maximum error. Each leg matched the 8,192 saved IDs. The
priority queue request used 189 passes in A2 versus 190 in all
other legs. All remaining pass counts matched.

| Native | A1 | B1 | B2 | A2 | Pooled change |
|---|---:|---:|---:|---:|---:|
| Code tok/s | 134.88 | 136.05 | 135.69 | 135.07 | +0.66% |
| Tables tok/s | 199.81 | 201.34 | 201.07 | 199.95 | +0.66% |
| All 16 tok/s | 161.05 | 162.37 | 162.03 | 161.23 | +0.66% |
| Draft ms | 6,683 | 6,458 | 6,448 | 6,694 | −3.52% |

The integration shares the fragment exchange and output handling
with the [Q8 path](latency.md#short-q8-projections). Check
both against the original 64×64 WMMA reference at 1, 16, 17, 53
and 64 input rows and 260 output channels, including a partial
16-channel tile.

## Stop proposals on natural answers

In the first Gungnir leg of the [matched natural panel](../history/34-43-serving/phase43.md#final-natural-answer-comparison),
42 one-pass answers had two to four output IDs including the stop,
with at least as many accepted proposals as output IDs. Twenty of
these used seven proposals, costing 32–37 ms after prefill. The
target row preceding a proposed stop already predicts the stop or
its correction. Try verifying through that preceding row only when
this gives one to four rows. Leave the expensive five- to seven-row
shapes alone. At 6 ms saved per occurrence these 42 answers alone
could save 0.25 s. Keep exact target verification and all fixed-length
requests that ignore stops unchanged.

**Keep the shorter verification.** In adaptive depth-seven generation
with natural stopping, a stop at proposal 1–4 ends the input tile
just before that proposal. The target still chooses the emitted ID.
If an earlier proposal fails, publish the usual correction instead.
If the stop itself is wrong, the bonus prediction supplies the next
anchor. The CPU test covers all 64 combinations of depth and first
stop offset from zero through seven.

Compare against `0325986` on gfx1151, ROCm Clang 22 Release, the
original model and drafter, FP16 KV, 8,192 context, automatic
drafting, no cache keys and thinking off. The candidate passed
43/43 CTests and the 300-token oracle with zero top-k KL and maximum
error. All 800 non-streaming replies reproduced Gungnir's frozen
content, natural stop and usage (87,513 prompt and 8,282 output
tokens per leg). Each request took the same number of verification
passes across the four legs, 2,456 per panel.

| Complete HTTP seconds | n | A1 | B1 | B2 | A2 | B faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| Fewer proposals | 139 | 50.050 | 48.768 | 48.768 | 49.895 | 137 |
| Unchanged proposal count | 61 | 52.446 | 51.923 | 51.913 | 51.972 | 47 |
| Total | 200 | 102.496 | 100.691 | 100.681 | 101.866 | 184 |

Summed time fell 102.181→100.686 s (−1.46%). The 139 affected
requests used 4,235→3,647 proposals and saved 1.204 s on average
per panel, with 1.182 s less in verification. Avoid attributing
the remaining 0.291 s on unchanged requests to trimming. The 138
answers shared with Loom took 50.319→49.418 s. Both arms here used
Gungnir. See the [separate Loom comparison](comparison.md#cold-chunk-merge-and-natural-stops-73fea66)
for the integrated result.

## Compact Q6_K rescoring after vocabulary filtering

The [sensor trace](../history/34-43-serving/phase43.md#profile-a-sustained-wide-request)
spent 0.117 ms and 13.84 raw MB per pass on the 14,336-row gather.
Even after narrowing the draft filter, the gather still maps inactive
partitions to row zero. Try gathering only the active prefix and a
final 32-row tile per mask containing the control partition. This
leaves 5,600 rows at 98,304 IDs and 1,120 at 16,384. Restore scores
to their original slots before the top-16 merge.

The trial on `f692274` passed 43/43 CTests, including synthetic
gather and restore checks, and 300/300 oracle tokens with zero
top-k KL and maximum error. Repeat the [native comparison](../history/34-43-serving/phase43.md#native-screen)
against `0325986`. At 4,096 context the later cold chunk merge is
inactive. All 8,192 IDs per leg matched. Every leg took 1,195 code
passes and 694 table passes, including 353 and 498 depth-seven
blocks. B1 used one more DFlash2 block on the priority queue request.

| Native | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Code tok/s | 135.985 | 135.652 | 135.927 | 135.900 |
| Tables tok/s | 202.415 | 202.372 | 202.514 | 202.304 |
| All 16 tok/s | 162.679 | 162.427 | 162.670 | 162.583 |
| Draft ms | 6,316 | 6,267 | 6,268 | 6,322 |

**Reject the compact gather.** Drafting saved 51.6 ms per panel
on average, about 31 µs per DFlash2 block. End-to-end differences
reversed between pairs on both workloads. Pooled throughput changed
by −0.11% on code and +0.04% on tables (−0.05% combined).

## Voting with the previous block

Instead of bypassing the next draft, use a previous shortlist to
break close decisions in the new block. In the [assisted replay](../history/34-43-serving/phase41.md#verification-cost-gung-564),
align overlapping masks by absolute position. When the current
predecessor (verified anchor or current pick) appears on the earlier
shortlist, use its index to recompute the earlier mask's scores.
This also works when the anchor corrected a rejected proposal.
Use only the immediate preceding block; advance each policy
independently. No MTP fallback or extra cost for the vote.

On the first six histories, test averaging the distributions with
weights ⅛, ¼ or ½ on the older vote, adding its probability times
a coefficient to each logit, or adding that coefficient just to its
winner. Use coefficients −½, −¼, ⅛, ¼, ½ and 1. Limit changes to
one, three or all overlapping masks and compare preserving the
original peak confidence with recomputing it after adjustment.

The best training rate rose 0.28% (1,243→1,239 passes) by adding
0.5 to the old winner's logit wherever available and retaining the
current peak confidence from before the adjustment. On the last
four histories this rule changed 22 verified proposal sequences.
At those visited anchors and selected depths it gained 10 prefix
hits but displaced 14. Passes rose 650→652 with 128 wide in each
walk. Modeled rates changed −0.85%, +0.12%, +0.05% and −0.46%
respectively (−0.30% pooled). **Reject the extra vote.**

## Numeric continuation from completed lines

Can a repeated record bypass the neural draft pass? At every possible
seven-proposal start in each [native ID stream](../history/34-43-serving/phase43.md#native-screen),
inspect only output through the anchor. Split the previous four to
eight lines into runs of decimal digits and individual non-digit IDs.
Require equal field counts. Match literal tokens on the last four rows,
and extrapolate digit runs when the last three values or finite
differences agree (through order four). Respect a partially emitted
number. Decline if the next seven tokens cannot be forecast within
the line. Use subsequent IDs only to score each forecast.

| Work | Starts offering seven | All seven correct | Fewer than four correct | Disjoint full hits |
|---|---:|---:|---:|---:|
| Original five tables | 247 | 224 | 10 | 43 |
| Three additional tables | 210 | 175 | 13 | 45 |
| Eight code requests | 0 | 0 | 0 | 0 |

Overlapping starts overstate the opportunity. Even selecting successful
starts with hindsight, at most 43 eight-token advances fit without
overlap on the original tables. Of those, 34 come from one request.
At [3.48 ms per draft interval](comparison.md#fixed-work),
bypassing those drafts alone would save about 150 ms per panel,
versus roughly 1,010 ms needed at unchanged yield. This estimate
excludes failed forecasts, predictor cache updates and any change
in verification count. **Defer the rule** until an advancing replay
shows a broader benefit.

### Allow variable-length fields and one line break

Repeat on the same 16 saved continuations. Group consecutive
non-digits into a single field so a weekday or a formatted cell
can vary in length. Use up to 17 completed lines in the last 768
output IDs. Allow periodic repeats with periods up to eight, a
numeric field copied from another field in the preceding row after
three matches, and a two-term additive recurrence after four
matches. Retain the finite differences rule. A forecast can cross
one newline; require seven proposals before offering any.

| Work | Offers | Seven hits | Fewer than four hits | Disjoint full hits | First available: offers / imperfect |
|---|---:|---:|---:|---:|---:|
| Original tables | 443 | 391 | 26 | 76 | 84 / 8 |
| Additional tables | 426 | 390 | 20 | 61 | 66 / 5 |
| Code | 0 | 0 | 0 | 0 | 0 / 0 |

The five original tables contributed 14, 37, 7, 7 and 11
non-overlapping successes, up from 5, 34, 2, 0 and 2. This count
assumes hindsight. At the [measured 3.18 ms draft interval](comparison.md#combined-draft-network-changes-187e2b8)
the 76 successes would save about 242 ms if the whole interval
were avoidable at unchanged verification cost. The observed gap
was 787 ms per panel. The last column takes the first available
forecast, advances by the accepted prefix plus one and moves one
token when no forecast is available. A live neural draft can step
over those starts. Check actual pass counts before using the rule.

### Native trial and stricter forecast

The diagnostic build on `bef330f` passed 43 CTests and all 300
oracle tokens with zero top-k KL and maximum error. Each leg of
the [native comparison](../history/34-43-serving/phase43.md#native-screen) matched all
8,192 IDs. The two candidate legs agreed on every forecast count.
The control uses the automatic predictor. No code request took
a forecast.

| Tables | Forecasts | All seven right | Accepted / proposed | Passes A / B | Mean draft ms A / B | Pooled tok/s A / B |
|---|---:|---:|---:|---:|---:|---:|
| Original | 41 | 36 | 266 / 287 | 472 / 474 | 1,499 / 1,377 | 192.39 / 193.48 |
| Additional | 51 | 47 | 338 / 357 | 222 / 224 | 672 / 528 | 227.59 / 230.28 |

The conversion and amortization tables each took an extra pass
and slowed down in both pairs. Squares and cubes alone saved
80 and 57 ms. The extra verification work matters: a miss in
a wide block can cost more than several saved drafts. Reject
the permissive rule. Try five matching differences or periodic
repeats, dropping cross-column copies. Use bounded views of
committed output. On the same archived starts, this reduced
imperfect forecasts from 52 to one on original tables and from
36 to seven on additions. This is development data; remeasure
actual verification counts and end-to-end times.

| Stricter rule | Offers | All seven right | Fewer than four right |
|---|---:|---:|---:|
| Original tables | 277 | 276 | 0 |
| Additional tables | 402 | 395 | 4 |
| Code | 0 | 0 | 0 |

This rule requires five equal values or differences up to order
four, five matches for a period of at most ten, or four confirmations
of an additive recurrence. It considers at most 32 fields per row.
The C++17 implementation reproduced these counts under ASan and UBSan
and passed 50,000 randomized boundary cases.

### Stricter forecast on live proposals

Compare with `729399f`. Offer a full seven-token block only on
the automatic DFlash2 path. If the forecast fails, use the neural
draft. Keep target verification and stop handling unchanged.
The candidate passed 43 CTests, both prefix replays, six paired
bounds, 716 oracle tokens with zero top-k KL and maximum error,
73 finite exact logit rows and 1,168 continuation IDs. Scheduler
cancellation, reuse and width-eight token and count checks passed.
Each native leg matched all 8,192 reference IDs.

| Native tok/s | A1 | B1 | B2 | A2 | Pooled change | Faster twice |
|---|---:|---:|---:|---:|---:|---:|
| Original tables | 193.242 | 194.173 | 194.104 | 193.187 | +0.48% | 4/5 |
| Additional tables | 228.280 | 231.811 | 231.738 | 228.304 | +1.53% | 3/3 |
| All tables | 205.044 | 206.762 | 206.692 | 205.012 | +0.83% | 7/8 |
| All code | 137.715 | 137.704 | 137.691 | 137.633 | +0.02% | 2/8 |

The original tables held at 472 passes. Conversion lost 3.95 ms
then saved 0.56 ms; amortization saved 0.67 and 0.27 ms. Squares
and cubes saved 53.33 and 53.16 ms, accounting for 85% of the
original table gain. The other four together improved 0.09%.
The sensor CSV needed 67 passes instead of 66 but cut drafting
by 120 ms and finished 78 and 81 ms sooner. Check all 56 prompts
over HTTP after warming both builds before adopting the rule.

### Warmed HTTP comparison of row forecasts

Compare `729399f` (A) and `4cf4f82` (B) with a full untimed
panel per build, then A/B/B/A. The automatic path can forecast
seven tokens from verified history in place of a neural proposal.
The block counters include both sources until the switch to MTP.
All 224 timed replies matched frozen content deltas and usage.
Passes plus accepted proposals equalled 511 for every request.

| Decode tok/s | A1 | B1 | B2 | A2 | Pooled change | Faster twice |
|---|---:|---:|---:|---:|---:|---:|
| Original tables | 192.816 | 193.832 | 193.839 | 192.808 | +0.53% | 3/5 |
| Additional tables | 227.602 | 231.187 | 231.260 | 227.776 | +1.55% | 3/3 |
| Records | 165.372 | 166.472 | 166.345 | 165.370 | +0.63% | 2/5 |
| Original code | 131.454 | 131.421 | 130.931 | 131.467 | −0.22% | 1/5 |
| Original 50 | 110.552 | 110.650 | 110.590 | 110.572 | +0.05% | 13/50 |
| All 56 | 115.332 | 115.477 | 115.416 | 115.352 | +0.09% | 18/56 |

All eight tables together improved 204.56→206.35 tok/s (+0.87%).
The original five kept 472 passes per leg and saved 69/71 ms.
Squares and cubes saved 55/54 ms, Fibonacci 9/9 and dates 5/6.
Conversion saved 0.38 ms then lost 0.03 ms; amortization lost
1.01 ms then saved 1.09 ms. Together the four excluding squares
and cubes improved 0.14%. The sensor CSV again needed one more
pass, but saved 78/80 ms. The order CSV and weather records
saved 76/74 and 22/21 ms respectively.

No major faults occurred. The only storage reads were 32,768 bytes
on request 16 in A1 and 45,056 on the priority queue in B2. On
that coding request, B2 switched to MTP after 353 advances versus
355 on the other legs, needed an extra pass and lost 78 ms.
The other four coding prompts together changed by −0.03%.
The 48 original requests with identical block and advance counts
gained 0.07%. Check the interaction with six-bit drafting and
recent-ID recovery before integration.

`dff1844` combines the stricter forecast with `93561b5`. It passed
43 CTests, the 300-token oracle with zero top-k KL and maximum error,
47 exact sweeps, prefix and scheduler checks, and width-eight parity.
All 200 frozen answers, stops and usage matched. Relative to `93561b5`,
only request 47 changed counts: 122→123 passes, 288→290 proposals
and 208→207 accepted. The 138 shared answers kept their counts.
This single run checks correctness; use paired fixed work for timing.

Native A/B/B/A against `93561b5` matched 8,192 reference IDs per
leg. The five original tables improved 196.380→197.443 tok/s at
470 passes each, saving 67/73 ms. All eight improved 208.039→209.755
despite one extra pass. Coding lost 4 ms then saved 38 ms. The native driver
had no full warmup or storage counters; confirm over warmed HTTP.

### Strict forecasts with six-bit drafting over HTTP

Warm `93561b5` (A) and `dff1844` (B) on all 56 requests, then run
A/B/B/A. All 336 responses matched. The timed legs recorded zero
storage reads and major faults.

| HTTP decode | A tok/s | B tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Original tables | 196.135 | 197.014 | 55 / 61 |
| Eight tables | 207.745 | 209.268 | 139 / 148 |
| Records | 167.237 | 168.342 | 103 / 98 |
| Original code | 135.411 | 135.341 | −7 / −13 |
| Original 50 | 112.243 | 112.303 | 239 / 5 |

The original tables kept 470 passes. Squares and cubes accounted for
47/49 ms of savings. Conversion and amortization split their pairs.
The priority queue stayed at 173 passes. Excluding records and tables,
the other 40 saved 81 ms then lost 154 ms. Retain the rule for the
repeatable table and record improvements. The small aggregate change
does not establish a gain on prose or code.

### Formatted numbers in a repeated row

On the same saved continuations, consider only starts where the
stricter forecast declines. Require at least five successive rows
with matching literal tokens and fixed decimal precision in each
column. Parse grouped integers as single values and use the same
finite differences as above. For a decimal progression, use the
displayed integers in units of the last decimal place. Each pair
of values `a`, `b` separated by `n` rows constrains the step to
`[(b-a-1)/n, (b-a+1)/n]` if the values were rounded to nearest.
Intersect these intervals, project the next value from every row,
and stop before the first digit on which possible values disagree.
Require seven tokens without crossing into the next row.

In the first replay the conversion table gained 101 offers, all
correct. The additional powers table gained 213, of which seven
missed the same comma when a column first reached 1,000. Check
for consistent grouping across all columns instead. This gave
223 additional correct offers on powers and the same 101 on
conversion, with no other new offers on the 16 histories.
Optimized and sanitized C++ agreed, including 50,000 randomized
checks that the interval contained the next rounded value.

The grouping change was informed by the observed miss. The starts
overlap and the results are exploratory. Even picking successful
disjoint starts with hindsight, the total on conversion rose from
10 to 19 and on powers from 5 to 37. Only conversion is in the
original five tables. Check the effect on advancing passes before
adding any parser to the engine.

## Reserve GDN ring space before wide verification

The [sensor trace](../history/34-43-serving/phase43.md#profile-a-sustained-wide-request) had
66 commits at 60–80 µs each. Its 1,950 wide recurrences cost
0.737 ms per eight-row block. After a partial acceptance the next
commit can overflow the eight-row deferred ring, requiring 120
blocks to read and rewrite 60 MiB of base state.

Replay the ten [teacher histories](../history/27-33-drafting/phase28.md#method) with assisted
selection and no MTP fallback. Of 1,893 passes, 284 were wide and
85 overflowed the ring. Flush before verification at five pending
entries as usual, or earlier when the proposed block could overflow.
This avoids all 85 overflows but adds 226 ordinary state writes
(692→918) and 487 replayed rows (7,093→7,580). At 220 GB/s an
ordinary write takes about 0.29 ms. Each avoided overflow must
save at least 0.76 ms before charging replay.

Compare against `04a775c` on the [16 native prompts](../history/34-43-serving/phase43.md#native-screen).
The trial passed 43/43 CTests including mixed commit counts and
300 oracle tokens with zero top-k KL and maximum error. All 8,192
IDs per leg matched.

| Native tok/s | A1 | B1 | B2 | A2 | Pooled A / B |
|---|---:|---:|---:|---:|---:|
| Code | 135.532 | 135.228 | 135.707 | 135.562 | 135.547 / 135.467 |
| Tables | 202.341 | 202.269 | 201.489 | 201.837 | 202.088 / 201.878 |
| Both | 162.331 | 162.090 | 162.182 | 162.190 | 162.261 / 162.136 |

**Reject the reservation.** The priority queue request used 66,
110, 111 and 111 DFlash2 blocks respectively. On the other 15
requests, draft intervals (including deferred commits) fell by
202 ms across two legs, but throughput fell 0.07%. Moving work
from commit into verification did not save elapsed time.

### Measured cost of ring overflow

On `0325986`, profile the native Rust CSV parser and conversion
table requests with a kernel trace and a separate `FETCH_SIZE` run.
The first 172,807 dispatch IDs, symbols and grids matched. At
172,808 the runs took different predictor paths, so exclude the
remaining dispatches. Separate the 225 fused GDN commits in the
common prefix by the gap in raw fetch counts (4,488 to 39,643 KiB).

| Commit | Calls | Mean µs | Raw MB/call |
|---|---:|---:|---:|
| Ordinary | 217 | 60.97 | 3.09 |
| Overflow | 8 | 833.53 | 42.55 |

Even replacing every overflow with an ordinary commit for free
would save just 6.18 ms across these passes, or 0.0275 ms/pass.
The 44 eight-row passes spent 14.23 ms/pass on routed gate/up
and down projections alone, with 1,379 raw MB fetched per pass.
Prioritize reducing that work. Raw fetch includes cache effects.

## Value the target bonus when choosing verification depth

Each accepted proposal advances the target bonus by one position.
Test giving it more value if the next token looks hard to predict.
For mask `i`, multiply the joint probability through `i` by
`6 + 3(0.7 − p[i+1])` ms, using 6 ms for the final mask. Sum
through each available depth (1, 2, 3 or 7) and subtract the
[historical cost](../history/27-33-drafting/phase31-544.md). Choose the largest net saving.

In [assisted replay](../history/34-43-serving/phase41.md#verification-cost-gung-564), excluding MTP
fallback, estimated throughput improved 0.18% on the first six
histories and 1.47% on the last four. All four improved, using
621 passes instead of 650, including 174 wide instead of 128.

Compare against `2819403` on the [16 native prompts](../history/34-43-serving/phase43.md#native-screen).
The trial passed 43/43 CTests and the 300-token oracle with zero
top-k KL and maximum error. All 8,192 IDs matched in each leg.
Pass counts below are per leg; rates pool both legs per build.

| Work | Passes A / B | Eight-row passes A / B | tok/s A / B | B faster in both pairs |
|---|---:|---:|---:|---:|
| Original code | 801 / 787 | 186 / 227 | 129.398 / 128.599 | 1/5 |
| Additional code | 394 / 389 | 167 / 186 | 147.363 / 145.523 | 0/3 |
| Original tables | 472 / 460 | 300 / 319 | 189.629 / 191.713 | 3/5 |
| Additional tables | 222 / 222 | 198 / 197 | 225.806 / 225.940 | 2/3 |
| All | 1,889 / 1,858 | 851 / 929 | 162.188 / 161.855 | 6/16 |

**Reject the rule.** Coding added 60 wide passes to save 19 passes
overall. Its throughput fell in both pairs (135.171→133.865 and
136.027→135.067 tok/s). Tables saved about 151 ms per leg, including
55 ms on Fibonacci, which never reached the smaller vocabulary
filter. The three additional tables gained only 0.06%. Across all
16 requests the candidate saved 94 ms drafting but took 104 ms
longer to decode. Keep the 1.5 tail threshold.

## DFlash2 historical keys

The [sensor trace](../history/34-43-serving/phase43.md#profile-a-sustained-wide-request)
has 330 draft attention calls at 32 VGPRs, 8,256 bytes LDS and zero
scratch. Mean time rises from 23.66 µs over the first 50 calls to
96.22 µs over the last 30. Raw fetch rises from 0.103 to 0.337 MB.
Five layers average 0.293 ms per pass. After [grouping value reads](../history/27-33-drafting/phase27-532.md),
try scoring four independent historical positions per wave iteration.
Keep each dot and the value sum in their original FP32 order. A
third off attention would save about 0.10 ms per pass.

The trial on `73fea66` passed 43/43 CTests and the 300-token
oracle with zero top-k KL and maximum error. At positions 13, 24,
25, 32, 511, 2,040, 2,053 and 4,107, grouped attention matched the
original kernel exactly. Minimum SNR against the CPU reference
was 123.67 dB, maximum error 1.89 × 10⁻⁶.

Repeat the [16-request native screen](../history/34-43-serving/phase43.md#native-screen)
against `f692274`. The intervening natural-stop change is inactive
when ignoring EOS. All 8,192 IDs matched the reference per leg.

| Native | A1 | B1 | B2 | A2 | Pooled change |
|---|---:|---:|---:|---:|---:|
| Code tok/s | 134.19 | 136.39 | 136.27 | 135.76 | +1.01% |
| Tables tok/s | 199.00 | 203.49 | 203.35 | 202.15 | +1.43% |
| All 16 tok/s | 160.29 | 163.32 | 163.19 | 162.43 | +1.18% |
| Draft ms | 6,324 | 6,086 | 6,090 | 6,323 | −3.72% |

Fifteen requests improved in both pairs. The priority queue used
189 passes on A1 and 190 otherwise. All legs used 851 depth-seven
blocks, with 1,658–1,660 total DFlash2 blocks. Mean draft time
fell 235 ms per panel (about 142 µs per DFlash2 block), while
total decode time fell 589 ms. The first control was 672 ms slower
than the last despite similar draft times. Check the HTTP result
separately before attributing any additional saving.

**Keep `000c114`.** Repeat over HTTP against `73fea66` in ABBA
order, fresh servers, context 4,096, automatic DFlash2 and 512
outputs. All 64 requests matched the earlier Gungnir fixed-work
responses and prompt lengths. Every leg used 1,889 passes, with
8,297 proposals except for one extra on B2's priority queue.
No major decode faults. Pool the 511 tokens after first text
per request over client decode time.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A / B | B faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 130.415 | 130.316 | 130.676 | 129.829 | 130.122 / 130.496 | 2/5 |
| Additional code | 147.537 | 148.389 | 148.332 | 147.451 | 147.494 / 148.361 | 3/3 |
| Original tables | 190.839 | 191.471 | 191.772 | 190.393 | 190.616 / 191.621 | 4/5 |
| Additional tables | 225.785 | 226.953 | 226.828 | 225.635 | 225.710 / 226.891 | 3/3 |
| All | 162.999 | 163.403 | 163.623 | 162.577 | 162.788 / 163.513 | 12/16 |

Throughput rose 0.45% overall, 0.39% on all code and 0.53% on
all tables. Drafting saved 229 ms per panel while verification
took 7 ms longer. The first original-code pair lost 0.08%;
on the seven code requests with unchanged counts, both pairs
improved (+0.48% pooled). This comparison measures the change
within Gungnir. Parity with Loom still needs a matched run.

The integrated build `f6b5b01` passed 43/43 CTests, prefix replay
with and without DFlash2, and six two-slot prefill bounds checks.
All 716 frozen tokens matched with zero top-k KL and maximum error.
All 73 full logit rows (26 short and 47 boundary cases) were finite
and matched the reference, as did all 1,168 continuation IDs.

## Eight-row Q8 projections in the draft network

In the [sensor trace](../history/34-43-serving/phase43.md#profile-a-sustained-wide-request),
the five draft FFNs cost 0.669 ms for gate/up and 0.347 ms for down
per pass (67.15 and 33.63 raw MB). The regular eight-row grid uses
80 VGPRs, 8 KiB LDS and no scratch. Its 200.54 MB of logical FFN
weights cost about 0.91 ms at 220 GB/s. Use the target's fixed
eight-row reader to pack two independent integer dots per WMMA,
preserving their FP32 order. Include the smaller Q8 projections
in the mask network. Recovering half the FFN gap would save about
0.05 ms per block before any smaller projection savings.

The trial on `2abf4a7` passed 43/43 CTests and 300/300 frozen
tokens with zero top-k KL and maximum error. Check all new matrix
shapes against single-row projections with finite outputs and
unchanged guards. In the [native screen](../history/34-43-serving/phase43.md#native-screen),
all four legs matched the saved 8,192 IDs.

| Native | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Code tok/s | 127.19 | 130.93 | 134.07 | 130.49 |
| Tables tok/s | 191.50 | 198.80 | 198.03 | 198.08 |
| All 16 tok/s | 152.85 | 157.88 | 159.89 | 157.33 |
| Code passes | 1,233 | 1,230 | 1,195 | 1,233 |
| Table passes | 694 | 694 | 694 | 694 |
| Draft ms | 6,319 | 6,128 | 6,132 | 6,281 |

Pooled rates rose 128.82→132.48 on code and 194.73→198.41 on
tables. The second table pair was effectively tied. The Rust
parser used 140 DFlash2 blocks in B2, versus 50–53 otherwise, as
the automatic fallback changed. The priority queue also switched
at different times. Across the other six code requests combined,
draft intervals fell 5.771→5.604 s over both legs. Tables took
693 DFlash2 blocks per leg; draft intervals fell 4.861→4.623 s.
Use fresh HTTP pairs to check repeatability.

**Keep `f918367`.** Repeat the 16-prompt HTTP comparison above
against `2abf4a7`. All 64 responses matched the fixed-work
references, with 1,889 passes per leg. B1 used two more proposals
on the priority queue (497 vs 495). There were no other changes
in proposal counts and no major decode faults.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A / B | B faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 129.549 | 130.497 | 130.409 | 130.322 | 129.934 / 130.453 | 3/5 |
| Additional code | 147.491 | 148.394 | 148.425 | 147.406 | 147.449 / 148.409 | 3/3 |
| Original tables | 190.032 | 191.512 | 191.457 | 190.662 | 190.346 / 191.484 | 4/5 |
| Additional tables | 225.721 | 227.012 | 226.878 | 225.606 | 225.664 / 226.945 | 3/3 |
| All | 162.374 | 163.508 | 163.446 | 162.866 | 162.620 / 163.477 | 13/16 |

Both pairs improved for each group. Drafting saved 262 ms per
panel and verification saved 6 ms. Pooled throughput improved
0.53% overall and 0.55% on the 15 requests with unchanged counts.
The two draft changes used separate controls. Measure the combined
effect directly before drawing a comparison with Loom.

### Combined draft network comparison

Compare the two changes together (same source and tests as `187e2b8`)
against `2819403` in the [native screen](../history/34-43-serving/phase43.md#native-screen).
The combined build passed 43/43 CTests, both prefix replay modes,
six paired prefill bounds checks and all 716 frozen tokens with
zero top-k KL and maximum error. All 73 finite logit rows and 1,168
continuation IDs matched. Each timed leg reproduced 8,192 saved IDs.

| Native tok/s | A1 | B1 | B2 | A2 | Pooled A / B |
|---|---:|---:|---:|---:|---:|
| Original code | 129.76 | 130.70 | 130.81 | 129.64 | 129.70 / 130.75 |
| Original tables | 190.41 | 192.48 | 192.67 | 190.47 | 190.44 / 192.57 |
| Additional code | 147.52 | 149.41 | 149.41 | 147.49 | 147.51 / 149.41 |
| Additional tables | 225.86 | 228.49 | 228.38 | 225.78 | 225.82 / 228.44 |
| All 16 | 162.58 | 164.20 | 164.29 | 162.53 | 162.56 / 164.24 |

Pooled throughput rose **1.04%**. Fifteen of 16 prompts improved
twice; the interval tree changed direction. Each leg used 1,889
passes including 851 depth-seven passes. The priority queue stayed
on DFlash2 for 117 instead of 111 passes. Excluding that request
gives a 1.09% gain. Mean draft time fell 6.323 → 5.829 seconds
per panel. Both sides used Gungnir; the matched HTTP comparison
with Loom measures a different workload.

## Six-bit weights for the DFlash2 feed-forward layers

In 96 aligned draft passes before the [eight-row reader](#eight-row-q8-projections-in-the-draft-network),
the 15 FFN projections averaged 1.006 ms per pass. The previous
[four-bit experiment](../history/27-33-drafting/phase32-548.md) saved 0.32 ms but added three
verification passes on C++. Try six-bit precision on these matrices
only. Keep the Q8_0 checkpoint on disk and the original target
weights and verification. Draft decisions can change.

During upload, round each signed Q8 code to `4 × round(31 × q / 127)`
and rescale its multiplier by `127 / 124`. Pack 32 codes and one
FP16 scale in 26 bytes, grouped into 416-byte tiles for 16 output
rows. Reuse draft logits to pack half a matrix at a time in place.
This reduces the logical weight payload per pass from 200.54 to
153.35 MB (0.214 ms at 220 GB/s). The allocation stays the same.

The first build failed the packing test. The strengthened check
found 1,494 scale mismatches and zero code mismatches on the first
matrix. The compiler fused the multiply and narrow, changing
rounding near FP16 ties. Forcing FP32 rounding before narrowing
removed all mismatches across both shapes (786,432 scales and
25,165,824 codes). Outputs matched the independently rounded Q8
reference with intact guards. Against the original Q8 projections,
SNR was 35.89 dB for gate/up and 35.99 dB for down.

The corrected trial against `bef330f` passed all 43 CTests and
300 oracle tokens with zero top-k KL and maximum error. All four
legs of the [native screen](../history/34-43-serving/phase43.md#native-screen) matched the
8,192 saved output IDs with automatic handoff:

| Native tok/s | A1 | B1 | B2 | A2 | Pooled change | Faster twice |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 130.146 | 133.879 | 134.565 | 131.390 | +2.64% | 4/5 |
| Original tables | 191.397 | 195.844 | 195.828 | 193.199 | +1.84% | 5/5 |
| Additional code | 148.202 | 150.112 | 150.682 | 149.579 | +1.01% | 2/3 |
| Additional tables | 227.157 | 229.344 | 230.327 | 228.254 | +0.94% | 3/3 |
| All 16 | 163.280 | 166.765 | 167.322 | 164.721 | +1.86% | 14/16 |

Both candidate legs used 1,871 passes vs 1,889 and 1,888.
Original code saved 17 and 16 passes, original tables saved two
in each pair, additional code needed one more, and additional
tables were unchanged. Mean draft time fell 5.834→5.377 s even
as DFlash2 blocks increased from 1,668 and 1,685 to 1,720. On
the 12 prompts with unchanged block counts, throughput rose 1.25%.
Block counts alone do not establish identical proposals. The
priority queue accounted for the entire original coding pass
reduction (190 / 173 / 173 / 189). The interval tree stayed at
195 passes and changed direction on timing.

### Warmed HTTP comparison of six-bit draft FFNs

Compare `bef330f` (A) and `9bc3f0d` (B) with the same instrumented
HTTP server, automatic handoff and 4,096 context. Warm each build
on the whole panel, then run A/B/B/A. All 224 timed replies matched
the frozen text deltas and prompt lengths. Every request accounted
for 511 tokens after the first as passes plus accepted proposals.

| Decode tok/s | A1 | B1 | B2 | A2 | Pooled change | Faster twice |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 131.421 | 134.532 | 134.579 | 131.444 | +2.38% | 5/5 |
| Original tables | 192.768 | 195.420 | 195.399 | 192.750 | +1.38% | 5/5 |
| Additional code | 149.202 | 150.386 | 150.402 | 149.239 | +0.79% | 2/3 |
| Additional tables | 227.670 | 229.609 | 229.682 | 227.665 | +0.87% | 3/3 |
| Original 50 | 110.588 | 111.561 | 111.569 | 110.605 | +0.88% | 47/50 |
| All 56 | 115.365 | 116.376 | 116.385 | 115.384 | +0.87% | 52/56 |

The priority queue advanced 510 tokens with DFlash2 instead of
355, saving 16 passes and 294/296 ms. The other four original
coding prompts stayed at 611 passes and gained 1.05% together.
The interval tree saved 10/12 ms. One additional coding prompt
needed another pass and lost 5/6 ms. Across all eight code prompts
the rate rose 137.58→140.09 tok/s; all eight tables improved,
204.52→206.98 tok/s, with 694→692 passes per leg.

The original 50 used 10,030 / 9,984 / 9,985 / 10,030 passes.
All 27 with unchanged DFlash2 block and advance counts improved
in both pairs (107.69→108.32 tok/s). Their combined draft time
fell by 742 ms per leg on average, with 2,735 DFlash2 blocks and
5,643 verification passes each. Neither build incurred major faults. Only B read
from storage during decode: 1.565 MB on request 18 in B1 and
0.123 MB on request 6 in B2. Excluding both requests from all
legs gave +0.87% across 48 prompts. Keep all 50 for the target.

These are isolated comparisons against Q8 drafting. Check the
frozen natural answers and the combined build with recent-ID
recovery before drawing conclusions about parity with Loom.

### Frozen answers with six-bit draft FFNs

Apply the same five-file change to `647b5ef`, which has the engine
and tests of `1b1c573`. This build predates recent-ID recovery and
shared packed FFN inputs. It passed 43 CTests, both prefix replays,
six prefill bounds, the eager/deferred handoff checks and the
oracle and continuation checks. All three width-eight repetitions
matched 1,315 commits and 784 counts. The scheduler passed stalled
reader, cancellation and reuse tests.

At 8,192 context all 200 natural HTTP answers matched the frozen
Gungnir text, stop and usage exactly (87,513 input and 8,282 output
tokens). This preserves the original grades on the same samples.
The server reported 25.33 GiB allocated, no major faults and
35.88 MB of reads. Exclude the single leg from timing comparisons.

| Natural requests | Q8 reference / six-bit passes | Proposals | Accepted | Requests with changed counts |
|---|---:|---:|---:|---:|
| All 200 | 2,456 / 2,449 | 8,089 / 8,167 | 5,699 / 5,706 | 32 |
| 138 identical across engines | 512 / 514 | 2,678 / 2,699 | 2,257 / 2,258 | 10 |
| 50 C++ | 781 / 771 | 4,180 / 4,238 | 3,407 / 3,415 | 7 |

Relative to the archived Q8 counts at `187e2b8`, six answers
changed pass count. Request 47 alone saved 12 passes. The two
changes on identical answers each cost a pass: request 10 (C++)
and 144 (Vietnamese). Compare `ee52fac` and `93561b5` directly on
the identical streaming answers to check completion and first text.

### Six-bit drafting with recent-ID recovery and packed prefill

`93561b5` passed 43 CTests, the 300-token oracle with zero top-k KL
and maximum error, 47 exact sweep rows, both prefix replays, six
multi-prefill bounds, scheduler cancellation and reuse, and three
196-cycle width-eight checks. All 200 frozen natural answers matched
the text, stop and usage (87,513 input and 8,282 output tokens).
The server recorded no major faults and 284.64 MB read. Use this
single leg for correctness only.

The 200 answers took 2,455 passes, accepting 5,703 of 8,121 proposals.
Relative to the earlier six-bit trial, request 47 took seven extra
passes and 188 saved one. Request 191 changed only its proposal count.
The 138 answers shared with Loom reproduced the earlier six-bit counts
per request. These comparisons span builds and the automatic handoff
depends on timing.

For a direct comparison, warm each build on all 138 requests and
then run `ee52fac` (A) and `93561b5` (B) in A/B/B/A order. All
552 timed streams matched the frozen content, stop, `[DONE]` and
usage. Each build repeated its own counts in both timed legs and
warmup. Both allocated 25.33 GiB. No storage reads or major faults
occurred during any request.

| Summed HTTP seconds | A1 | B1 | B2 | A2 | Mean change | B faster twice |
|---|---:|---:|---:|---:|---:|---:|
| First text | 31.7875 | 31.7837 | 31.7824 | 31.7816 | −0.005% | 45/138 |
| After first text | 14.6613 | 14.5890 | 14.5889 | 14.6438 | −0.43% | 125/138 |
| Complete | 46.4487 | 46.3727 | 46.3714 | 46.4254 | −0.14% | 86/138 |
| C++ complete | 13.7137 | 13.6470 | 13.6497 | 13.7023 | −0.44% | 28/33 |

**Completion improved by 76 and 54 ms.** First text split the pairs.
Mean server draft time fell 131 ms while verification took 66 ms
longer. The 128 answers with unchanged counts saved 123 ms on average;
the other ten lost 58 ms. Two needed an extra pass. Request 10
(82 C++ tokens) took 20 and 21 ms longer. Request 144 (three
Vietnamese tokens) went from one pass to two, increasing mean
completion from 87.5 to 107.8 ms. The 25 multilingual answers
together took 0.30% longer. The streamed answers do not establish
fixed-work coding or table parity with Loom.

### Frozen answers through the formatted forecasts

Check the integrated builds against the same 200 natural stops.
All three reproduced the text, stop reason and token usage of
`93561b5` (87,513 inputs and 8,282 outputs). At 8,192 context each
server allocated 25.33 GiB. Each build passed 43 CTests, all 300
oracle tokens with zero top-k KL and maximum error, the 47 exact
sweeps, 104 prefill seeds, both prefix replays, six bounds and the
scheduler checks. The three width-eight repeats per build reproduced
all 1,315 IDs and 784 counts.

| Build | Passes | Proposals | Accepted | Passes on request 47 |
|---|---:|---:|---:|---:|
| `93561b5` six-bit FFNs | 2,455 | 8,121 | 5,703 | 122 |
| `f15bd14` third-step confidence | 2,472 | 8,012 | 5,683 | 126 |
| `ee9a762` full-ring encoder | 2,472 | 8,012 | 5,683 | 126 |
| `e99f041` formatted forecasts | 2,473 | 8,015 | 5,682 | 127 |

Every one of the 138 identical cross-engine answers kept its counts
(514 passes, 2,258 accepted of 2,699 proposals). Among the last
20 requests, 17 changed counts with third-step confidence. Together
the 20 took 13 more passes with 94 fewer proposals. Only C++ request
47 changed elsewhere. Its automatic handoff varies across runs; the
extra pass on `e99f041` cannot be attributed to formatted forecasting
from these observations. Request 150 had two major decode faults on
`f15bd14`. Use these runs for correctness and work counts only. The
138-answer timing panel misses all 18 changes, so check completion
across the full 200 as well.

## Measured cost of switching predictors after 48 blocks

The [historical walks](../history/27-33-drafting/phase31-544.md) estimated the cost of MTP
from full requests. Instead compare the same suffix after 48
DFlash2 passes in a diagnostic build using the `2819403` engine.
A switches permanently to sequential MTP. B stays on DFlash2.
Neither arm uses the usual time-based switch. Keep the override
out of the engine.

Run ABBA in a single process after a 128-token warmup. Reset
between requests. Use the current chat template, thinking off,
4,096 context, 512 greedy outputs ignoring EOS and a native token
callback. Count gaps longer than 3 ms as pass boundaries. Require
the count to match the engine's total, the first 48 passes to end
at the same output position across legs, and the switch position
in A to match its DFlash2 commit count. All checks passed and each
leg reproduced the same 6,656 IDs. With the override off, the
300-token oracle had zero top-k KL and maximum error.

Subtract the interval from the first callback to the end of pass
48 from total decode time. This charges outstanding cache updates
and any switch cost to the suffix. “Deep” counts accepted proposals
beyond the third in each of the first 48 passes. The first ten
requests are a diagnostic subset of the [original 50](../benchmarks/prompts/phase36-prompts.txt).

| Request | Prefix commits | Deep | Suffix passes MTP / DFlash2 | Mean suffix ms MTP / DFlash2 |
|---|---:|---:|---:|---:|
| Chinese, Moon | 89 | 3 | 404 / 209 | 7,231 / 4,908 |
| Trails JSON | 141 | 24 | 158 / 139 | 3,432 / 3,360 |
| Priority queue | 146 | 19 | 141 / 125 | 3,094 / 2,989 |
| Clock mystery | 96 | 0 | 229 / 229 | 4,763 / 5,051 |
| German, hydropower | 102 | 3 | 231 / 208 | 4,871 / 4,989 |
| Interval tree | 119 | 13 | 147 / 131 | 3,259 / 3,262 |
| Radio operator | 78 | 0 | 223 / 212 | 4,742 / 4,860 |
| Games YAML | 133 | 17 | 149 / 124 | 3,305 / 3,131 |
| Go merge | 151 | 21 | 121 / 103 | 2,754 / 2,636 |
| TypeScript tree | 191 | 50 | 105 / 77 | 2,398 / 2,107 |
| Earlier books JSON | 137 | 29 | 149 / 136 | 3,250 / 3,387 |
| Earlier C++ CSV | 192 | 50 | 114 / 97 | 2,532 / 2,446 |
| Earlier book exchange | 145 | 13 | 104 / 67 | 2,483 / 1,914 |

Only the interval tree changed direction between pairs. DFlash2
lost 29.5 ms then saved 24.5 ms there. Saving 16 passes failed
to recover the [820 ms gap](comparison.md#fixed-work) on
that request. The same 13 deep hits preceded a 569 ms saving on
book exchange. On the ten current requests, 2.323 of the 2.555 s
advantage of always staying came from Chinese, where 66 of 89
prefix IDs were outside the compact MTP vocabulary. Automatic
selection already raises the MTP cost estimate in this case.
These forced comparisons do not measure a gain over automatic
selection. Keep evaluating changes against the automatic control.

## Overlap solo verification with PLE reads

In the sensor trace, 58/65 eight-row passes published missing PLE
rows. Embedding through the first layer took 619 µs per pass over
18 dispatches. In the [matched control](comparison.md#fixed-work)
decode storage reads on the original code prompts fell from 107.2
to 16.3 MB between legs and verification from 22.00 to 21.59 ms/pass.
Tables read 14.3 and 11.7 MB, with 25.21 and 25.09 ms/pass. The
timing differences do not isolate storage cost.

Extend the [four-stream graph split](../history/22-23-fusion/phase23-489.md) to dense
single-slot speculative verification, keeping the graph choice
independent of cache hits. Submit layer zero before fetching misses
and publish before layer one. Test whether this saves 0.3 ms on a
pass with reads, and check overhead separately on warm requests.

**Keep the split.** Against `2819403`, the candidate passed 43/43
CTests and all 300 frozen IDs with zero top-k KL and maximum error.
Each [native leg](../history/34-43-serving/phase43.md#native-screen) matched all 8,192 IDs.
Native throughput was 158.886, 163.436, 163.490 and 162.344 tok/s.
The first control was slower than the second and used two fewer
passes. Use the separate HTTP run for the estimate.

| HTTP decode tok/s | A1 | B1 | B2 | A2 | Pooled A / B |
|---|---:|---:|---:|---:|---:|
| Original code | 129.615 | 130.742 | 130.714 | 129.468 | 129.542 / 130.728 |
| Original tables | 190.262 | 191.432 | 191.265 | 189.880 | 190.071 / 191.348 |
| Additional code | 147.375 | 148.053 | 147.942 | 145.921 | 146.644 / 147.998 |
| Additional tables | 225.533 | 226.213 | 226.084 | 224.515 | 225.023 / 226.148 |
| All | 162.415 | 163.454 | 163.364 | 161.823 | 162.118 / 163.409 |

All 64 responses matched across legs. All 16 prompts improved
in both pairs (+0.80% pooled). Each leg took 1,889 passes. Only
the priority queue changed proposal count (495 to 496). The other
15 improved 0.74% pooled. Verification saved 393 ms per panel
(0.208 ms/pass) and drafting took 4 ms longer. All four legs had
zero major decode faults and zero storage bytes read. The benefit
held with warm files; these runs cannot quantify cold storage cost.
At integration, check graph eligibility before indexing the new
prefix array. Sparse verification keeps its existing graph.

### Integration through `0738177`

Run the full checks on `b69babb` (all three retrieval changes)
and again on `0738177` (also overlaps PLE reads). Both builds
passed 43/43 CTests, both prefix replays and all six two-slot
prefill bounds. On each build 716 oracle tokens matched with zero
top-k KL and maximum error. All 73 logit rows were finite and exact,
and all 1,168 continuation IDs matched. Cold and eager requests at
2,051, 2,052, 2,053 and 4,096 rows each switched after three blocks
and reproduced the same 64 IDs, cycle counts and proposal counts.
Both fixed four-stream HTTP smoke tests passed.

## Verify five proposals on the eight-row graph

The [matched trace](#measured-cost-of-ring-overflow) put routed
gate/up and down at 14.23 ms per eight-row pass. Try six live expert
rows while keeping the full eight-row dense computation. When all
seven masks are available for assisted dense verification and the
ordinary policy selects three, offer five if the joint probabilities
through masks four and five sum to more than 4.1/6. This prices each
extra hit at 6 ms and each omitted expert row at 1.4 ms, leaving
32.545 − 2.8 − 25.645 = 4.1 ms above the three-proposal cost.
The [teacher replay](../history/34-43-serving/phase41.md#verification-cost-gung-564) without fallback
estimated gains of 0.45% on the first six histories and 2.00% on
the last four.

Compare against `187e2b8` before the solo PLE split. Use a separate
graph for padded passes, omit the two suffix rows from the expert
groups and truncate history to the committed prefix. The candidate
passed 43/43 CTests including six-row routing and 300 oracle tokens
with zero top-k KL and maximum error. All 8,192 IDs per leg matched
in the [native screen](../history/34-43-serving/phase43.md#native-screen).

| Native tok/s | A1 | B1 | B2 | A2 | Pooled change |
|---|---:|---:|---:|---:|---:|
| Original code | 130.70 | 130.18 | 130.55 | 130.55 | −0.20% |
| Original tables | 192.49 | 193.18 | 194.15 | 192.49 | +0.61% |
| Additional code | 149.34 | 147.34 | 149.39 | 149.41 | −0.68% |
| Additional tables | 228.15 | 227.67 | 227.92 | 228.48 | −0.23% |
| All 16 | 164.16 | 163.55 | 164.44 | 164.13 | −0.09% |

**Reject the extra depth.** Passes fell from 1,889 to 1,863 per
leg. Each candidate leg used 129 five-proposal passes and accepted
359 of those proposals. Their verification averaged 27.29 and
25.06 ms, versus 20.86 ms with three proposals. Drafting saved
67 ms per panel but verification took 112 ms longer on average.
Across all eight coding prompts both pairs lost; only four of the
16 individual requests improved twice. Skip HTTP qualification.

## Do other masks help rank the current candidate?

Test whether a candidate that appears at several positions in the
same draft block is less likely to belong at the current position.
For each mask take the softmax of its 16 unary logits. For each
candidate subtract a multiple of its summed probabilities at other
masks, treating absence as zero. Apply this after the usual selector
and first-position MTP vote. Recompute each following position from
the selected predecessor.

Use the [advancing replay](#cpu-replay). Compare all other masks,
both neighbors, only the next or only the previous. Try coefficients
±0.25, ±0.5 and ±1, including or excluding the first position, with
either the original or adjusted peak confidence for depth selection.
Charge no additional selection time.

Of 96 variants, 18 saved time on the six development requests.
None of those recovered more prefix hits than it displaced at its
visited anchors. The best discount saved 0.04%. The fastest variant
instead added the next mask's probability after the first position
and kept original confidence. It saved one pass (1,243 → 1,242,
+0.12% modeled throughput) with three hits recovered and six lost.
On the four held-out requests it recovered one and lost eight,
increasing passes from 650 to 652 (−0.25%). Keep the selector.

## Potential saving from tighter target bounds

In the four-slot width-eight trace the filter averaged 1.115 ms
per cycle, but the two exact Q6_K calls together took only 0.032 ms.
Across the [aligned Rust and conversion-table trace](#measured-cost-of-ring-overflow),
the exact narrow survivor gathers took 12.88 ms across 181 passes.
The wide and draft gathers shared a kernel, so their combined
9.58 ms over 225 passes is an upper bound on wide gather savings
averaged over all passes.

Estimate the effect of channel weighting on the residual bound.
Normalize each [stored Q8 query](../history/24-26-accuracy/phase25-522.md#replay) to unit norm.
Take the channel RMS across 56 narrow queries as weights `w`.
Assuming equal residual energy per channel, the new bound divided
by the old is `sqrt(mean(w) * sum(x² / w))`. On 384 separate wide
queries this averaged 0.937 (0.815–1.018). Sharing weights over
groups of 32 raised the mean to 0.996. These are estimates of
bound size, not measured survivor counts. Even eliminating both
exact calls would save less than 3% of the four-stream time gap.
Defer until the filter itself can read fewer bytes.

## Credit verified proposals beyond the MTP horizon

Sequential MTP can propose only three tokens per pass. On dense
requests eligible for the 48-block minimum, allow an extra 4 ms
of cumulative DFlash2 time for each verified proposal beyond three
in a block. Leave the vocabulary adjustment and short trials alone.
In the [forced switch comparison](#measured-cost-of-switching-predictors-after-48-blocks)
some requests with many deep hits benefited from staying on DFlash2,
but the interval tree did not improve reliably.

Native ABBA against `2819403`, 512 outputs per prompt. All 43
CTests passed, including the budget boundary and rejected-proposal
cases. All 300 oracle tokens matched with zero top-k KL and maximum
error. Each timed leg reproduced all 8,192 saved IDs.

| Native tok/s | A1 | B1 | B2 | A2 | Pooled change |
|---|---:|---:|---:|---:|---:|
| Original code | 129.60 | 130.80 | 130.81 | 129.73 | +0.88% |
| Original tables | 190.32 | 190.28 | 190.28 | 190.45 | −0.06% |
| Additional code | 147.57 | 147.64 | 147.58 | 147.57 | +0.03% |
| Additional tables | 225.87 | 225.83 | 225.87 | 225.90 | −0.01% |
| All 16 | 162.50 | 163.09 | 163.08 | 162.60 | +0.33% |

Only the priority queue changed pass count: 190 → 173,
including 111 → 172 DFlash2 passes. It saved 209 ms (+4.91%
throughput). The interval tree still took 195 passes and lost
32 ms; the other 14 prompts together lost 10 ms. A single
request accounts for the net gain of 167 ms. Check the entire
fixed panel on the integrated engine before adopting the rule:
faster drafting and verification can also delay the control's
time-based switch.

### First full-panel trial of the extra budget

Test the same rule on `bef330f` against `0738177` in solo HTTP.
The intervening change affects multi-slot GDN reservations. The
candidate passed 43/43 CTests and 300 frozen tokens with zero
top-k KL and maximum error. All 224 measured replies matched the
saved Gungnir content and used 512 tokens each. Passes plus
accepted proposals equaled 511 on every request.

**Exclude the timing from qualification.** In A/B/B/A order
decode read 203.45, 6.79, 0.76 and 0 MB from storage. Only A1
read during prefill (17.66 MB). There were no major faults.
The 46 prompts with unchanged pass and proposal counts accounted
for 280 ms of the first pair's 457 ms saving but lost 39 ms
in the second pair. The server did not log switch positions.

| Work | Passes A1 / B1 / B2 / A2 | Client decode ms saved in pair 1 / 2 |
|---|---:|---:|
| Priority queue | 189 / 173 / 173 / 189 | 244 / 246 |
| Interval tree | 195 / 196 / 196 / 195 | −51 / −44 |
| Games YAML | 172 / 172 / 172 / 172 | 8 / −3 |
| All 56 | 10,646 / 10,599 / 10,602 / 10,646 | 457 / 168 |

Among the ten prompts with changed counts, the nine other than
priority queue together lost 67 and 39 ms. The remaining four
original code prompts lost 48 and 47 ms. All eight tables kept
the same pass and proposal counts. Repeat against `bef330f`
after warming both builds, recording DFlash2 blocks, commits
and verified proposals beyond the third.

### Warmed comparison of the extra budget

Run one full untimed panel per build, then A/B/B/A against
`bef330f`. The same diagnostic server loaded each engine in turn.
All 224 measured requests reproduced the saved content deltas,
with 3,489 inputs and 28,672 outputs per leg. Decode read 0.25,
2.15, 0.69 and 0 MB with no major faults. Of the 2.15 MB in B1,
1.70 MB came from the German hydropower essay.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A / B |
|---|---:|---:|---:|---:|---:|
| Original code | 131.453 | 132.854 | 132.770 | 131.505 | 131.479 / 132.812 |
| Original tables | 192.814 | 192.750 | 192.745 | 192.730 | 192.772 / 192.747 |
| Original 50 | 110.582 | 110.780 | 110.734 | 110.643 | 110.613 / 110.757 |
| Additional code | 149.267 | 149.256 | 149.196 | 149.345 | 149.306 / 149.226 |
| Additional tables | 227.642 | 227.690 | 227.643 | 227.778 | 227.710 / 227.666 |
| All 56 | 115.362 | 115.555 | 115.507 | 115.426 | 115.394 / 115.531 |

Ten prompts changed predictor usage. Across those prompts, DFlash2
covered 2,418 committed positions in each control leg and 3,259
and 3,297 in B. Total verification passes fell by 54 and 56.
Across all 56, verification saved 651 ms on average, while drafting
took an extra 316 ms. Client decode saved 414 and 176 ms.

| Request | DFlash2 blocks A / B | DFlash2 commits A / B | Hits beyond three A / B | Total passes A / B |
|---|---:|---:|---:|---:|
| Priority queue | 136 / 172 | 355 / 510 | 29 / 67 | 189 / 173 |
| Interval tree | 48 / 63 | 119 / 152 | 13 / 16 | 195 / 196 |
| Games YAML | 171 / 171 | 510 / 510 | 99 / 99 | 172 / 172 |
| Portuguese-English phrasebook | 112 / 182 | 301 / 510 | 38 / 75 | 195 / 183 |
| Bread and leavening | 108 / 195 | 282 / 510 | 23 / 46 | 208 / 196 |

Both pairs reproduced the counts in the table. Original code
improved 1.01%, but the priority queue accounted for all 15 net
passes saved per leg. All eight tables retained their pass and
proposal counts. The original 50 gained 0.13%.

**Reject the extra budget.** The priority queue saved 248 and
246 ms. The other four original code prompts together lost 43
and 61 ms, including 42 and 47 ms on the interval tree. Across
the original 50, only eight improved twice and 14 slowed twice.
Excluding the one request with over 1 MB of reads still gave a
small aggregate gain (+0.12%). The six-bit FFN trial already
reached 173 priority queue passes without extra credit.

## Recover recent IDs during sequential MTP fallback

After the [forced handoff](#measured-cost-of-switching-predictors-after-48-blocks),
17 of the interval tree's last 392 IDs were outside the compact
vocabulary. Eleven had occurred earlier in the output. The priority
queue had four such repeats. The [earlier shadow comparison](../history/22-23-fusion/phase22-482.md#same-input-shadow-proposals)
recovered 12 hits from history without displacing any. In the
[matched trace](#measured-cost-of-ring-overflow), 366 compact MTP
heads averaged 375 µs and a 16-row Q6_K gather averaged 4.2 µs.

Collect up to 64 distinct excluded IDs from the anchor and the last
512 committed prompt or output tokens. Append their Q6_K scores to
the Q4_0 online softmax, with zero mass for padding. The 65,812
compact rows use 515 partial maxima. Use entries 515–578 of the
three reduction buffers, each allocated for at least eight rows
of partials with DFlash2. Upload IDs before the first step on the
generation stream. Each sequential step synchronizes before the
next decision. The upload finishes before its host array expires
and before verification can reuse the buffers.

Only sequential fallback with at least two requested proposals uses
this extension. Adaptive DFlash2 requires a zero explicit probability
floor and a 65,536-ID prefix. Dense and sparse step graphs have
separate slots, depth one uses a fixed chain and paired budgeting
requires DFlash2 to be disabled.

Against `0738177`, the trial passed 43/43 CTests including history,
padding, probability and gathered-score checks. Both prefix modes
and all six paired prefill bounds passed. All 716 frozen tokens
matched with zero top-k KL and maximum error, along with 73 finite
logit rows and 1,168 continuation IDs. All four native legs matched
8,192 saved IDs each.

| Native tok/s | A1 | B1 | B2 | A2 | Pooled A / B |
|---|---:|---:|---:|---:|---:|
| Original code | 131.253 | 131.657 | 131.710 | 131.281 | 131.267 / 131.683 |
| Additional code | 149.552 | 149.455 | 149.485 | 149.454 | 149.503 / 149.470 |
| Original tables | 193.270 | 193.129 | 193.114 | 192.991 | 193.130 / 193.122 |
| Additional tables | 228.283 | 228.225 | 228.261 | 228.037 | 228.160 / 228.243 |
| All 16 | 164.666 | 164.804 | 164.837 | 164.570 | 164.618 / 164.821 |

The interval tree switched after 48 DFlash2 blocks in every leg.
Its total passes fell from 195 to 192 in both pairs, saving 36 and
63 ms. The priority queue saved 15 ms on average with unchanged
paired pass counts (189 and 190). The other 14 requests together
lost 3 ms on average. Only three prompts improved in both pairs.
Check the full 56-request HTTP panel because the +0.12% native
result covers few sustained fallback requests.

### Initial HTTP comparison of recent IDs

Against `0738177`, all 224 requests matched the frozen content
deltas with 512 outputs, no cache hits and no retries. Each leg
had 3,489 inputs and 28,672 outputs. The two pairs saved 55 and
53 passes on the original 50. Sixteen prompts took fewer passes
twice, one took more twice. The C++ interval tree repeated the
native 195→192 change; the priority queue used 189 passes and
494→492 proposals in both pairs. All eight tables had unchanged
pass and proposal counts.

| Verification passes | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Original code | 800 | 797 | 797 | 800 |
| Original tables | 472 | 472 | 472 | 472 |
| European and Korean prose plus language pairs | 2,544 | 2,504 | 2,509 | 2,548 |
| Original 50 | 10,027 | 9,972 | 9,977 | 10,030 |
| All 56 | 10,643 | 10,588 | 10,593 | 10,646 |

The two language groups accounted for 79 of the 108 saved passes,
including ten per leg on the English/Japanese guide. The separate
non-Latin prose group had 1,381 passes in every leg.

**Exclude timing.** A1 read 44.00 MB during prefill and 708.03 MB
during decode. The other legs read nothing during prefill and
11.82, 1.88 and 0.37 MB during decode. No major faults. Repeat
all four legs after one full warmup panel per build and record
the switch positions to isolate changes after handoff.

### Warmed HTTP comparison of recent IDs

Repeat against `0738177` after two untimed 56-request panels, one
per build. All 224 timed responses reproduced the frozen text,
usage and accounting. No major faults or prefill reads. Decode
reads were 1.14 / 0.31 / 0 / 0 MB in ABBA order.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A / B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 131.383 | 131.893 | 131.912 | 131.458 | 131.421 / 131.903 | +0.37% |
| Original tables | 192.771 | 192.711 | 192.806 | 192.781 | 192.776 / 192.759 | −0.01% |
| Original 50 | 110.532 | 110.986 | 111.042 | 110.613 | 110.572 / 111.014 | +0.40% |
| All 56 | 115.313 | 115.756 | 115.807 | 115.391 | 115.352 / 115.782 | +0.37% |

Each pair saved 52 passes (10,030→9,978 on the original 50).
The two language groups contributed 39, and the interval tree
saved three after the same 48-block handoff, finishing 64 and
62 ms sooner. One request changed handoff by one block and was
also the only one with over 1 MB of reads. Excluding it, the
other 49 improved 0.39% and saved 49 passes per leg. Of those,
24 advanced fewer than 510 positions using DFlash2. They gained
0.72%, with 17 faster twice and five slower twice. The other 25
had unchanged pass counts and lost 0.02%.

**Keep recent IDs** (`be36481`, integrated at `15f2974`). The
original 50 saved 946 and 893 ms, including a mean 866 ms in
verification. This compares two Gungnir builds. Check the
combined changes separately against Loom.

### Frozen answers with recent-ID recovery

At `15f2974`, all 200 natural responses matched the frozen Gungnir
text, stop and usage (87,513 prompt and 8,282 output tokens). The
[integrated checks](comparison.md#fixed-work-warmup-failure-at-15f2974)
used the same build. At 8,192 context, startup allocation was
25.33 GiB. There were no major faults or prefill reads and 380,928
bytes of decode reads across ten requests.

Compared with the archived `187e2b8` counts, passes fell from
2,456 to 2,453, proposals from 8,089 to 8,086 and acceptances rose
from 5,699 to 5,702. Request 47 saved two passes and 188 saved
one. Request 191 made two more proposals at unchanged pass count.
All three were outside the 138 identical answers, which reproduced
the per-request counts exactly (512 passes, 2,678 proposals, 2,257
accepted). This single run checks correctness only.

## Skip unused predictor fills at a verified stop

In the matched prefix of the [ring trace](#measured-cost-of-ring-overflow),
95 deferred commits had five DFlash2 stores and a complete MTP
fill immediately afterwards. The 24 draft encoder kernels averaged
225 µs in total, then the 14 MTP operations averaged 197 µs. On the
67 one-pass natural responses in the first `73fea66` run, avoiding
these updates at a verified stop could save about 28 ms of the
1,639 ms spent decoding. Keep target commits and the final stream
wait. Single-slot generation resets on the next request, prefix
checkpoints are saved before decode and the public batching API
requires at least two slots. Do not change any batch update.

The trial against `b69babb` passed 43/43 CTests, prefix replay
with and without DFlash2, six paired bounds and 716 frozen tokens
with zero top-k KL and maximum error. All 73 logit rows and 1,168
continuation IDs matched. Prefix replay includes a two-output cap
with cancellation on the verified bonus, then a retry on the same
session. Check only the accepted prefix and the bonus for EOG;
later rows belong to a rejected branch. Ignore EOG when requested.

HTTP ABBA, 67 one-pass natural answers. All 268 responses matched
the frozen content, usage and stop. Each leg used 29,968 input and
246 output tokens, 67 passes and 128 acceptances from 133 proposals.

| Sum over 67 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Prefill ms | 12,503.4 | 12,387.3 | 12,372.2 | 12,412.9 |
| Decode ms | 1,835.25 | 1,752.41 | 1,753.00 | 1,786.08 |
| Client seconds | 14.4795 | 14.2832 | 14.2666 | 14.3432 |

**Exclude this timing run.** A1 read 54.61 MB during prefill and
3.89 MB during decode; the other three legs read zero. No major
faults were recorded. In the clean second pair, decode saved
33.08 ms; of the 76.6 ms client difference, 40.7 ms came from
prefill, which finishes before the change can take effect.
Repeat after a full warmup panel.

**Keep the change.** Warm both the model and the 67 requests with
one untimed control panel, then repeat all four legs. All 268
measured responses matched the frozen answers, stops and usage.
Input, output, passes, acceptances and proposals matched per
request across both experiments. No storage reads or major faults
in measured prefill or decode.

| Sum over 67 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Prefill ms | 12,393.5 | 12,375.8 | 12,406.4 | 12,388.8 |
| Decode ms | 1,779.88 | 1,750.29 | 1,730.08 | 1,775.35 |
| Client seconds | 14.3170 | 14.2688 | 14.2787 | 14.3077 |

Mean decode fell 2.11% (37.43 ms, or 0.56 ms per answer), with
62 of 67 faster twice and all 67 faster by mean. Client completion
fell 0.27% (38.6 ms), with 40 faster twice and 56 faster by mean.
This subset isolates the final fill; it does not measure how often
longer answers finish before switching to MTP.

### Integrated terminal fill suppression (`729399f`)

All 43 CTests, both prefix replays, six paired bounds and the
four eager/cold handoff comparisons passed. All 716 oracle tokens
matched with zero top-k KL and maximum error, as did 73 finite
logit rows and 1,168 continuation IDs. The scheduler passed
stalled-reader, cancellation and reuse checks. Three 196-cycle
width-eight runs reproduced all reference IDs and 784 per-slot
counts per run, with 1,315 commits each.

## Replay sequential MTP after the automatic handoff

Sequential MTP uses the same joint probability threshold (0.4)
to launch another predictor step and to keep a proposal already
computed. At 9 ms per commit, a 2 ms marginal verification row
breaks even at 0.22 extra hits. Test whether keeping more of the
computed proposals can save passes without launching extra steps.

In an isolated probe on `994c5a0`, save the target hidden state
for each committed position after switching predictors. Replay
three MTP steps from each suffix position in reverse order so
that writes affect only the current and later cache entries.
At starts visited during generation, check every recorded proposal
ID and probability for exact agreement. Unvisited starts use the
original cache prefix, which could differ on a new trajectory.

Use one-based [panel](../benchmarks/prompts/phase36-prompts.txt) requests 3, 8, 10, 11,
13, 18, 19 and 20 for development. Reserve 21, 23, 25, 28, 29,
30, 33, 38, 39, 40, 43, 48, 49 and 50 for confirmation of only
the rule selected on development. Keep the handoff unchanged.

| Capture | Requests | Total passes | DFlash2 passes | After handoff |
|---|---:|---:|---:|---:|
| Development | 8 | 1,977 | 505 | 1,472 |
| Confirmation | 14 | 3,522 | 991 | 2,530 |

All 43 CTests passed and 300 oracle tokens matched with zero
top-k KL and maximum error. All 22 saved continuations matched.
Prompt 38 stayed on DFlash2 for 315 passes and finished with a
single target-only pass. This accounts for the one remaining
pass in the confirmation group. The probe replayed 8,101 suffix
positions. It reproduced all 4,002 visited starts after handoff
and 9,777 recorded probabilities. Optimized and sanitizer builds
of the CPU replay agreed.

Estimate time from the development medians for each number of
steps computed and proposals verified. For zero through three,
drafting took 0.0002 / 0.874 / 1.652 / 2.446 ms and verification
took 17.242 / 17.705 / 19.380 / 21.054 ms. Compare launch and
retention thresholds on the eight development requests only:

| Launch / keep second / keep third | Passes | Computed | Verified | Estimated extra ms |
|---|---:|---:|---:|---:|
| 0.4 / 0.4 / 0.4 | 1,472 | 3,581 | 2,836 | 0 |
| 0.4 / 0.3 / 0.3 | 1,459 | 3,545 | 3,061 | 139 |
| 0.4 / 0.25 / 0.25 | 1,453 | 3,528 | 3,177 | 222 |
| 0.4 / 0.2 / 0.2 | 1,451 | 3,526 | 3,302 | 398 |
| 0.4 / 0.3 / 0.2 | 1,456 | 3,541 | 3,180 | 286 |
| 0.4 / 0.2 / 0.3 | 1,454 | 3,530 | 3,183 | 251 |
| 0.5 / 0.25 / 0.25 | 1,464 | 3,311 | 3,064 | 39 |
| 0.6 / 0.25 / 0.25 | 1,491 | 3,071 | 2,899 | 20 |

**Keep the 0.4 threshold.** No alternative improved estimated
time on development. Only the control ran on the reserved set.
These estimates do not replace a paired hardware measurement.

### Charge for the third predictor step separately

On the eight development requests, 598 of the 857 third steps
started with joint probability below 0.9 for the first two
proposals. Only 294 reached verification and 70 were accepted.
Of the other 259, 216 reached verification and 121 were accepted.
Test raising the thresholds to **compute** another proposal while
keeping the 0.4 floor for verification. Use the same captures and
timing model as above. The optimized and sanitized replays agreed.

| Development: launch second / third | Passes | Computed | Verified | Estimated ms saved |
|---|---:|---:|---:|---:|
| 0.4 / 0.4 | 1,472 | 3,581 | 2,836 | 0 |
| 0.4 / 0.7 | 1,489 | 3,224 | 2,709 | 222 |
| 0.4 / 0.9 | 1,505 | 3,049 | 2,596 | 292 |
| 0.6 / 0.4 | 1,495 | 3,278 | 2,734 | 28 |
| 0.6 / 0.7 | 1,509 | 2,994 | 2,628 | 205 |
| 0.6 / 0.9 | 1,525 | 2,823 | 2,520 | 264 |

Compare only 0.4 / 0.9 with the control on the 14 reserved
requests. Estimated fallback time fell from 54,053 to 53,611 ms
(0.57% of full request time saved), improving ten, worsening
three and leaving one unchanged. Computing 881 fewer proposals
and verifying 425 fewer cost 60 extra passes. The interval tree
lost 21 ms. The captures predate recent-ID recovery. Check live
dense fallback with that change in both arms before deciding.

### Third-step launch threshold with recent-ID recovery

Compare `15f2974` and `402c26b` with the same 22 prompts as the
replay. Require joint confidence of 0.9 to launch step three only
in dense sequential fallback from adaptive DFlash2. Keep the 0.4
verification threshold. Both builds include recent-ID recovery.
43 CTests, both prefix replays, six bounds checks, oracle and
continuation checks, scheduler and width-eight parity passed.
After one untimed set per build, each ABBA leg matched all 11,264
reference IDs and 22 decoded texts. Timed legs had zero major faults
and zero input blocks.

| Native decode | A / B tok/s | Change | B faster twice | Passes A / B | Saved ms per pair |
|---|---:|---:|---:|---:|---:|
| Development | 95.73 / 96.72 | +1.03% | 7/8 | 1,962 / 1,984 | 435 / 440 |
| Reserved | 94.59 / 95.11 | +0.55% | 10/14 | 3,455 / 3,509 | 420 / 403 |
| All | 95.00 / 95.69 | +0.72% | 17/22 | 5,417 / 5,493 | 854 / 843 |
| Unchanged handoff | 94.41 / 95.07 | +0.70% | 16/21 | 5,212 / 5,289 | 803 / 779 |

Draft time fell by 1,027 and 1,030 ms. Verification took 176 and
184 ms longer. Only the recipe-card plan switched predictors at a
different point: B2 left DFlash2 after 158 blocks and 405 advances,
versus 163 and 416 elsewhere. Excluding it left a 0.50% improvement
on the other 13 reserved requests. The YAML and Korean requests
reached 510 advances on DFlash2, leaving no third step to suppress.

The two coding prompts together lost 0.04%. The priority queue
needed two extra passes and lost 13 and 11 ms. The interval tree
needed five extra passes but saved 11 and 8 ms. The largest other
losses were the theater design review (22 ms in each pair) and
the desert narrative (14 and 11 ms). Check the warmed HTTP panel
and the unaffected predictor modes before integration.

### Warmed HTTP comparison of third-step confidence

**Keep `402c26b`, integrated at `8c5f4a2`.** Against `15f2974`,
warm each build with all 56 prompts, then run ABBA. The 224 timed
responses matched the frozen text deltas, prompt counts and 511
decode tokens per request. All timed legs had zero storage reads
and zero major faults.

| HTTP decode | A / B tok/s | Change | Faster twice | Saved ms per pair |
|---|---:|---:|---:|---:|
| Development | 95.793 / 96.787 | +1.04% | 7/8 | 458 / 418 |
| Reserved | 94.575 / 95.088 | +0.54% | 10/14 | 456 / 361 |
| Five explanations outside the replay | 110.047 / 110.525 | +0.43% | 5/5 | 109 / 92 |
| Original 25 with MTP fallback | 98.344 / 99.062 | +0.73% | 22/25 | 1,007 / 876 |
| Original code | 131.993 / 131.917 | −0.06% | 1/5 | 0 / −23 |
| Original tables | 192.872 / 192.881 | +0.005% | 0/5 | 15 / −14 |
| Original 50 | 111.099 / 111.556 | +0.41% | 22/50 | 1,089 / 792 |
| All 56 | 115.868 / 116.309 | +0.38% | 23/56 | 1,101 / 771 |

On the original 50 the candidate spent 1,211 ms less drafting
and 264 ms more verifying on average. Passes rose from 9,978 to
10,073. Only the priority queue changed handoff: B2 switched
one block earlier, after 353 instead of 355 advances. The other
24 fallback prompts improved 0.77%. The three fallback losses
were the priority queue (12/17 ms), theater review (20/25 ms)
and desert narrative (11/22 ms). The interval tree saved 10/6 ms.
All 31 requests reaching 510 or 511 advances on DFlash2 kept
their pass, proposal and acceptance counts.

For each build, generate 96 tokens on two requests in four modes:
standalone sequential MTP, paired MTP, explicit 0.4 probability
floor and adaptive DFlash2 with a 2,052-token prompt. Both sparse
requests switched to MTP, after four and seven draft blocks.
All 768 IDs per build and all per-depth cycle, acceptance, rejection
and draft-block counts matched. The gain supports overall throughput;
coding parity still needs a matched comparison.

## Full vocabulary for sequential MTP after frequent exclusions

At `0738177`, the five non-Latin prose requests spent 5.21 s in
drafting over 1,381 passes. In the [forced handoff](#measured-cost-of-switching-predictors-after-48-blocks),
66 of the first 89 committed IDs on the Moon question were outside
the compact vocabulary. Try switching to sequential MTP after 48
blocks if at least half of commits were excluded. Use the existing
three-bit target filter for proposal ranking and confidence only.
Its 206.60 MB scan costs at least 0.94 ms per step at 220 GB/s,
about 0.59 ms more than the compact head. This avoids the extra
200.5 MiB of [Q4_0 expansion](../history/22-23-fusion/phase23-497.md).

Against `729399f`, 43 CTests and 300 oracle tokens passed with zero
top-k KL and maximum error. All four native legs reproduced 4,096
IDs and the eight saved texts. The six affected requests switched
at exactly 48 blocks in both candidate legs. The Rust parser and
radio dialogue controls held at 140 and 271 verification passes.

| Verification passes | Control | Full vocabulary |
|---|---:|---:|
| Moon (Chinese) | 257 | 265 |
| Snow (Japanese) | 292 | 315 |
| Paper (Arabic) | 319 | 309 |
| Printing (Chinese) | 272 | 282 |
| Hanok (Korean) | 316 | 321 |
| Housing (Hindi) | 241 | 252 |
| Total | 1,697 | 1,744 |

**Exclude timing.** B1 incurred 61,600 input blocks (31.54 MB)
on these requests. The other legs incurred none, with zero major
faults throughout. Repeat the entire comparison after one warmup
per build. The extra passes could outweigh the cheaper drafting.

### Warmed full-vocabulary MTP (`6a1f48e`)

Recheck the same two builds, including 43 CTests, both prefix
replays, six prefill bounds, oracle and continuation checks,
scheduler and three width-eight repetitions. All passed. After a
full untimed set for each build, all four timed legs reproduced
4,096 IDs and eight texts apiece with zero major faults and zero
input blocks. The six affected requests again switched after 48
blocks and reproduced the pass counts above.

| Native decode | Control tok/s | Full tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Moon | 86.65 | 86.98 | 21 / 23 |
| Snow | 73.01 | 73.82 | 66 / 88 |
| Paper | 69.01 | 77.44 | 802 / 810 |
| Printing | 81.81 | 81.77 | −6 / 0.4 |
| Hanok | 68.90 | 73.02 | 414 / 424 |
| Housing | 91.03 | 92.35 | 77 / 83 |
| All six | 77.47 | 80.31 | 1,374 / 1,428 |

Pooled throughput rose 3.67%. Draft time fell by 1,186 ms and
verification by 87 ms on average despite 47 extra passes. Paper
and Hanok accounted for 87% of the saving. The other four together
improved 0.72%. Confirm over HTTP and compare with newer draft
policies before integration. The three-bit proposal scores change
MTP ranking and confidence; target verification stays unchanged.

### Warmed HTTP comparison of full-vocabulary fallback

Compare `729399f` with `6a1f48e` in ABBA order after an untimed
56-request panel per build. Each of the 224 timed responses matched
the frozen text deltas, prompt lengths and 511 decode tokens. The
same six requests switched after 48 blocks in each candidate leg.
None of the six incurred storage reads or major faults.

| Decode tok/s | Control | Full fallback | Change | Saved ms per pair |
|---|---:|---:|---:|---:|
| Six handoffs | 77.419 | 80.314 | +3.74% | 1,439 / 1,416 |
| Paper and Hanok | 68.930 | 75.159 | +9.04% | 1,231 / 1,227 |
| Other four handoffs | 82.499 | 83.165 | +0.81% | 208 / 189 |
| Original code | 131.378 | 131.449 | +0.05% | 17 / 4 |
| Original tables | 192.812 | 192.844 | +0.02% | 4 / 1 |
| Original 50 | 110.551 | 111.282 | +0.66% | 1,604 / 1,431 |
| All 56 | 115.333 | 116.042 | +0.62% | 1,604 / 1,430 |

The six switched requests accounted for 94% of the saving on the
original 50. Five improved twice; printing was flat (−0.002%).
Paper and Hanok accounted for 86% of the six-request saving. The
six took 1,744 rather than 1,697 passes, saving 1,183 ms of draft
time and 116 ms of verification on average.

The priority queue and recipe-card plan switched one and five
blocks earlier in A1 than in the other legs. Omitting both leaves
a 0.68% gain on 48 prompts. The only reads were 598,016 bytes in
A1 on requests 11, 16 and 19. Omitting all three leaves a 0.68%
gain on 47 prompts. All legs had zero major faults.

`5edcbac` combines this change with `93561b5` for testing. Only
the compact head receives the recent-ID upload. The full head
already scores those IDs. Keep the 0.4 sequential confidence
threshold and check the interaction with six-bit drafting before
integration. The isolated improvements cannot be added together.

### Full fallback with six-bit drafting

Warm both builds on the same native requests before each A/B/B/A
comparison. All timed legs had zero major faults or input blocks.
Both builds in each comparison matched the frozen IDs and texts.

* `93561b5` vs `5edcbac`, eight requests. The six handoffs improved
  78.669→80.736 tok/s, saving 987/1,009 ms despite 1,696→1,743
  passes. Paper and Hanok saved 722/724 and 341/343 ms. Moon and
  Printing lost 70/67 and 46/51 ms.
* `5edcbac` vs `9575a1a`, 27 requests. Requiring 0.9 joint confidence
  for the third compact proposal saved 788/778 ms (+0.53%). Among
  21 compact requests, 18 improved twice (+0.72% pooled). All six
  full handoffs preserved their proposal and pass counts (−0.007%).

Each build below reproduced all 200 frozen natural answers, stops
and usage (87,513 inputs and 8,282 outputs). The third adds inactive
range filtering to the second.

| Build | Passes | Proposals | Accepted | Passes on 138 matching answers |
|---|---:|---:|---:|---:|
| `5edcbac` | 2,448 | 8,168 | 5,707 | 514 |
| `9575a1a` | 2,461 | 8,074 | 5,691 | 514 |
| `30d5b7a` | 2,461 | 8,074 | 5,691 | 514 |

The compact confidence change needed 13 additional passes across
eight natural answers, all in requests 182–199. Those eight used
640→653 passes and 1,338→1,302 proposals. Another nine kept all
659 passes and used 1,371→1,313 proposals. The remaining 183 kept
their counts. The inactive ranges left each request's counts unchanged.
These single runs check correctness. In a warmed completion comparison,
track both affected groups, the full 200 and the 138 identical answers.
None of the 17 changed requests is among the 138.

### Completion with the compact third-step confidence check

Compare `5edcbac` (A) and `9575a1a` (B) in A/B/B/A order after one
untimed 200-request panel per build. All 1,200 replies reproduced
the frozen text, stop and usage. Each server allocated 25.33 GiB.
All four timed legs reproduced the per-request counts above. Only
request 47 in the A warmup differed from its previous counts.

| Natural answers | A seconds | B seconds | Saved ms by pair |
|---|---:|---:|---:|
| Eight with extra passes | 14.565 | 14.636 | −70 / −72 |
| Nine with fewer proposals at the same pass count | 14.949 | 14.770 | 178 / 179 |
| Other 183 | 66.948 | 66.990 | −60 / −24 |
| All 200 | 96.461 | 96.396 | 48 / 83 |
| 138 identical across engines | 46.347 | 46.454 | −121 / −94 |

On the eight, saving 68 ms in drafting cost 139 ms in verification.
On the nine, drafting and verification saved 85 and 92 ms respectively.
All nine finished sooner in both pairs. Together the 17 saved 108 ms
on average. None incurred storage reads. No major faults occurred.
Timed reads totaled 176/0/144/0 KiB, all on requests 1–10. Excluding
those requests leaves a 78 ms mean saving on 190 answers and a 95 ms
loss on the 129 remaining identical answers.

The 138 kept the same per-request pass, proposal and acceptance counts.
Requests 5, 12 and 29 account for 70 ms of their 108 ms mean slowdown.
Each had one B verification time 28–60 ms above its other three
measurements. Retain all timings. The small full-panel gain (0.068%)
coexists with a 0.232% loss on the shared answers. Recheck completion
against Loom on the integrated build before claiming the earlier
latency advantage still holds.

### Warmed HTTP fallback with six-bit drafting

Compare `93561b5` (A) with `5edcbac` (B) on the full 56 after
one untimed panel per build. All 336 replies matched the saved
text deltas. All requests had zero storage reads and major faults
in prefill and decode. Both servers allocated 24.88 GiB. The six
handoffs occurred at 48 blocks in both B legs. The original 50
measured 112.297 / 112.709 / 112.739 / 112.278 tok/s in A/B/B/A
order. The untimed panels reached 112.319 / 112.756.

| HTTP decode | A tok/s | B tok/s | Saved ms by pair |
|---|---:|---:|---:|
| Paper and Hanok | 70.039 | 75.580 | 1,069 / 1,070 |
| Other four handoffs | 83.658 | 83.486 | −64 / −37 |
| All six handoffs | 78.566 | 80.673 | 1,005 / 1,034 |
| Original 44 without these handoffs | 119.268 | 119.181 | −174 / −103 |
| Original code | 135.456 | 135.377 | −15 / −7 |
| Original tables | 196.208 | 196.152 | −6 / −1 |
| Original 50 | 112.287 | 112.724 | 831 / 931 |
| All 56 | 117.111 | 117.534 | 820 / 938 |

The six switched requests used 1,696→1,743 passes and 3,339→2,837
proposals. Drafting saved 803 ms and verification 86 ms on average.
Snow and Housing improved twice. Moon lost 62/56 ms and Printing
41/49 ms. Without Paper and Hanok, the remaining 48 slowed by
0.089%. The gain on 50 (+0.389%) depends on the workload mix.
Among the other 44, requests 6 and 10 varied in block count.
Excluding those two leaves a 0.416% gain on 48.

With compact confidence enabled, check whether skipping inactive
ranges recovers the losses on Moon and Printing. Compare `be6b126`
with `e905d06` to measure the full handoff and range filtering
together. Both include wider verification. The integrated result
against Loom still needs a matched comparison.

### Interrupted compact-confidence warmup

The first `5edcbac` warmup before comparing with `9575a1a` read
37.65 MB in prefill and 755.84 MB in decode. Four major decode
faults occurred on requests 13 and 14. All 56 replies matched the
saved text. The run stopped before warming the second build.
Exclude it from timing and repeat with two complete untimed panels
per build. Require zero storage reads and major faults across both
prefill and decode in every timed leg.

The interruption matters for which predictor runs. Compared with
the zero-read warmup of **the same build** above, eight replies
used fewer DFlash2 blocks. The full 56 took 10,639 instead of 10,605
passes. Priority queue alone took 189 instead of 173, with DFlash2
covering 169 instead of 510 positions. This is consistent with the
elapsed-time fallback, but the runs do not isolate the cause.

As a separate check, compare the two `93561b5` legs of
[the matched six-bit run](comparison.md#fixed-work-with-six-bit-drafting-at-93561b5)
with both warmed `93561b5` legs above. Only requests 6, 10, 16
and 36 varied in passes or proposals. Priority queue kept 173 passes
and 503 proposals in all four, including the matched leg with
20.95 MB of decode reads on that reply. Keep the existing fallback
rule. Read volume alone does not predict a change of strategy.

### Inactive ID ranges after the switch

On the two Chinese requests, the first 90 and 97 outputs through
the handoff bonus contained 44 and 39 IDs in `[98304,147456)`
and none in `[147456,245760)`. Arabic and Hindi had 60 and 83
in the latter range and none in the former. The unused ranges
stayed empty through all 512 outputs. Japanese and Korean used
both ranges before switching.

Try skipping the unused range in sequential MTP when the other
has at least 32 observations. Save 81.79 or 40.89 MB per step
(0.37 or 0.19 ms at 220 GB/s). Restore full scoring on the first
verified ID in the omitted range. Check graph reuse, stale scores
and the effect of removing probability mass on predictor depth.

### Native comparison of inactive MTP ranges

`9d1551b` includes the verified bonus in the handoff history. Changing
the omitted range invalidates the cached draft graphs. Mask skipped
logits before computing the winner and probability. A GPU test
starts with stale positive logits and checks both ranges, full
scoring, the winner, probability and output guard. Target verification
still uses the whole vocabulary.

All 43 CTests, the 300-token oracle, 47 exact sweep rows, both prefix
replays, six multi-prefill bounds, scheduler checks and three width-eight
repetitions passed. Compare against `6a1f48e` after a full untimed leg
per build. Each timed leg matched 4,096 IDs and eight saved texts,
with zero major faults and zero input blocks.

| Native decode | Full fallback tok/s | Skip inactive range tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Moon | 87.12 | 90.22 | 205 / 198 |
| Paper | 77.72 | 78.67 | 79 / 80 |
| Printing | 82.06 | 84.62 | 190 / 186 |
| Housing | 92.62 | 94.35 | 99 / 104 |
| Four eligible | 84.52 | 86.56 | 573 / 569 |
| All six handoffs | 80.55 | 81.79 | 572 / 589 |

All four eligible requests improved twice (+2.42% pooled). Moon and
Housing each saved one pass. Snow and Hanok used both ranges, and
neither control changed pass count. Across all six handoffs, passes
fell from 1,744 to 1,742 and proposals rose from 2,836 to 2,841.
Draft time fell 530 ms and verification fell 48 ms on average.

The combined candidate `30d5b7a` retains `9575a1a`'s compact-only
recent-ID upload and third-step confidence rule. Optimized and
sanitized CPU tests agreed on the saved histories and 50,000
randomized histories, including reopening a range on a verified hit.

### Combined native comparison of inactive MTP ranges

Warm `9575a1a` (A) and `30d5b7a` (B) on all eight requests, then
run B/A/A/B. Both passed the GPU checks above and 104 prefill seeds.
Every leg matched all 4,096 saved IDs and eight decoded texts. The
B warmup incurred 16 input blocks. Timed legs incurred no input
blocks or major faults. Both builds repeated the same handoff
positions, including 83 advances for Hanok with six-bit drafting.

| Native decode | A tok/s | B tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Four eligible | 84.651 | 86.795 | 598 / 595 |
| Two using both ranges | 73.847 | 73.984 | 30 / 22 |
| All six handoffs | 80.715 | 82.059 | 627 / 617 |
| Two controls without full fallback | 111.868 | 112.092 | 19 / 17 |

All four eligible requests improved twice (+2.53% pooled). Moon and
Housing saved one pass each. The four used 1,108→1,106 passes and
1,886→1,891 proposals. Drafting saved 535 ms and verification 58 ms
on average. The other four requests kept their counts and gained
about 0.2%, so some of the timing difference extends beyond the
filter. Require a warmed reverse-order HTTP comparison on the full
panel before integrating.

### Warmed HTTP comparison of inactive MTP ranges

Warm `6a1f48e` (A) and `9d1551b` (B) on all 56 prompts before
A/B/B/A. Each of the 112 warmup and 224 timed responses reproduced
the frozen output. All timed requests had zero major faults. Only
request 6 in B1 read from storage (53,248 bytes during decode).

| HTTP decode | Full fallback tok/s | Skip inactive range tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Four eligible | 84.469 | 86.534 | 582 / 573 |
| All six handoffs | 80.522 | 81.788 | 594 / 586 |
| Other 46 original prompts | 114.892 | 114.948 | 93 / 105 |
| Original 50 | 111.674 | 112.005 | 675 / 678 |
| All 56 | 116.446 | 116.768 | 671 / 682 |

All four eligible prompts improved twice. They accounted for 85%
of the time saved on the original 50. Each leg switched at the same
output positions on the six handoffs. Moon and Housing saved one pass
each, as in native generation. Mean draft time on the four fell 543 ms.
Excluding request 6 leaves a 0.31% improvement on the other 49.

The two timed B legs reached **112.0057 and 112.0048 tok/s** on the
original 50. Summing `511 / decode_tps` per prompt puts them just
11.6 and 9.8 ms under the 228.125 s budget. The untimed first panel
on B reached 111.894 tok/s. This is a warmed, isolated comparison
between Gungnir builds. Confirm the integrated build against Loom
before claiming repeatable performance at 112.

### Inactive MTP ranges with six-bit drafting over HTTP

Compare `9575a1a` (A) and `30d5b7a` (B) in B/A/A/B order after
one full warmup on each build. All 336 replies matched the saved
text. Both servers allocated 24.88 GiB. As in the native comparison,
all six full-vocabulary handoffs occurred after 48 blocks at the same
positions. The four eligible requests took 1,108→1,106 passes with
1,886→1,891 proposals. All four improved in both pairs, saving
540 ms of drafting and 41 ms of verification on average.

| HTTP decode | A tok/s | B tok/s | Saved ms by pair |
|---|---:|---:|---:|
| Moon | 87.275 | 90.379 | 211 / 191 |
| Paper | 77.787 | 78.738 | 82 / 77 |
| Printing | 82.038 | 84.701 | 195 / 196 |
| Housing | 92.688 | 94.501 | 105 / 106 |
| Four eligible | 84.581 | 86.668 | 594 / 570 |
| All six handoffs | 80.666 | 81.946 | 604 / 583 |
| Original 50 | 113.113 | 113.463 | 740 / 652 |
| All 56 | 117.889 | 118.247 | 809 / 660 |

No major faults occurred. The timed legs read 48, 300, 112 and
40 KiB in decode and zero in prefill. The only reads were on
requests 6 and 10, which also varied in handoff position. Excluding
both from all four legs leaves 113.495→113.857 tok/s (+0.319%),
saving 655 and 719 ms. The four eligible requests had no timed reads.

The original 50 reached 113.4682 and 113.4579 tok/s on B. Both
controls also exceeded 112. This supports keeping the range filter
with full fallback for integrated testing. The control here already
includes full fallback, so the gains on Moon and Printing do not
establish the net effect against `88933ff`. Verify that
comparison separately before adoption.

### Net effect of full fallback with wider forecasts

Compare `be6b126` (A) with `e905d06` (B). Both include the same
bounded numeric forecasts. B adds full-vocabulary MTP after frequent
compact exclusions and skips an inactive range where eligible.
Both passed all 43 CTests, the oracle, sweeps, cancellation, reuse
and nine context runs. At 25.34 GiB, B matched A on all 200 frozen
replies, stops, usage and per-request pass, proposal and acceptance
counts. B read 241,664 bytes in that run. Use it for correctness only.

Run two warmups, then B/A/A/B on the six handoffs and two controls.
All six legs reproduced 4,096 IDs each. The first A warmup incurred
three major faults and switched the Rust control after 48 blocks.
Every timed leg kept Rust on DFlash2 for 140 passes and had zero
reads and major faults. Both timed legs of each build repeated all
pass and proposal counts. B switched after 48 blocks at positions
89, 86, 80, 96, 83 and 110 on the six handoffs.

| Native decode | A tok/s | B tok/s | Saved ms by pair |
|---|---:|---:|---:|
| Moon | 87.830 | 90.469 | 146 / 193 |
| Snow | 73.713 | 73.871 | 52 / −23 |
| Paper | 70.128 | 78.889 | 810 / 808 |
| Printing | 82.377 | 84.820 | 207 / 150 |
| Hanok | 70.157 | 73.682 | 350 / 347 |
| Housing | 92.502 | 94.629 | 126 / 122 |
| All six handoffs | 78.519 | 81.972 | 1,693 / 1,597 |
| Two controls | 112.009 | 111.826 | −35 / 5 |

The six handoffs gained 4.40% despite taking 1,741 versus 1,696
passes. Mean drafting and verification time fell by 1,354 and
167 ms. Paper and Hanok accounted for most of the improvement.
Moon and Printing together saved 354 and 343 ms: 458 ms less
drafting outweighed 148 ms more verification on average. Confirm
the net result on the complete HTTP panel.

### HTTP confirmation of full fallback with wider forecasts

Compare `be6b126` (A) and `e905d06` (B) over HTTP at 4,096 context.
Warm both with 56 requests each, then run B1/A1/A2/B2. All 336
responses reproduced the frozen content deltas. Every leg had
3,489 input and 28,672 output tokens, with 511 decode commitments
per request. The six handoffs repeated the native block, advance
and pass counts in both pairs.

| HTTP decode | A tok/s | B tok/s | Saved ms by pair |
|---|---:|---:|---:|
| Moon | 88.224 | 90.368 | 141 / 134 |
| Snow | 73.792 | 74.195 | 38 / 37 |
| Paper | 69.978 | 78.847 | 815 / 827 |
| Printing | 82.696 | 84.696 | 143 / 149 |
| Hanok | 70.096 | 73.565 | 346 / 342 |
| Housing | 92.384 | 94.577 | 128 / 128 |
| Six handoffs | 78.575 | 81.967 | 1,612 / 1,617 |
| Other 44 | 120.301 | 120.330 | −100 / 192 |
| Original 50 | 113.094 | 113.931 | 1,512 / 1,809 |
| All 56 | 118.364 | 119.179 | 1,496 / 1,809 |

The six gained 4.32%. Drafting saved 1,353 ms per leg and
verification saved 139 ms despite 45 extra passes. Moon and
Printing together gained 2.43%. Original code and tables had
unchanged pass counts (786 and 444) and split by pair: 135.520
versus 135.430 and 204.993 versus 204.568 tok/s.

The strict zero-read check failed. Across prefill and decode the
timed legs read 344/132/268/0 KiB in execution order with zero
major faults. Moon and Paper each read 4 KiB in A2. Exclude all
16 original requests with any reads in any leg: the remaining
34 gained 0.45%, saving 679/658 ms. The four remaining handoffs
saved 655/656 ms. The other 30 were flat (+0.01%). Thus the
fallback gain persists without the affected requests. Do not
attribute the small code or table differences to this change.

The original 50 reached 113.886 and 113.977 tok/s on B versus
113.123 and 113.065 on A. Carry B forward for the combined test
against Loom. These HTTP legs compare two Gungnir builds.

## Skip an inactive vocabulary range in DFlash2

The [adaptive prefix](#size-the-draft-filter-to-the-recent-vocabulary)
reverts to the full 206.60 MB scan when a recent ID is above the
prefix and below the control partition. Check whether those IDs
concentrate in one of two ranges: `[98304,147456)` and
`[147456,245760)`. After 64 outputs, if at least 32 of the last
128 fall in one range and none in the other, skip the unused
range for this draft. Retain both ends of the vocabulary. Prefer
the existing shorter prefixes whenever eligible. The target
always verifies against the original vocabulary.

Omitting 49,152 or 98,304 IDs saves 40.89 or 81.79 MB per scan,
about 0.19 or 0.37 ms at 220 GB/s. Both boundaries align with
the top-16 selector's 2,048-ID partitions. Check that stale
scores at both edges of each gap cannot win, including when
the preceding and following partitions contain the runners-up.
The candidate passed 43 CTests, the 300-token oracle with zero
top-k KL and maximum error, and 50,000 randomized CPU cases
with address and undefined behavior sanitizers.

Native ABBA against `729399f` (`c44ad88` has identical engine
and test sources). Each leg reproduced all 4,608 IDs and nine
texts, with zero major faults or input blocks. Replay the actual
IDs at **every** possible start in the DFlash2 portion, including
those skipped by a previous hit. Count how often the next seven
IDs include one in the omitted range. Time the live requests.

| Request | Eligible starts | Gap hit within seven | Passes A and B | Draft ms saved, pairs 1 / 2 | Decode ms saved, pairs 1 / 2 |
|---|---:|---:|---:|---:|---:|
| Moon (Chinese) | 444 | 0 | 257 | 96.8 / 96.4 | 113.1 / 115.1 |
| Paper (Arabic) | 447 | 0 | 319 | 59.9 / 61.3 | 62.7 / 69.8 |
| Printing (Chinese) | 434 | 0 | 272 | 102.7 / 103.0 | 106.9 / 115.4 |
| Hanok (Korean) | 129 | 7 | 316 | 16.7 / 17.9 | 16.5 / 23.7 |
| Housing (Hindi) | 447 | 0 | 241 | 46.3 / 46.0 | 50.5 / 51.3 |

All five improved twice, 78.450→79.333 tok/s pooled (+1.13%).
The Korean request had one eligible start with the very next
ID in the gap. Only Arabic changed proposal count (570→568).
The Japanese, German, Rust and dialogue requests had no eligible
starts. All nine together improved 0.68%. Check warmed HTTP
across the full panel before adopting the change.

### Interrupted CPU load during the vocabulary comparison

The warmed HTTP run against `729399f` reproduced all 224 timed
responses and all 10,646 passes per leg. The candidate passed
43 CTests, both prefix replays, the oracle and continuation checks,
scheduler checks and three width-eight repetitions. Server counters
reported zero major faults and zero storage reads for timed requests.

**Exclude the timing.** A separate SQLite trace analysis consumed
one CPU core and generated temporary-file traffic until partway
through the final control leg. The original 50 showed an apparent
0.09% gain, but the two pairs saved 347 and 57 ms. The five
eligible requests saved 336 and 287 ms. The remaining 45 saved
11 ms in one pair and lost 230 ms in the other.

All five eligible requests also switched to full-vocabulary MTP
after 48 blocks in the [separate handoff trial](#warmed-http-comparison-of-full-vocabulary-fallback).
That leaves fewer DFlash2 proposals to accelerate.

Using the six native ID histories and the handoff positions from
[the warmed HTTP comparison](#warmed-http-comparison-of-inactive-mtp-ranges),
bound the extra payload that DFlash2 could skip before handoff.
Start at one visible ID and allow each of 48 blocks to advance by
any length from one to eight. At each reachable position keep the
largest cumulative number of extra IDs skipped, respecting the
ordinary prefix filter. Require the observed final position, including
the bonus. Optimized and sanitized replays agreed.

Even choosing the best boundaries independently on each request
removes at most 6.09 GB of logical reads, worth about 27.7 ms at
220 GB/s across the whole panel (0.012% of 228.125 s). On Hanok
seven of eight eligible starts have an omitted ID among the next
seven outputs. Keep the extra DFlash2 filter out of the combined
build. This estimate covers payload only; changed proposal scores
could also affect the number of passes.

## Read BF16 index keys directly on short fills

In 96 aligned DFlash2 passes, the 128-channel BF16 MTP index
projection took 33.68 µs per call with 264.31 raw KiB of fetches.
Try the [short router](latency.md#medium-prompts-narrow-hc-and-router-grids)
reader with eight output tiles. Against `bef330f` the trial passed
43 CTests, including 30 exact, finite router and index shapes,
both prefix replays and the oracle and continuation checks.
All 104 prefill seeds matched per leg. On 48 warmed samples at
up to 128 rows, total prefill time fell by 7.39 and 4.73 ms
(−0.17% pooled); 20 improved in both pairs.

All 8,192 native IDs per leg matched. Each leg used 1,888 passes,
1,685 DFlash2 blocks and 852 wide verifications. Draft time fell
by 16 and 21 ms, but decode took about 6 ms longer in the first
pair and 4 ms less in the second. Only three of 16 requests
improved twice. Pooled throughput was 164.774 vs 164.770 tok/s.
**Reject the new dispatch** and skip HTTP qualification.

## Replay verification depth on the fixed code and table continuations

The [bonus rule](#value-the-target-bonus-when-choosing-verification-depth)
saved passes in simulation but paid for too many wide verifications
on live code. Measure how much time a better width choice could
save at the current draft accuracy. On `15f2974`, retain assisted
DFlash2 throughout each 512-token continuation, including past a
possible automatic handoff. Save the verified hidden state for
each possible anchor. With the prompt and output together below
the 2,048-row ring size, replay the anchors backwards so the
provisional MTP key never overwrites a needed prefix. Check all
seven proposals and probabilities at every visited draft start,
and compare token IDs with the original 16 native references.
This diagnostic excludes sequential fallback. Its timings include
instrumentation and an extra final fill.

### Widen when the first three masks are nearly certain

Use the [older ten histories](../history/27-33-drafting/phase28.md#method) to select a
single rule before testing the fixed code and table continuations.
Keep every narrow decision except the choice between three and
seven proposals. After three hits, the target supplies the fourth
token. A hard fifth token can then cost another pass. Test giving
extra credit for correctly predicting the fourth and moving that
bonus forward to a less predictable position.

Let `J[i]` be the joint probability through mask `i` (one-based).
If `J[3]` reaches a minimum, add `w × (J[4] − J[4+h])` to the
ordinary tail score before comparing with 1.5. This difference
estimates the probability of a first miss on one of the next `h`
masks after four hits. Try minima 0.5, 0.75 and 0.9, weights
0.5, 1 and 1.5 and horizons 1 and 3. Choose the greatest estimated
saving among rules improving at least two of the first six requests
and slowing none. Use the [same costs and exclusions](../history/34-43-serving/phase41.md#verification-cost-gung-564).
The optimized and sanitized C++ runs agreed.

| Replay, minimum 0.9, weight 1.5, horizon 3 | Passes | Wide passes | Estimated ms saved | Throughput change |
|---|---:|---:|---:|---:|
| First six | 1,243→1,236 | 156→167 | 91.9 | +0.30% |
| Last four | 650→644 | 128→135 | 97.3 | +0.58% |

On the last four, the CSV reader, tournament and book exchange
saved 34, 31 and 39 ms respectively. The calendar spent 6.9 ms
on one extra wide pass. These are small modeled savings on
previously studied traces. Check the selected rule unchanged on
the 16 fixed continuations with both historical and measured costs.

### Finish a short remainder in one verification pass

With five to seven output tokens left, even perfect proposals
currently take two passes. Test verifying the entire remainder
when the product of the four, five or six proposal probabilities
reaches 0.8. The bonus supplies the last token. Keep the existing
policy at every other width. Advance each replay independently,
including after a miss. Use the [same historical costs](../history/34-43-serving/phase41.md#verification-cost-gung-564)
and charge an additional 5 ms per attempted wider finish in a
separate sensitivity check for graph setup.

Repeat the calculation for output limits 32 through 512 on each
of the ten archived histories. These are correlated prefixes.
They do not model natural stopping or the switch to sequential
MTP. The optimized and sanitized C++ replays agreed.

| Histories | Prefixes | Attempts | One-pass finishes | Net passes saved | Estimated ms saved | With 5 ms surcharge |
|---|---:|---:|---:|---:|---:|---:|
| First six | 2,886 | 185 | 156 | 157 | 2,108 | 1,183 |
| Last four | 1,924 | 134 | 125 | 126 | 1,750 | 1,080 |

The estimated throughput gains before the surcharge were 0.027%
and 0.040%. Thresholds of 0.5, 0.65, 0.9 and 0.95 also stayed
below 0.04% on the first six. At 512 outputs exactly, the 0.8 rule
changed only one of ten requests, saving an estimated 12.7 ms.
Keep the current cap unless the fixed table histories show a
larger opportunity.

### Results on all 16 fixed histories

The diagnostic build passed 43 CTests and 300 oracle tokens with
zero top-k KL and maximum error. It reproduced all 8,192 reference
IDs. Backward replay at 8,176 positions reproduced the visited
widths and acceptances and all seven IDs and probabilities at each
visited draft start. Forward replay recovered 1,856 passes, 8,372
proposals, 6,320 acceptances and 897 seven-proposal passes. Optimized
and sanitized C++ agreed on all four replays below.

Estimate costs a second way using medians after the first 16 output
positions. Drafting took 3.76, 3.15 and 2.88 ms with the full,
98,304 and 16,384 vocabulary prefixes respectively. Verification
at depths 1, 2, 3 and 7 took 17.36, 18.99, 20.73 and 26.95 ms
on code and 17.30, 18.91, 20.62 and 27.79 ms on tables. These
medians exclude commit and catch-up. For the hindsight estimate,
minimize cost backwards over those four depths, using the actual
first miss at each position. Allow depth zero only for a final
single token.

| Fixed widening rule | Passes | Wide passes | Historical gain | Median-cost gain | Median-cost ms saved / hindsight |
|---|---:|---:|---:|---:|---:|
| Original code | 768→762 | 232→246 | +0.23% | +0.24% | 46 / 2,259 |
| All code | 1,162→1,155 | 399→419 | +0.10% | +0.11% | 31 / 3,551 |
| Original tables | 472→467 | 300→309 | +0.47% | +0.41% | 53 / 1,243 |
| All tables | 694→689 | 498→507 | +0.32% | +0.27% | 53 / 1,498 |

The rule slowed four of eight code prompts and dates, and had no
effect on the three additional tables. Keep the existing threshold.
With the separate 0.8 final-width rule, three original tables and
one original code request saved a pass at 512 tokens, worth 44.6
and 12.7 ms respectively before graph setup. The other six prompts
were unchanged. Across the 481 correlated lengths per request,
original and additional table gains were 0.22% and 0.37%. Test
graph costs before drawing a conclusion about wider final passes.

### Advancing replay of formatted numbers

Use the same captured proposals and median costs. Remove the draft
cost when a forecast supplies a complete seven-token block. The
[strict rule](#stricter-forecast-on-live-proposals) supplied 77
blocks on the eight tables, with one miss. Extending a partially
neural proposal with a forecast changed just one verified block in
62 attempts and saved no time. Drop that variant.

The [formatted rule](#formatted-numbers-in-a-repeated-row) supplied
37 more full blocks, all correct. Conversion took 85 passes instead
of 88 with ten extra forecasts, saving an estimated 122.5 ms.
Powers took 70 instead of 76 with 27 extra forecasts, saving
224.4 ms. No other request changed. Against strict forecasting,
the estimated gains are 0.94% on the original tables and 1.80% on
all eight. Test a bounded parser only after the strict rule declines.
The replay used Q8 drafting without automatic handoff; measure the
effect separately with six-bit draft FFNs and automatic handoff.

The isolated implementation `25cbb57` on `dff1844` reuses the
integer difference rule, limits formatted values to 12 digits
and requires consistent thousands separators across columns.
The plain rule still takes precedence. Variable precision, malformed
groups or a partial row inconsistent with the prediction disable
the formatted offer. The target still verifies every token.

Optimized and sanitized C++ reproduced all 324 additional offers
and the advancing replay exactly. In 50,000 random rounded series,
including descending sequences, every interval contained the next
value. The 46,153 complete offers all agreed with the generated
reference. Mutated separators, incomplete rows, large values and
guarded buffers passed. These are CPU checks; qualify the candidate
against `dff1844` before considering adoption.

### Continue a formatted prediction onto the next line

`25cbb57` stops when the slope bounds allow multiple rounded values,
even if the verified output already contains the distinguishing
digit. It also declines a block that needs part of the next line.
Test both changes on the same 16 histories. Match the partial field
against every value in the interval, declining intervals wider
than four units. Require agreement through the end of the proposed
block. Carry an unambiguous value into the local series for at most
one more line. Keep the plain predictor first.

| Additional work over `25cbb57` | Extra seven-token offers across all starts | Extra offers on advancing path | Passes | Estimated saving |
|---|---:|---:|---:|---:|
| Conversion | 66 | 18 | 85→83 | 103.2 ms |
| Powers | 61 | 8 | 70→70 | 23.1 ms |
| Other 14 requests | 0 | 0 | Unchanged | 0 |

All 127 additional offers matched. The 26 opportunities on the
advancing path include starts reached only after the change. Total
forecasts on the eight tables rose from 114 to 139. Median costs
estimate a 0.80% gain on the five original tables and 0.66% across
all eight. Crossing a newline alone saved 31.7 ms. Also fitting
proportional columns through the origin or copying a previous
column added only 7.2 or 5.8 ms respectively. Omit both rules.

`3916e73` reproduced the independent replay and 451 correct
formatted offers after the plain predictor declined. Across
50,000 randomized rounded series with partial output, all 28,545
complete forecasts matched, including 8,023 crossing into another
line. Optimized and sanitized C++ agreed. These estimates still
use Q8 captures and exclude automatic handoff. Check live against
`25cbb57` with six-bit drafting before adoption.

### Native results for grouped integers and rounded decimals

Against `dff1844`, `25cbb57` passed 43 CTests, the 300-token oracle
with zero top-k KL and maximum error, 47 exact sweep rows, both
prefix replays, six prefill bounds, scheduler checks and three
width-eight repetitions. All four legs matched 8,192 reference IDs.

| Native decode | Passes A / B | Pooled tok/s A / B | Saved ms per pair |
|---|---:|---:|---:|
| Conversion | 87 / 84 | 206.03 / 216.68 | 131 / 113 |
| Powers | 76 / 70 | 228.24 / 251.38 | 210 / 202 |
| Five original tables | 470 / 467 | 196.89 / 199.13 | 188 / 104 |
| Eight tables | 693 / 684 | 209.24 / 213.15 | 413 / 303 |
| Eight code | 1,176 / 1,176 | 140.29 / 140.89 | 258 / −11 |

Only conversion and powers improved twice among the eight tables.
They saved 38/38 and 91/91 ms in drafting. The first control ran
slower even on the unchanged coding requests. The native driver had
no full-panel warmup or storage counters. Use the second pair
(+0.81% original tables, +1.58% all tables) as a sensitivity check
and require a warmed HTTP comparison before adoption.

### Warmed HTTP results for grouped integers and rounded decimals

Warm `dff1844` and `25cbb57` on all 56 prompts, then compare in
A/B/B/A order. All 112 warmup and 224 timed replies matched the
frozen outputs. No timed request recorded storage reads or major
faults. Both builds include six-bit drafting and strict forecasting.

| HTTP decode | A tok/s | B tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Conversion | 205.833 | 216.050 | 118 / 117 |
| Powers | 228.106 | 251.030 | 204 / 205 |
| Five original tables | 197.083 | 198.956 | 119 / 125 |
| Eight tables | 209.343 | 212.920 | 323 / 333 |
| Eight code | 140.813 | 140.899 | 15 / 20 |
| Original 50 | 112.356 | 112.451 | 193 / 189 |

Conversion and powers account for all nine passes saved on the eight
tables (693→684). The other six together gained 0.04%. Only conversion
is in the original 50. The 46 original requests with unchanged block
and advance counts also improved 0.046%, mostly in verification.
Attribute the clearest gains to the two affected prompts.

Each timed B leg cleared 112 tok/s (112.424 and 112.477), as did
both A legs. This checks the incremental change on a warmed server.
The full combination still needs a matched comparison against Loom.

### Native results for forecasts across a newline

`3916e73` passed the same correctness checks as `25cbb57`, including
all 104 prefill seeds and width-eight parity. Warm each build on all
16 requests, then compare `25cbb57` (A) against `3916e73` (B) in
A/B/B/A order. All six legs matched 8,192 reference IDs each. Each
build repeated its pass, block and depth-seven counts per request.

| Native decode | Passes A / B | Pooled tok/s A / B | Saved ms per pair |
|---|---:|---:|---:|
| Conversion | 84 / 82 | 216.68 / 225.80 | 98 / 93 |
| Powers | 70 / 70 | 251.37 / 253.55 | 16 / 18 |
| Five original tables | 467 / 465 | 199.19 / 200.68 | 104 / 87 |
| Eight tables | 684 / 682 | 213.20 / 214.47 | 120 / 107 |
| Eight code | 1,176 / 1,176 | 140.91 / 140.96 | 31 / −11 |

Conversion saved 51/52 ms of drafting and two passes. Powers saved
21 ms of drafting twice without changing its pass count. The other
six tables together saved 6 ms then lost 4 ms. The native driver
does not report storage counters. Check the two affected requests
and the whole panel in warmed HTTP before integrating.

### Warmed HTTP results for forecasts across a newline

Warm `25cbb57` and `3916e73` on all 56 requests before A/B/B/A.
All 336 replies matched, including warmup. Each timed leg had zero
storage reads and major faults in both prefill and decode. The five
original tables used 467→465 passes and the eight used 684→682.

| HTTP decode | A tok/s | B tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Conversion | 215.922 | 224.544 | 91.6 / 90.2 |
| Powers | 250.916 | 253.060 | 16.4 / 18.1 |
| Five original tables | 198.772 | 200.238 | 95.7 / 92.6 |
| Eight tables | 212.755 | 213.982 | 109.6 / 110.7 |
| Eight code | 140.847 | 140.806 | −5.1 / −11.6 |
| Five records | 168.384 | 168.295 | −6.1 / −9.9 |
| Original 50 | 112.411 | 112.415 | 84.4 / −70.0 |

Conversion saved 51 ms of drafting and 40 ms of verification twice.
Powers saved 21 ms of drafting twice with no change in passes. The
other six tables together saved 1.7 and 2.4 ms. Among them,
amortization lost 1.2 and 0.8 ms; Fibonacci saved 6.7 and 2.0 ms.
The priority queue lost 1.2 and 3.9 ms at 173 passes. The other
seven code prompts lost 3.9 and 7.7 ms. No coding counts changed.

The two candidate legs reached 112.405 and 112.425 tok/s on the
original 50. The final control improved to 112.460 from 112.363.
Across 47 original prompts with unchanged block and advance counts,
B lost 7 and 119 ms. **Keep the table improvement** at `88933ff`;
the gain repeated in native and HTTP comparisons. The full panel
split by pair. Recheck the combined policy against Loom.

### Verify longer forecasts in a single pass

On the [16 captured histories](#results-on-all-16-fixed-histories),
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

### Native timing of 12- and 16-row forecasts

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

### HTTP timing of 12- and 16-row forecasts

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

### Integrated wider verification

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

### Stream routed projections at twelve rows

`5383abf` applies the [sixteen-row policy](../history/34-43-serving/phase43.md#gung-562-width-16-expert-locality)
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

### Two isolated follow-ups for wider verification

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

### Extend neural drafts after three matching predictions

If an initial numeric forecast fails, retain all seven neural choices.
At `6082761` on `d37eb89`, require joint confidence ≥0.9 before
trying a numeric forecast after the first four choices. Its first
three IDs must agree with the remaining neural choices. Use the
same overlap test to append another four IDs when the budget permits.
The draft model still evaluates only seven positions and incurs its
full cost. The target checks every appended ID.

Replay the Q8 captures with the same 36/42 ms assumptions for 12/16
rows. On the advancing path, the change extended 34 blocks, 19 to
16 rows. All 34 matched through their final proposal. The five original
tables took 446→433 passes (169 ms estimated saving), all eight
623→604 (269 ms); no code block changed. In comparison, removing
the confidence requirement extended 39 blocks with five misses and
saved an estimated 104/204 ms. Moving the first forecast to offsets
five, six or seven at 0.9 reduced the original saving to 100, 84 or
67 ms. These are exploratory choices on the same histories.

Check all starts where the original predictor declined, including
those skipped in advancing replay. Of 192 extensions at full budget,
191 matched the entire reference prefix. Optimized and sanitized
implementations agreed with an independent reconstruction on 91,319
decisions including 50,000 randomized cases. The six-bit drafter can
change starts, confidence and acceptance. Require live comparison
against the wider baseline before adoption.

Using the measured 38.05/40.99 ms costs on the Q8 histories changes
the estimated saving to 190/289 ms on five/eight tables. Adding 2 ms
to every wide pass leaves 162/249 ms. The wrapped additive rule
alone saves an estimated 40 ms, all on Fibonacci. Combining it with
the neural extensions saves 237/337 ms, with 431/602 passes and
22/32 neural extensions. Both optimized and sanitized replay agreed.
Test each change separately on the six-bit drafter.

On the GPU, `6082761` passed the same 43 CTests, oracle, exact sweeps,
prefix, bounds, scheduler and width-eight checks. The cached runs
included cancellations at outputs 110 and 233, followed by exact
reuse. All nine context tests matched at caps of 8, 12 and 16 rows.
At 16 rows the 512-token sensor continuation took 43 passes against
46 on `aa585c1`. The padded 664-token continuation took 68 against
73, crossing into sparse attention and filling all 2,304 positions.
The first native A/B/B/A comparison against `d37eb89` failed the
storage check. All legs reproduced 8,192 IDs. The five original tables
took 444→431 passes, all eight 621→602, with the same counts in
both pairs. No code prompt widened. However, B1 read 256 input blocks
(128 KiB) during the Python priority queue. It used 122 DFlash2
blocks and 189 passes there, versus 172 blocks and 173 passes in B2,
both A legs and both warmups. The request took 345 ms longer in
the first pair and differed by less than 1 ms in the second. The
elapsed-time fallback can change the handoff point. This run does
not isolate the cause. Exclude the timing and repeat the full panel
in reverse order with another warmup and per-request count checks.

### Six-bit replay of numeric extensions

Capture all 511 possible draft starts for each of the 16 fixed code
and table requests at `ee9a762`. The diagnostic keeps DFlash2 active
throughout, including on the interval tree, and saves verified hidden
states for replay. All 8,192 greedy IDs matched. Check the 8,176
proposal records against the compact vocabulary selection, chosen
depth, accepted prefix and the 1,855 starts visited during generation.
Optimized and sanitized runs agreed.

Charge the measured narrow medians from this capture and 38.05/40.99
ms for 12/16 rows. The last column adds 2 ms to every wide pass
in both arms. Savings are estimates relative to bounded forecasts.

| Policy | Passes, five / eight tables | Saved ms | Saved ms at higher cost |
|---|---:|---:|---:|
| Bounded forecasts | 444 / 621 | — | — |
| Neural extension | 431 / 602 | 205 / 305 | 177 / 265 |
| Wrapped sums | 442 / 619 | 40 / 40 | 36 / 36 |
| Both | 429 / 600 | 252 / 352 | 224 / 312 |

The neural-only replay extended 25 blocks on the original five
tables and 35 on all eight. It reproduced the live pass totals
and the 15/25 and 23/66 counts at 12/16 rows. There were zero
wide misses on the first five and one on all eight, as in the
control. Only Fibonacci benefited from wrapped sums. No code
request widened. The replay does not resolve the storage issue
in the native comparison.

### Focused table confirmation of neural extensions

Repeat `d37eb89` (A) against `6082761` (B) on the eight affected
table prompts using the [focused test tiers](../PLAN.md#experiment-test-tiers).
The previous 16-request trial remains excluded. This retry omits
the eight coding requests, including the unstable priority queue.
The native order was B/A/A/B after two full warmups per build. Each
leg matched all 4,096 frozen IDs and its build's per-request pass,
block, width and rejection counts. The timed legs recorded zero
reads and major faults.

| Decode tok/s | A | B | Change | Saved ms by pair |
|---|---:|---:|---:|---:|
| Native, original five | 205.721 | 209.550 | +1.86% | 232.2 / 221.6 |
| Native, all eight | 225.901 | 230.165 | +1.89% | 345.2 / 325.3 |
| HTTP, original five | 205.686 | 209.406 | +1.81% | 227.8 / 213.5 |
| HTTP, all eight | 225.843 | 230.054 | +1.86% | 336.0 / 326.6 |

HTTP used A/B/B/A after a full warmup per build, 4,096 context and
24.88 GiB allocated per process. All 48 replies matched the frozen
texts and 512-token lengths. Timed requests had zero reads and major
faults. The original five gained in both pairs on every request.
All eight took 621→602 passes, accepting 3,467/3,928→3,486/3,937.
Verification saved 344 and 339 ms while drafting cost 10 and 13 ms
more. The 23 twelve-row passes stayed constant; sixteen-row passes
rose from 46 to 66 with one partial rejection in each build.

Carry `6082761` into integrated qualification. These are paired
Gungnir measurements on tables, separate from the fixed-work Loom
comparison and the changing four-stream target.

### Extend a repeated fragment after a confident neural draft

Can wider verification help code when the numeric predictor declines?
Search earlier output from the same request for a suffix ending with
the seven neural choices. Test eight minimum match lengths from four
to 16, joint confidence thresholds of 0, 0.5 and 0.9, and either
exact matches or one consistent token substitution. Pick the largest
modeled saving on the original five code prompts. Charge the full
neural draft plus the measured table verification cost at each width.

At a minimum of 12 matching IDs and 0.9 confidence, allowing one
substitution saved an estimated 94 ms on the five code replies and
10 ms on the additional three. The dates table lost 84 ms across
eight extensions with no pass saving. Exclude numeric fragments:
copying a changing date from a previous row is unreliable.

`a3869f1` matches the last five verified IDs plus all seven neural
choices against the most recent eligible fragment within 768 output
tokens. It appends eight previously generated tokens, applying the
same substitution, and excludes digits and control IDs. The target
checks all 15 proposals. On advancing Q8 replay the CSV parser saved
four passes, the forest and asynchronous queue one each. Original
code went from 768 to 763 passes, additional code from 394 to 393.
The eight tables were unchanged. Each of the five extensions
accepted four to seven extra IDs before a mismatch.

Across all starts there were 25 extensions, one miss within the
neural prefix and 76 extra accepted IDs. Optimized and sanitized
checks agreed with an independent search on 59,955 decisions,
including 50,000 randomized cases. The digit restriction was chosen
after observing the date regression. The projected gain depends heavily
on one reply, and wide code verification may cost more than wide
table verification.

On the [six-bit capture](#six-bit-replay-of-numeric-extensions),
keep the match length, confidence and exclusions unchanged. The
independent search matched on 59,953 checks including the same
50,000 randomized cases. Across all starts there were 26 offers,
one early miss and 79 additional hits. Advancing by each simulated
accepted prefix and bonus left seven offers, all in code. They accepted
35 additional IDs in total. The parser saved four passes, the
forest, asynchronous queue and Go JSON reader one each. Original
code took 768→763 passes and additional code 395→393. Estimated
savings were 66 and 25 ms. Without the digit exclusion, the dates
table would again lose about 84 ms. With it, all eight tables were
unchanged. Require live confirmation with automatic fallback:
the diagnostic used 179 passes on the interval tree versus 192
on the native control. That request had no extensions.

### Repeated fragments with automatic fallback

Compare `d37eb89` (A) with `a3869f1` (B) on the original five
coding requests and three additional ones. Both runs used A/B/B/A
after one warmup per build. All 4,096 native IDs per leg and all
48 HTTP replies including warmups matched the frozen references.
The HTTP servers allocated 24.88 GiB each. Timed legs in both runs
had zero storage reads and major faults.

| Decode tok/s | A | B | Change | Saved ms by pair |
|---|---:|---:|---:|---:|
| Native, original five | 135.444 | 135.990 | +0.40% | 77.5 / 74.0 |
| Native, all eight | 140.867 | 141.383 | +0.37% | 106.6 / 105.2 |
| HTTP, original five | 135.495 | 136.146 | +0.48% | 87.5 / 93.0 |
| HTTP, all eight | 140.925 | 141.546 | +0.44% | 121.6 / 133.2 |

With automatic fallback the interval tree took 192 passes in both
builds. The original five took 781→776 passes, all eight 1,176→1,169.
All seven sixteen-row passes were partial hits. HTTP acceptance across
the eight rose from 2,912/4,318 to 2,919/4,337. The CSV parser alone
saved 59 and 61 ms. The focused GPU checks covered cancellation at
outputs 321, 351, 390 and 412 and five complete runs with reuse.

Combine with `6082761` at `bc68b54`. Check confidence once, prefer
the numeric extension and try the repeated fragment only if all
seven neural IDs remain unextended and eight extra IDs fit.
Optimized and sanitized replay matched the isolated decisions and
buffer guards at 20,400 seven-token starts across five budgets. No
start qualified for both extensions. Advancing replay used 35 numeric
and seven repeated extensions. The live coding gain is small and
concentrated; check both orders against Loom on the complete panel.

### Short final blocks after numeric forecasting

Reuse an existing dense eight-row graph for four to six proposals
only if the [joint confidence reaches 0.8](#finish-a-short-remainder-in-one-verification-pass)
and all eight rows fit below the sparse boundary and within capacity.
Count at most the requested proposals and one bonus. Roll back the
unused suffix even if every requested proposal matched.

Replay the 16 Q8 histories from a cold graph per request, charging
the measured median cost of eight rows on each widened finish.
Optimized and sanitized C++ agreed. With `3916e73`, the original
tables needed 467→464 passes (37.9 ms estimated saving, 0.30%) and
all eight needed 684→680 (52.5 ms, 0.28%). All 139 forecast calls
were unchanged. Original code saved one pass (11.2 ms, 0.06%).
These estimates exclude automatic handoff.

The isolated build passed 43 CTests, the 300-token oracle, 47 exact
sweep rows, both prefix replays, six multi-prefill bounds, scheduler
checks and three width-eight repetitions. The separate cancellation test enabled
prefix caching with a 4,096-token context. The control rejected that
configuration before generation: a full 4,096-token chunk must
leave room for another token. Use 8,192 for this test on both builds
and retain 4,096 without caching for the timed comparison. The
recorded proposals predict full hits, misses and cancellation at
each of the three depths. Confirm these on the GPU before timing.

At 8,192 context both builds passed cold and warm starts, cancellation
and subsequent reuse. `f9d49a4` exercised six, four and four widened
finishes at depths four, five and six respectively in uncancelled
requests. Two missed at each depth. The control never widened.

Compare `ee52fac` and `f9d49a4` in native A/B/B/A order without
prefix caching. All 8,192 IDs per leg matched. The original tables
took 472→469 passes, saving 48 and 35 ms (193.649→194.258 tok/s).
Squares and cubes, amortization and Fibonacci each saved one pass.
All eight tables improved 205.508→205.906 tok/s, saving 43 and
33 ms. The other five tables together lost 2 and 6 ms. The first
control switched predictors early on the priority queue, taking
189 passes versus 173 in the last control. Even excluding that
prompt, coding saved 240 ms then lost 14 ms. Use a full warmup
before testing both pairs over HTTP.

### Warmed HTTP comparison of short final blocks

Compare `ee52fac` and `f9d49a4` after an untimed 56-prompt leg on
each. All 336 replies matched. No timed request had storage reads
or major faults. Five requests saved one pass each in both pairs:
the priority queue, squares and cubes, amortization, Fibonacci and
one records request. Together they saved 67 and 59 ms, including
56 and 51 ms of verification.

| HTTP decode | Control tok/s | Trial tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Original tables | 193.439 | 193.989 | 39 / 36 |
| Eight tables | 205.269 | 205.608 | 37 / 28 |
| Eight code | 139.519 | 139.536 | −2 / 9 |
| Original 50 | 111.530 | 111.529 | −35 / 32 |
| All 56 | 116.310 | 116.305 | −44 / 23 |

The 45 other original requests lost 102 and 27 ms, largely in
verification. Keep the change isolated. The table gain repeated,
but the original 50 and all 56 were flat with opposite pair results.
Reassess only if longer forecasts still leave enough short finishes
to cover the extra rollback logic.
