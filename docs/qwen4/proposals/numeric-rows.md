# Numeric forecasts from completed rows

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Numeric continuation from completed lines

Can a repeated record bypass the neural draft pass? At every possible
seven-proposal start in each [native ID stream](../../history/34-43-serving/phase43.md#native-screen),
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
At [3.48 ms per draft interval](../comparison/early-prefill.md#fixed-work),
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
assumes hindsight. At the [measured 3.18 ms draft interval](../comparison/draft-network.md#combined-draft-network-changes-187e2b8)
the 76 successes would save about 242 ms if the whole interval
were avoidable at unchanged verification cost. The observed gap
was 787 ms per panel. The last column takes the first available
forecast, advances by the accepted prefix plus one and moves one
token when no forecast is available. A live neural draft can step
over those starts. Check actual pass counts before using the rule.

### Native trial and stricter forecast

The diagnostic build on `bef330f` passed 43 CTests and all 300
oracle tokens with zero top-k KL and maximum error. Each leg of
the [native comparison](../../history/34-43-serving/phase43.md#native-screen) matched all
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

---

[Previous: Proposal reuse, filtering and natural stops](selection.md) · [All chapters](../proposals.md) · [Next: Verification depth and draft network traffic](draft-network.md)
