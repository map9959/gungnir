# Predictor switching and verification cost

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Measured cost of switching predictors after 48 blocks

The [historical walks](../../history/27-33-drafting/phase31-544.md) estimated the cost of MTP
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
requests are a diagnostic subset of the [original 50](../../benchmarks/prompts/phase36-prompts.txt).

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
to recover the [820 ms gap](../comparison/early-prefill.md#fixed-work) on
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
18 dispatches. In the [matched control](../comparison/early-prefill.md#fixed-work)
decode storage reads on the original code prompts fell from 107.2
to 16.3 MB between legs and verification from 22.00 to 21.59 ms/pass.
Tables read 14.3 and 11.7 MB, with 25.21 and 25.09 ms/pass. The
timing differences do not isolate storage cost.

Extend the [four-stream graph split](../../history/22-23-fusion/phase23-489.md) to dense
single-slot speculative verification, keeping the graph choice
independent of cache hits. Submit layer zero before fetching misses
and publish before layer one. Test whether this saves 0.3 ms on a
pass with reads, and check overhead separately on warm requests.

**Keep the split.** Against `2819403`, the candidate passed 43/43
CTests and all 300 frozen IDs with zero top-k KL and maximum error.
Each [native leg](../../history/34-43-serving/phase43.md#native-screen) matched all 8,192 IDs.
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

The [matched trace](draft-network.md#measured-cost-of-ring-overflow) put routed
gate/up and down at 14.23 ms per eight-row pass. Try six live expert
rows while keeping the full eight-row dense computation. When all
seven masks are available for assisted dense verification and the
ordinary policy selects three, offer five if the joint probabilities
through masks four and five sum to more than 4.1/6. This prices each
extra hit at 6 ms and each omitted expert row at 1.4 ms, leaving
32.545 − 2.8 − 25.645 = 4.1 ms above the three-proposal cost.
The [teacher replay](../../history/34-43-serving/phase41.md#verification-cost-gung-564) without fallback
estimated gains of 0.45% on the first six histories and 2.00% on
the last four.

Compare against `187e2b8` before the solo PLE split. Use a separate
graph for padded passes, omit the two suffix rows from the expert
groups and truncate history to the committed prefix. The candidate
passed 43/43 CTests including six-row routing and 300 oracle tokens
with zero top-k KL and maximum error. All 8,192 IDs per leg matched
in the [native screen](../../history/34-43-serving/phase43.md#native-screen).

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

Use the [advancing replay](selection.md#cpu-replay). Compare all other masks,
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
Across the [aligned Rust and conversion-table trace](draft-network.md#measured-cost-of-ring-overflow),
the exact narrow survivor gathers took 12.88 ms across 181 passes.
The wide and draft gathers shared a kernel, so their combined
9.58 ms over 225 passes is an upper bound on wide gather savings
averaged over all passes.

Estimate the effect of channel weighting on the residual bound.
Normalize each [stored Q8 query](../../history/24-26-accuracy/phase25-522.md#replay) to unit norm.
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

---

[Previous: Six-bit drafting and frozen answers](six-bit.md) · [All chapters](../proposals.md) · [Next: Recent tokens and verified stops](recent-tokens.md)
