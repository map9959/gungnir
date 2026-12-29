# DFlash2 vocabulary coverage and final verification depth

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Skip an inactive vocabulary range in DFlash2

The [adaptive prefix](selection.md#size-the-draft-filter-to-the-recent-vocabulary)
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
after 48 blocks in the [separate handoff trial](full-vocabulary.md#warmed-http-comparison-of-full-vocabulary-fallback).
That leaves fewer DFlash2 proposals to accelerate.

Using the six native ID histories and the handoff positions from
[the warmed HTTP comparison](inactive-ranges.md#warmed-http-comparison-of-inactive-mtp-ranges),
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
Try the [short router](../latency/merged-prefill.md#medium-prompts-narrow-hc-and-router-grids)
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

The [bonus rule](draft-network.md#value-the-target-bonus-when-choosing-verification-depth)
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

Use the [older ten histories](../../history/27-33-drafting/phase28.md#method) to select a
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
and slowing none. Use the [same costs and exclusions](../../history/34-43-serving/phase41.md#verification-cost-gung-564).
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
including after a miss. Use the [same historical costs](../../history/34-43-serving/phase41.md#verification-cost-gung-564)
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

---

[Previous: Inactive MTP ranges and fallback with wider forecasts](inactive-ranges.md) · [All chapters](../proposals.md) · [Next: Formatted numbers and forecasts across lines](formatted-numbers.md)
