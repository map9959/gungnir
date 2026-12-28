# Reusing DFlash2 predictions after a rejection (GUNG-559, GUNG-560)

**Reject this approach on the archived traces.** A rejected proposal
sometimes has the verified replacement among its 16 candidates.
The selector can then recompute the next three choices using that
replacement, without another draft network pass. Even when those
choices are accurate, spending a four-row verification on them can
displace a more productive eight-row pass.

## CPU replay

Use the [all-position histories](phase28.md#method), the assisted
selector and [historical cycle costs](phase41.md#verification-cost).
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
the [table drafting interval](phase43.md#http-decision) of 3.54 s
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

## Size the draft filter to the recent vocabulary

The [adaptive filter](phase43.md#adaptive-dflash2-draft-filter)
still reads 82 MB per covered pass. In the archived native ID streams,
six of eight table requests have at least 370 positions with all 32
recent IDs below 16,384. A 16,384-ID prefix can save another 68 MB or
0.31 ms per such pass. Test rounding the highest recent ordinary ID up
to a whole 2,048-ID partition with a floor of 16,384. Keep the original
full-vocabulary fallback on exclusions and retain all control IDs.

In native ABBA on the [16 alternating prompts](phase43.md#native-screen),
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
[fixed-work HTTP comparison](phase43.md#http-decision) against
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
the [matched Loom rates](phase43.md#fresh-comparison-with-loom-030).
