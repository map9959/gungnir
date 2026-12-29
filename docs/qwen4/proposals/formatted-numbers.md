# Formatted numbers and forecasts across lines

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Advancing replay of formatted numbers

Use the [captured proposals and median costs](draft-coverage.md#results-on-all-16-fixed-histories)
from the verification depth replay. Remove the draft
cost when a forecast supplies a complete seven-token block. The
[strict rule](numeric-rows.md#stricter-forecast-on-live-proposals) supplied 77
blocks on the eight tables, with one miss. Extending a partially
neural proposal with a forecast changed just one verified block in
62 attempts and saved no time. Drop that variant.

The [formatted rule](numeric-rows.md#formatted-numbers-in-a-repeated-row) supplied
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

## Continue a formatted prediction onto the next line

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

## Native results for grouped integers and rounded decimals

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

## Warmed HTTP results for grouped integers and rounded decimals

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

## Native results for forecasts across a newline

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

## Warmed HTTP results for forecasts across a newline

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

---

[Previous: DFlash2 vocabulary coverage and final verification depth](draft-coverage.md) · [All chapters](../proposals.md) · [Next: Twelve- and sixteen-row verification](wide-verification.md)
