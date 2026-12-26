# Phase 33: automatic DFlash2 settings and scheduling sensitivity

## Using the drafter

Pass `--model "$MODEL" --dflash2 "$DRAFT"` to `gungnir-serve` or
`gungnir-bench`. Both infer M4, depth 7 and a 65,536-row MTP prefix.
Explicit arguments take precedence regardless of order. Depth 4–6
keeps its prior vocabulary default. Omitting the draft checkpoint
leaves the ordinary CLI defaults unchanged.

Eligible greedy depth-seven requests now start with MTP-assisted
DFlash2, compact proposals when the solo screen fits, and relative
fallback. These are the two [Phase 32](phase32.md) changes together
with Phase 29 assistance. Expect workload variability, including
the Japanese regression recorded there. Exact target verification,
memory limits and the 8,192-position cutoff still apply.

For controlled comparisons, `GUNGNIR_ADAPTIVE_DFLASH2=0` restores
legacy nonadaptive drafting. Mode 1 selects the earlier unassisted
policy. For assisted mode, `GUNGNIR_COMPACT_DFLASH2=0` and
`GUNGNIR_RELATIVE_DFLASH2=0` disable each new optimization separately.
The engine reads these variables at initialization.

## Scheduling sensitivity

One fresh HTTP server per engine, same gfx1151, Qwen4-35B-A3B-UD-Q4_K_XL
and Q8_0 drafter. Automatic Loom 0.3.0, full preset. Temperature zero,
thinking off, essay warmup then eight user messages in the order below,
512 generated tokens, 511 after the seed. Compare request counters
and streamed response text. Loom reported no cached prompt tokens.
Prompt formatting differs, so these are end-to-end comparisons.

| Prompt | Gungnir tok/s | Loom tok/s | Passes G / L | Accepted G / L |
|---|---:|---:|---:|---:|
| Original museum | 124.52 | 163.83 | 183 / 122 | 328 / 389 |
| Append “Please show your reasoning clearly.” | 127.26 | 176.23 | 169 / 112 | 342 / 399 |
| Rephrase as gallery routes W–Z | 116.44 | 132.40 | 191 / 162 | 320 / 349 |
| Substitute factory jobs and workstations | 118.99 | 125.69 | 187 / 182 | 324 / 329 |
| Five rooms, eight tours | 117.45 | 152.65 | 189 / 134 | 322 / 377 |
| Ask for a Python enumerator and tests | 134.39 | 144.56 | 164 / 144 | 347 / 367 |
| Seven-team round robin | 122.90 | 126.85 | 186 / 182 | 325 / 329 |
| Five friends exchanging books | 111.98 | 160.70 | 209 / 127 | 302 / 384 |

All 16 requests completed on the first attempt. Passes plus accepts
equal 511 in every row. For the original, Loom proposed 513 versus
498 and accepted 61 more. It spent 25.57 ms/pass versus 22.43 for
Gungnir. The largest pass difference was on book exchange.

The responses differed within the first three bytes in all eight
cases. Loom counted 11 extra prompt tokens each. In the museum case
Loom emitted a Markdown schedule and began recounting visits; Gungnir
was explaining the constraints. Lines starting with `|` accounted for
382 versus zero characters. Repetitive formatting could help acceptance,
but the factory answer also had a table and only a five-pass advantage.
The data show sensitivity to wording and continuation, with no evidence
that the exact original is singled out. One run per request cannot
identify tuning history or separate drafter quality from text difficulty.
An identical-prefix replay would address the latter.

## Checks

43/43 CTests passed. Both automatic settings and the legacy opt-out
matched 300 oracle tokens with zero top-k KL and maximum error.
Automatic native replay matched 1,024 C++ and scheduling IDs. Both
CLIs rejected explicit M3 and incompatible depth three with DFlash2.
