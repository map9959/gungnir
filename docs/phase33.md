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
