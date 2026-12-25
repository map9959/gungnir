# Phase 25: Qwen4 decode parity (GUNG-513)

Start at [Phase 24](phase24.md), qualified tip `23a1a95`. Keep the
original UD-Q4_K_XL shards, FP16 KV, full Q6_K target with exact
screening, M4 depth three, 65,536 draft prefix and four predictors.
Compare default settings against Loom 0.3.0 (`da364845`) on the same
gfx1151. Report changes to optional modes separately.

## Performance budget

| HTTP workload | Phase 24 tok/s | Loom tok/s | Time to save at fixed yield |
|---|---:|---:|---:|
| Short | 96.000 | 98.220 | 2.26% |
| 2K | 101.055 | 101.425 | 0.36% |
| 32K essay | 88.450 | 91.650 | 3.49% |
| Changing-prompt C4 | 212.336 | 215.902 | 1.65% |

The 300-output native essay took 149 cycles for 299 tokens after
the seed. The short HTTP difference corresponds to about 70 ms per
request, or 0.47 ms per cycle at that yield. For C4, saving 1.65%
of a 30.23 ms fixed replay cycle would save 0.50 ms. Changing prompts
also exercise PLE misses, unequal slot lifetimes and graph construction.
Use the HTTP windows to judge C4, and keep the 32K essay instruction
separate from the document-only diagnostic. Retest both prefill sizes
and peak residency with the same telemetry as Phase 24.

## Investigations

| Ticket | Question |
|---|---|
| GUNG-514 | Can a confidence policy reduce long-context passes on held-out requests without losing short throughput? |
| GUNG-515 | Can the router and shared expert save time at the widths that dominate the integrated run? Qualify combined changes independently. |
| GUNG-516 | Can the dense Q8 reader reduce traffic while sharing weights with prefill? |
| GUNG-517 | Can verification avoid GDN state traffic while preserving exact rollback? |
| GUNG-518 | Which sparse attention and selection costs remain exposed at long contexts? |
| GUNG-519 | Can routed projections reuse more data across real expert groups? |
| GUNG-520 | Can HC eliminate intermediate writes while preserving FP32 residuals and reduction order? |
| GUNG-521 | Can C4 amortize predictor and catch-up work across slots? |
| GUNG-522 | Can exact vocabulary screening reduce passes or survivor cost at narrow and wide verification widths? |

## Router and shared expert

Phase 24's 40-output trace shows 14.58 µs of routing and 13.07 µs
of shared gate/up per layer at width one. Joined grids at widths
two through four took 17.52, 18.03 and 18.59 µs. A comparable join
could save 0.4 ms per one-row pass. But the full 300-output control
had only one such pass, versus 35, 73 and 40 at widths two through
four. Even removing the entire one-row pair would save under 0.04%
of total decode time. Also test the last router block's top-eight
selection and grouping at the common widths. Each microsecond
saved across all 40 layers is about 0.19% of the average solo cycle.
