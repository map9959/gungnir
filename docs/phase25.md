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

## Predicting the next depth from the previous cycle

Reuse the [Phase 24 proposal capture](phase24-504.md#cost-and-proposal-replay)
to check whether acceptance history can replace a mid-chain probability
decision. The archived file contains 375 records per request: **124**
complete triples followed by a pair and a singleton. The earlier report
described 125 complete triples. Check position and depth on each triple;
score the first 121 anchors with three reserved for lookahead. Advance by
one plus the accepted prefix, charging a proportional final cycle at the
boundary. Use 17.10/18.10/20.90/23.45 ms for depths 0/1/2/3. Compare to
`DraftDepth` on those same anchors. Positive numbers indicate faster
modeled decode; means weight each of the five prompts equally.

| Next-cycle policy | Development | Short holdout |
|---|---:|---:|
| Always one after initial depth two | −8.44% | −5.36% |
| Always two | +1.01% | −0.10% |
| Always three after initial depth two | +0.20% | −4.29% |
| Floor the normal suggestion at two | +0.03% | −0.97% |
| Three after full acceptance, otherwise two | +0.61% | −1.48% |
| Also require last accepted probability above 0.8 for three | +0.84% | −0.78% |
| One on a total miss, three on any hit | −0.40% | −2.11% |
| Cap at two after a full hit below 0.5 probability | +0.31% | +0.02% |

Reject these shortcuts. Even with free probability readback the strongest
holdout mean buys under 0.01 ms per cycle. Live multi-hit predictor KV
can differ from this one-anchor capture. Require evidence on longer
outputs and include any extra probability or synchronization costs
before promoting a policy.
