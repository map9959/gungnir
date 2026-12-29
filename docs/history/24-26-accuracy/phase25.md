# Phase 25: Qwen4 decode parity (GUNG-513)

**Result:** Native solo improved 1.84% and changing-prompt HTTP C4
improved 3.29% against Phase 24. [Matched HTTP](#integrated-qualification-gung-515)
medians surpassed Loom at 2K, on the 32K essay and at C4, with
effective prefill parity. Short decode trailed 0.39% and
[document-only decode](#fresh-document-only-http) trailed 3.10%.
The [short drafting trials](phase25-524.md) failed to close the
remaining short gap. Numerical parity remains open.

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

## Integrated qualification (GUNG-515)

Release `5e16c0f` on gfx1151, using the same [HTTP controls](#fresh-loom-controls)
and client as Phase 24. Values are medians in tok/s. The 2K client
computes a median of four requests per repetition. Prefill excludes
warmup. C4 measures the overlap of four changing-prompt streams after
three warmup groups; each measured stream generated 400 tokens.

| HTTP workload | Gungnir samples | Gungnir | Loom | Relative |
|---|---|---:|---:|---:|
| Short | 95.43 / 97.90 / 97.88 | 97.88 | 98.26 | −0.39% |
| 2K | 101.105 / 103.775 / 103.770 | 103.770 | 101.565 | +2.17% |
| 32K essay | 96.06 / 100.42 / 100.29 | 100.29 | 92.35 | +8.60% |
| C4 | 220.65 / 222.07 / 222.51 | 222.07 | 218.99 | +1.41% |
| 8K prefill | 3,563.61 / 3,462.79 / 3,454.67 | 3,462.79 | 3,466.84 | −0.12% |
| 32K prefill | 3,110.25 / 3,107.37 / 3,097.18 | 3,107.37 | 3,097.86 | +0.31% |

The 32K essay improved even on the first request, when Loom reported
zero cached tokens. Gungnir TTFT was 10.633/10.675/10.665 s and the
server reported no cache counts. The templates gave Gungnir 33,389
tokens versus Loom's 33,400. Both prefill ranges overlap, as do the
C4 windows. The short median still trails by 0.38 tok/s.

Peak sampled device-wide VRAM plus GTT fell from Loom's 29.238 to
26.745 GiB on Gungnir; C4 peaked at 28.954 and 25.261 GiB respectively.
Gungnir median power was 89.29 W at 8K prefill and 85.00–85.11 W
elsewhere. No HTTP server major faults. Reads at short/2K/32K/C4 were
1.6/5.2/0/59.0 MiB, with 0.1 MiB each for 8K and 32K prefill.

### Against Phase 24

Unprofiled ABBA. A = `23a1a95`, B = `5e16c0f`. One warmup per leg,
three measured runs per leg except one at 32K. Report leg medians
and relative change between their means.

| Native workload | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| 300-output essay | 96.064 | 97.849 | 97.859 | 96.106 | +1.84% |
| 8,143-token prefill | 3,470.983 | 3,468.338 | 3,473.397 | 3,472.236 | −0.02% |
| 33,370-token prefill | 3,142.451 | 3,143.727 | 3,141.423 | 3,140.804 | +0.03% |

The essay kept 149 cycles, 150 accepts and 301 proposals throughout.
Engine allocation for these contexts was 24.736/24.754/25.375 GiB.
The 96-cycle fixed replay committed 645/756/841 tokens per repetition
at widths 8/12/16. The two warm rates were 231.40/231.43, 201.30/201.37
and 194.58/194.12 tok/s. These exclude changing prompts and HTTP.

Changing-prompt C4 HTTP, two measured windows per leg, all 16
valid. Both orders and all four adjacent pairs favored Phase 25:
**214.841 → 221.905 tok/s (+3.29%)** across the eight leg means.

| Order | First | Second | Third | Fourth |
|---|---:|---:|---:|---:|
| ABBA | 212.950 | 220.532 | 222.654 | 219.431 |
| BAAB | 221.698 | 212.248 | 214.733 | 222.737 |

### Sustained solo generation

Isolate sequential drafting on the combined build. A sets
`GUNGNIR_BUDGET_DRAFT=0`; B leaves it unset. One engine per leg,
34,816 capacity, identical lighthouse warmup, reset between requests,
384 output limit with stop on EOG. All output files matched byte
for byte. Use decode after the first token, excluding prefill.

| Prompt | Outputs | A1 / B1 / B2 / A2 tok/s | Change | Cycles |
|---|---:|---|---:|---:|
| French, 8,159 tokens | 384 | 87.115 / 85.891 / 88.469 / 88.180 | −0.53% | 200 → 192 |
| Essay, 33,389 | 384 | 93.781 / 98.441 / 100.779 / 97.192 | +4.32% | 182 → 172 |
| Document, 33,370 | 347 | 102.084 / 108.439 / 109.340 / 105.942 | +4.69% | 147 → 140 |

Both English prompts improved in each pair. The French pairs
disagreed: the new policy verified 435 instead of 388 proposals.
Fewer cycles alone do not guarantee a speedup.

### Fresh document-only HTTP

Repeat the [Phase 24 diagnostic](phase24.md#document-only-32k-control)
without the essay instruction. Use three fresh servers each, order
Gungnir/Loom, Loom/Gungnir, Gungnir/Loom. All six requests generated
128 tokens. Loom reported zero cache hits, Gungnir no cache count.

| Engine | Prompt tokens | TTFT (s) | Decode tok/s | Median |
|---|---:|---|---|---:|
| Gungnir | 33,370 | 10.522 / 10.799 / 10.561 | 109.80 / 108.23 / 109.81 | 109.80 |
| Loom | 33,381 | 10.996 / 11.015 / 11.033 | 108.63 / 113.61 / 113.31 | 113.31 |

Gungnir returned first text sooner in every pair. Its median decode
rate trailed by 3.10%, with one pair reversing. The longer native
continuation above compares two Gungnir policies. It cannot establish
parity with Loom on this separate workload.

### Correctness

* 43/43 CTests passed. Six frozen checks matched 1,016/1,016 IDs,
  zero prompt-final top-k KL and maximum logit error. The additional
  32K oracle matched 128/128 under both default and paired drafting.
* All 8,736 IDs and per-slot counts in 21 fixed records matched
  Phase 24, as did counts in nine mixed-width records. Stalled readers,
  cancellation, slot reuse, swapped histories, four sparse rollbacks,
  the rain lesson and short prefill tails passed.
* Corrected FP32 reports were byte-identical to Phase 24. Story,
  source and ledger matched 690/704, 700/704 and 700/704 forced
  predictions; 438 of 2,112 positions still exceed 0.001 nats.
  [Independent CPU parity](phase24.md) remains open. Loom does not
  expose equivalent forced-ID full-vocabulary logits for ranking.

### Decode profiles

Run separate `rocprofv3` trace and `FETCH_SIZE` passes, matching IDs,
symbols and grids. [Solo](../../../scripts/qwen4_solo.sql) matched all 13,957
dispatches. The same 19 cycles as Phase 24 took 19.163 vs 19.528 ms
of summed device work per cycle. Dense remained at 6.116 ms. Routed
gate/up took 3.870, down 2.348, HC 2.181, draft and catch-up 1.432,
target head 1.071 and GDN 0.476 ms. The respective raw fetch readings
including dense were 686.41, 399.46, 247.95, 194.90, 133.34, 119.39
and 35.26 MB/cycle. These counters undercount known payloads; avoid
using them as DRAM bandwidth.

[Wide replay](../../../scripts/qwen4_wide.sql), six passes per width.
Target-only kernel sums in ms, excluding drafting and rollback:

| Width | Phase 24 | Phase 25 | Gate/up | Down | Wide WMMA | GDN recurrence | Head |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | 25.054 | 23.863 | 6.402 | 3.715 | 6.782 | 1.398 | 1.217 |
| 12 | 33.638 | 31.924 | 10.536 | 5.198 | 7.246 | 1.533 | 2.008 |
| 16 | 38.480 | 36.515 | 13.303 | 6.212 | 7.252 | 1.637 | 2.056 |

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
| GUNG-523 | How much of story replay step 14's error survives a matched-input head replay with FP32 routing? |
| GUNG-524 | [Does sequential drafting generalize to shorter prompts after integration?](phase25-524.md) |

## Retained changes and rejections

These comparisons isolate individual changes. Cycle counts, output
limits and slot populations differ. Measure the combined engine
independently.

* [Sequential confidence](phase25-514.md) cut the 32K essay from
  66 to 58 cycles (+9.31%). Textbook and tutorial improved in both
  pairs. Document-only, dialogue and French results were mixed.
  Keep the original policy below 4,096 prompt tokens. See also the
  [previous-cycle replay](#predicting-the-next-depth-from-the-previous-cycle).
* [Four-slot drafting](phase25-521.md) groups embedding work and
  fills accepted predictor KV from verified rows. It saved 0.135
  ms/cycle at width eight. Changing-prompt HTTP rose 213.995 → 214.747
  tok/s (+0.35%) across two orders with overlapping ranges.
* [Wide dense projections](phase25-516.md) improved fixed widths
  12/16 by 1.32/1.61%. All eight alternate storage layouts slowed
  prefill expansion. Keep the native Q8 weights and width-eight reader.
* [GDN recurrence](phase25-517.md) replays the verified FP32 delta
  and stages committed updates. Solo gained 0.75%, width-eight cycle
  time fell 2.05%. Unrolling two rows cost 10 µs on empty wide rings.
* [Routed experts](phase25-519.md) reserve adjacent groups at width
  eight and reduce four Q4_K rows together. Solo gained 0.19%, width
  eight 0.95%. Prepacked inputs saved only 0.011 ms before conversion.
* [Target screening](phase25-522.md) stores scales in one byte and
  mixes three- and four-bit groups at width eight. Solo and width
  eight each gained 0.51%. Fusing the survivor test and exact scoring
  cost 0.051 ms. All survivors still use the original Q6_K head.
* [Sparse attention](phase25-518.md) tiles scoring, combines index
  preparation and batches exponentials in the gather. The 2K and
  32K probes improved 1.01% and 1.92%. Control variation exceeded
  the 32K gain. The early-exit selector was inconsistent.
* [HC projections](phase25-520.md) use ordered register reductions
  for narrow widths (+0.25% solo), interleaved eight-row up tiles
  and folded down reductions for wide verification. Two separate
  launches lost to interleaving at width 16. The folded down step
  alone saved 0.16/1.05/1.37% of cycle time at widths 8/12/16.

## Fresh Loom controls

Repeat the [Phase 24 HTTP comparison](phase24.md#loom-control-measurements)
with the same client, model, automatic drafting and admission guards.
Two full-capacity servers closed the connection during the Paris
smoke request. Discard both sessions. A fresh launch with a five-second
pause between readiness and the smoke request passed. The cause is
unconfirmed. The long and C4 servers passed on the first attempt.

| Workload | Three timed samples (tok/s) | Median |
|---|---|---:|
| Short | 97.23 / 98.31 / 98.26 | 98.26 |
| 2K | 99.885 / 101.730 / 101.565 | 101.565 |
| 8K prefill | 3,466.84 / 3,468.69 / 3,440.97 | 3,466.84 |
| 32K prefill | 3,099.65 / 3,091.33 / 3,097.86 | 3,097.86 |
| 32K essay | 86.69 / 92.46 / 92.35 | 92.35 |
| Changing-prompt C4 | 218.99 / 224.96 / 218.69 | 218.99 |

The 33,400-token essay had 0/1,024/1,024 cached tokens and
10.837/10.520/10.532 s TTFT. C4 including warmups recorded 9,583
decode tokens, 1,314 traversals and 4,657 accepts in 9,483 proposals.
Long and C4 median power was 84.98/84.99 W. Corresponding peaks
for device-wide VRAM plus GTT were 29.238/28.954 GiB.
The full-capacity session reached 29.194 GiB with median power
84.95 W. Short/2K/32K accepted 948/1,860, 2,259/3,714 and 654/1,266
including warmups. These totals include different request lengths.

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

Graph replay with 32 rotating sets of BF16 router and Q8 shared
weights. Before timing, compare logits, gate, selected IDs, normalized
weights, shared codes and scales, reset counters and group membership
against the separate kernels. Each entry averages the forward and
reverse medians of 21 samples, five replays per sample, µs/layer.
At width one only the control launches separate kernels.

| Variant | 1 | 2 | 3 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Control | 25.941 | 18.490 | 19.109 | 19.622 | 22.887 |
| Join width one | 18.315 | 18.482 | 19.109 | 19.620 | 22.911 |
| Join + DPP maxima and tie selection | 18.214 | 18.502 | 19.123 | 19.630 | 22.901 |
| Join + unroll all 256 ordered adds | 18.207 | 18.484 | 19.121 | 19.633 | 22.860 |
| Join + slot masks at widths 2–4 | 18.324 | 18.451 | 19.074 | 19.621 | 22.877 |
| All three changes with join | 18.224 | 18.453 | 19.105 | 19.609 | 22.895 |

Keep the existing top-eight and grouping algorithms. At width three
the largest mean reduction is 0.035 µs, about 1.4 µs per pass.
The shared and router weights alone total 3.28 MB per layer, about
13.5 µs at 243.5 GB/s. Revisit the routing tail if a different shared
reader exposes more of it. The join alone saves 0.305 ms per one-row
pass in this replay.

**Keep the one-row join.** Restrict it to BF16 routing, Q8 shared
gate/up and the fused one-row expert path that consumes selected IDs
directly. The new test compares both activation sets against the
separate operators, including uniform ties and counter resets.
`qwen4-kernels` passed. M3 and M4 each matched all 300 frozen IDs
with zero top-k KL and maximum error. M3 printing-press essay, 96
outputs, one warmup, two timed runs per leg under `--bench`, no
major faults in the final timed runs. ABBA medians were 59.606 /
60.643 / 60.644 / 59.647 tok/s. Mean leg medians **59.627 → 60.644
tok/s (+1.71%)**. This improves ordinary autoregressive decode and
can help during sustained MTP backoff. It has little opportunity on
the default speculative essay.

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

## Story replay: output head (GUNG-523)

The [Phase 24 matched-router diagnostic](phase24-509.md#story-first-corrected-fp32-greedy-miss)
skips the prompt seed when adding to the summary. Its zero-based
`worst_step=13` is **replay step 14**, position 33 after a 20-token
prompt. The original native KL there was 0.007734, falling to 0.001868
with corrected FP32 router scores supplied throughout. Replay step 13
itself was already below threshold at 0.000389 with matched routes.

In a scratch build of that diagnostic, enable `keep_mixed` in the
output HC call and copy the normalized vector, Q8 bytes, scales and
dense logits at position 33. Discard the initial position-32 probe:
it also read stale normalized storage because the default path skips
that store. The corrected run reproduced the archived 20-step report
byte for byte. Requantizing the captured vector reproduced every
dequantized activation. Replay [the scalar Q6_K decoder](../17-18-decode/phase18-440.md)
on all 248,320 rows with double sums and FP32 outputs. Every case
predicted 324. KL is relative to corrected FP32, in nats.

| Input to scalar head | KL |
|---|---:|
| Matched routes, captured Q8 values | 0.001868236 |
| Matched routes, before Q8 conversion | 0.000336950 |
| External normalized activation, before conversion | 5.21e−14 |
| External activation, native per-32 Q8 conversion | 0.000185832 |

The first replay differs from GPU logits by at most 2.87e−6.
The two normalized inputs already differ by 1.256% relative L2.
Either substitution alone brings this row below 0.001. The error
depends on which activation is quantized; the two effects cannot be
added. A one-row intervention with externally supplied routing does
not qualify a production precision change. Keep the head, frozen
fixtures and thresholds unchanged.
