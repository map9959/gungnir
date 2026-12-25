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
| GUNG-523 | How much of story step 13's error survives a matched-input head replay with FP32 routing? |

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
dequantized activation. Replay [the scalar Q6_K decoder](phase18-440.md)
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
