# GUNG-374 — MTP proposal cost by round and width

The archived Phase 15 solo proposal costs **0.871 ms per active round**
versus **about 0.901 ms** for installed Loom 0.3.0 forced MTP. The compact
heads are within roughly 0.01 ms/round. These samples give no evidence for
budgeting another large Q6_K-to-Q4_0 draft-head saving. Four-stream KV
catch-up is worth tracking separately: it adds **0.324 ms/pass** in the
width-eight trace. There is no matching four-stream Loom MTP kernel sample.

## Device dispatch sums

A round proposes one token per participating stream. A pass verifies the
anchors plus proposals. Times below are arithmetic means in ms; the head
is **inside** proposal. Warm means decode-time drafter state catch-up.

| Capture | Passes / rounds / proposed tokens | Proposal/round | Head/round | Proposal/pass | Warm/pass |
|---|---:|---:|---:|---:|---:|
| Gungnir solo, M1 | 19 / 38 / 38 | 0.871 | 0.366 | 1.741 | 0.060 |
| Loom forced MTP, M1 | 146 / 287 / 287 | ≈0.901 | ≈0.355 | 1.772 | ≈0.314¹ |
| Gungnir four streams, M4 | 16 / 16 / 64 | 1.418 | 0.351 | 1.418 | 0.324 |

¹ Loom warm is the audit's typical hybrid warm value, covering both MTP
and DFlash2. Its separate 46.33 ms total includes PLE begin (0.317/pass).
Neither isolates MTP KV fill. The audit's 2.113 ms combines **median**
proposal (1.799) and warm. For means use 258.65/287 and
0.698 × 146/287 for proposal and head per round, respectively, from
[the Loom audit](../../audits/loom-audit-spec.md) §§1.1, 2.1 and 4.1. This amortizes
lookup, confidence control and other proposal work over active rounds.
The audit gives no per-depth timing distribution for Loom.

| Target verify rows | Streams × (anchor + drafts) | Gungnir passes | Mean proposal/pass | Loom forced solo passes |
|---:|---|---:|---:|---:|
| 1 | 1 × (1 + 0) | 1 | 0 | 0 |
| 2 | 1 × (1 + 1) | 3 | 0.850 | 54 |
| 3 | 1 × (1 + 2) | 10 | 1.666 | 43 |
| 4 | 1 × (1 + 3) | 5 | 2.775 | 49 |
| 8 | 4 × (1 + 1) | 16 | 1.418 | — |

Solo includes the final zero-draft pass. Over the 18 drafting passes alone
proposal averages 1.838 ms. M4 costs 0.354 ms per proposed token, including
0.088 ms of shared head time. That measures batch amortization; the four
rows advance together. Loom's 2.828 ms MTP median (1.058 head) covers five
mixed two/three-stream tail passes of unknown round mix. The 2.523 ms
steady C4 proposal is DFlash2. Forced C4 throughput and aggregate acceptance
cannot supply the missing M4 round time.

## Counting and scope

* Sort each archived kernel CSV by start timestamp. Sum end minus start
  in ns, divided by 10⁶. Exclude initialization, prefill and its first
  target selection per stream. Start at `embed_init` immediately before
  MTP EH prep (four such input sequences for M4); include intervening
  dispatches through compact argmax and stage 2, plus M4 draft scatter.
  Cross-check each pass against target stage-1 grid Y. Exclude external
  copies, target verification, GDN commit, launch gaps and host waits.
* Proposal totals are 33.088 and 22.682 ms (solo and M4); round medians
  0.832 and 1.388. Separate 13-dispatch sequences from the same input
  start through `kv_store_only` cost 1.135 ms for 8 fills and 5.191 ms
  for 49 fills (0.142 and 0.106 per fill). Proposal plus fill averages
  1.801 and 1.742 ms/pass respectively.
* `qwen4_mtp_q4_0_head_argmax` alone averages 0.363/0.349 ms (M1/M4);
  adding the immediately following stage 2 gives the table values.
  Both grids have 515 groups of 256 threads. `mode-mtp.json` reports
  `draft_vocab=65536`; that setting and launch geometry alone cannot
  establish the exact special-token set. Cross-checking `special_start`
  in `qwen4_engine.hip` against installed `mtp_compact_head_weights.loom`
  confirms both banks use IDs 0–65,535 and 248,044–248,319: 65,812 physical
  Q4_0 rows of 1,152 bytes each. Loom's greedy M1/M4 kernels produce
  partials; `head.loom` launches
  a separate reduction for winner and probability. The audit does not
  itemize that reduction. Confidence work and reduction boundaries remain
  unmatched. Target LM heads and load-time conversion
  are outside these draft figures.

## Longer control and provenance

The separate unprofiled 300-output control has 149 passes at depths
0/1/2/3 (1/35/73/40), 150 of 301 drafts accepted (49.83%), 299/149 =
2.007 decoded tokens/pass and median 78.244 tok/s. Summed `draft_ms`
is 289.14–289.26 ms per repetition (~1.94 ms/pass, wall accounting).
Loom forced MTP accepted 153/287 (53.31%), yielding 299/146 = 2.048
tokens/pass with a 0.85 confidence cutoff. Different prompt lengths
(29 vs 40), policies, capture lengths and profilers preclude attributing
throughput or acceptance differences to the head. The short kernel
captures are independent of this control and predate the Phase 16 base.

Offline only. Loom runtime `e2c41a72`, card program `da364845` per the
audit; forced MTP uses its `single-full` summary, not a fresh IRPF decode.
SHA-256 of the evidence:

| Artifact | Digest |
|---|---|
| Phase 15 solo kernel CSV | `dacb0a870da071bc8627b807984797c0fcba35f093df05deb0794d6a970308dc` |
| Phase 15 width-eight kernel CSV | `312cebeb48b66f31640cecc5adea0ff05b956fb57717d82b19c9f207040e5fd1` |
| `mode-mtp.json` | `042c783eac4691f2a974106063b29d7f7e6c771d952893926ed2394eb9b956ef` |
| Installed `mtp_compact_head.loom` | `620c008b8910ee9717167fc05821aa9421d6fff4185f918879ff476a0e69d7e1` |
| Installed `propose.loom` | `7d4edba84e3ef4622125a4436937e658bdc4832584596dc178ccd9747197ad90` |
