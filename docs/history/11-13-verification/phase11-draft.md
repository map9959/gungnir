# Phase 11.3: Qwen4 MTP proposals (GUNG-300)

**Keep the contextual 32K option.** At the same budget it removes two
verification cycles each on code and JSON, improving verified throughput
by 4.8% and 5.4%. Prose is flat. The 65K setting remains available.

## What the local Loom package scores

I inspected the [Phase 10 package](../09-10-baselines/phase10-loom.md#inputs-and-storage).
`program/propose.loom` runs history lookup before neural prediction. The
recursive state is the four raw streams before the output mixer, as in
Gungnir. `kernel/mtp.loom` normalizes all 8,192 hidden elements together
and the 2,048 embedding elements separately. `mtp.loom` rounds the two
projections independently before BF16 addition. Gungnir uses per-stream
hidden RMS and a concatenated projection (Q8 activations in decode).
Loom loads a separate Q8_0 predictor; Gungnir uses the target file's
block 40. The [previous normalization trial](../09-10-baselines/phase9-norm.md) changed
greedy results, so I left conditioning intact.

`mtp_compact_head_weights.loom` prepares Q4_0 rows 0–65,535 and
248,044–248,319 from Q6_K. `head.loom` uses the compact argmax for
greedy requests. The 2.25-bit MTP sketch serves single-row sampling.
The proposal loop can shorten chains on low confidence. The package
documents depth three for MTP under the seven-draft hybrid preset.
Phase 10's 160/312 short-request acceptance combined routes.

I forced `drafter="mtp"` in a separate local preset and in each greedy
request, with `minimum_probability=0.85`, thinking disabled and the
same user messages and output limits listed below. One row, 4,096
context, 256 prefill, one continuation epoch, no checkpoints, 28 GiB
elastic pool. Sampled system VRAM plus GTT peaked at 28.54 GiB. All
four prompts reported zero cached tokens. Per-request `/metrics`
deltas (`draft_accepted_inputs / draft_proposed_tokens`) were:

| Workload | Input → output | Loom forced MTP |
|---|---:|---:|
| Prose | 40 → 300 | 153/287 |
| Code | 31 → 128 | 84/111 |
| JSON | 75 → 128 | 95/95 |
| Reasoning | 68 → 128 | 83/101 |

These counts include the lookup path and measure actual draft volume.
They do not expose individual proposal IDs or neural-only accuracy.
Loom's chat template adds eleven input tokens. Its completions include
a Markdown fence on JSON and a heading on code. The two engines can
follow different continuations, so the fractions cannot isolate the
effect of head precision or hidden normalization.

## Candidate

In the Phase 10 MTP `FETCH_SIZE` profile, two consecutive 65,536-row
Q6_K draft dispatches took 565 and 563 µs (40 VGPRs, zero scratch,
counter readings 54,374 and 54,379). Each reads 110.1 MB of logical
weights. Halving the scan saves about 0.28 ms per proposal at that
rate, before gather overhead. Losing even a few accepted drafts can
erase the savings.

For single-request Q6_K MTP at `--draft-vocab 32768`, score a prefix
of 25,286 tokens, 6,970 winners from consecutive 32-token buckets of
the remaining vocabulary, and the last 512 committed input IDs. The
bucket scores come from the previous committed target distribution.
Copying recent IDs protects repeated text when its next token scored
poorly one position earlier. Repeats and zero padding count toward the
fixed budget so graph dimensions stay constant. Each step scores these
rows with its own MTP hidden state. The target still scores all 248,320
rows and verifies the entire accepted prefix. Depth selection, rollback,
DFlash2 proposals and the existing 16K and 65K settings stay unchanged.

## Measurement

Release, ROCm Clang 22.0.0, gfx1151, original Qwen4-35B-A3B-UD-Q4_K_XL
weights, FP16 KV, 8,448 capacity. All 36 CTests passed. A temporary
C++ driver used the benchmark oracle reader, checked the last prompt
logits and compared every generated ID against frozen greedy outputs.
Each process loaded one engine and ran the following prompts in order
with thinking off, fixed output lengths and speculative statistics on:

* Prose (29 → 300): `Write a detailed 300-word essay about the history of the printing press.`
* Code (20 → 128): `Write a C++ function for binary search`
* JSON (64 → 128): `Output ONLY JSON lines for 20 user records with sequential id, name and email. Start with {"id":1,"name":"User 1","email":"user1@example.com"}. Use exactly the same keys and pattern, no spaces between fields.`
* Reasoning (57 → 128): `A train leaves at noon traveling 60 km/h. Another leaves at 13:30 from the same station at 90 km/h. Explain when the second train catches the first and verify the distance.`

### MTP depth up to three

Under `scripts/run_gpu.sh --bench`, A used the Phase 10 release with
65,536 prefix rows and B used `d924222` plus the candidate. After a
candidate correctness pass, ABBA used one warmup and two timed runs
per prompt per process. Both arms matched all 684 generated IDs on
every pass, with zero prompt top-64 KLD and max logit error. B also
matched 64/64 at each of 2,048 and 4,096 input tokens with zero prompt
KLD and max error. Rates below are verified tokens per millisecond
excluding the first token, median [min, max] over four timed samples.
Draft times are request means and can include deferred commit work.

| Prompt | A | B | Accepted/proposed A → B | Cycles A → B | Draft ms A → B |
|---|---:|---:|---:|---:|---:|
| Prose | .06865 [.06774, .06871] | .06915 [.06567, .06933] | 148/307 → 147/311 | 151 → 152 | 379 → 320 |
| Code | .10984 [.10951, .11030] | .11246 [.11240, .11286] | 91/100 → 91/100 | 36 → 36 | 111 → 88 |
| JSON | .11717 [.11688, .11734] | .11815 [.11472, .11963] | 95/95 → 95/95 | 32 → 32 | 102 → 80 |
| Reasoning | .10160 [.09950, .10179] | .10372 [.10301, .10384] | 87/104 → 87/104 | 40 → 40 | 116 → 93 |

Code and reasoning improved in both pairs. On prose one extra
verification cycle consumed part of the draft savings; one slow sample
put mean decode time at 4,378 vs 4,369 ms despite the higher median
rate. JSON's first pair regressed and its second improved.

A second ABBA with the same protocol reproduced the acceptance counts,
passed the same four oracles and gave these medians [min, max]:

| Prompt | 65K prefix | 32K contextual |
|---|---:|---:|
| Prose | .06859 [.06659, .06884] | .06914 [.06897, .06926] |
| Code | .11015 [.11012, .11017] | .11227 [.11221, .11231] |
| JSON | .11720 [.11717, .11726] | .11943 [.11940, .11946] |
| Reasoning | .10178 [.10170, .10181] | .10364 [.10363, .10366] |

### Equal budget

To separate candidate selection from the smaller head scan, I also
ran the original release with `--draft-vocab 32768` against the new
behavior at that setting. ABBA, one warmup and one measured run per
process, same oracle gates. Both pairs improved on code, JSON and
reasoning. Prose saved two verification cycles but took six more
draft steps and showed no consistent timing change.

| Prompt | Prefix tokens/ms | Contextual tokens/ms | Accepted/proposed | Cycles |
|---|---:|---:|---:|---:|
| Prose | .06894, .06864 | .06867, .06906 | 145/305 → 147/311 | 154 → 152 |
| Code | .10662, .10663 | .11136, .11208 | 89/103 → 91/100 | 38 → 36 |
| JSON | .11332, .11298 | .11909, .11943 | 93/98 → 95/95 | 34 → 32 |
| Reasoning | .10093, .10083 | .10361, .10362 | 86/106 → 87/104 | 41 → 40 |

### Hybrid check

With Q8_0 DFlash2 at depth seven, only the MTP fallback can use the
new shortlist. All four oracle checks passed again. One warmup and one
timed run per process under ABBA gave these two samples per arm:

| Prompt | A tokens/ms | B tokens/ms | Accepted/proposed A → B |
|---|---:|---:|---:|
| Prose | .05945, .06770 | .06842, .06805 | 152/347 → 151/350 |
| Code | .09806, .09857 | .09953, .05918 | 89/123 → 89/123 |
| JSON | .16618, .16332 | .16361, .16328 | 111/111 → 111/111 |
| Reasoning | .09817, .09978 | .09755, .09989 | 100/185 → 100/185 |

The two candidate code runs spent 111 and 110 ms drafting but took
1,276 and 2,146 ms to decode the same sequence in 38 cycles. This
panel cannot establish a hybrid speedup. JSON already accepted every
block proposal and never needed MTP.
