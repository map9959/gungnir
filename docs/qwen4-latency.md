# Qwen4 time to first text (GUNG-571)

Baseline `ec14d85`, original Q4_K_XL and Q8_0 DFlash2, FP16 KV,
automatic drafting and greedy verification. On the [138 matched
answers](phase43.md#where-identical-answers-take-longer), 3.14 of
the 4.12 extra seconds occurred before the first visible text.
The ten longest prompts contributed 1.70 seconds of that difference.

## Avoid overwritten DFlash2 ring entries

The 3,235-row profile for the [prefill investigation](phase43.md#gung-570-cold-retrieval-prefill)
included 2,222 wide Q8 dispatches for 202 full draft groups, totaling
28.46 ms and 2.89 raw GB of fetches. The draft encoder projects 16
rows at a time, with one input and ten KV projections per group.
Only the last 2,048 prompt entries can survive in its circular buffer.
Test skipping complete groups overwritten before first use. At 5,436
rows this should remove 211 of 340 groups, about 30 ms extrapolating
from the shorter trace. A reusable checkpoint must retain its own
full window, even if the current request needs only a suffix. Keep
absolute rotary positions and the original batch sizes for retained
rows. Leave target KV, GDN state and all generation work unchanged.

For a cold 5,436-token request the first chunk has 4,096 rows with
1,340 more to come. Keep its last 720 rows (708 live, rounded up to
45 full groups), then all 84 groups of the second chunk. When saving a
reusable first chunk, keep 128 groups there instead: a subsequent hit
may supply a shorter suffix. With 2,048 or more rows still to come,
the existing code already skips that entire chunk and marks the
checkpoint unwarmed.

The CPU `qwen4-depth` test passed group alignment, short final
group, full overwrite and checkpoint retention checks. A separate
CPU simulation wrote absolute row indices modulo 2,048 for all
prompt lengths 1–8,191, with and without checkpointing, at chunk
limits 64, 65, 255, 256, 1,009, 2,047, 2,048, 2,049, 2,064, 3,071,
4,095 and 4,096. All 242,267 final and saved windows contained every
live index in its original slot. This does not check GPU arithmetic.

The full-model
`gungnir-prefix-check` probe saves a 6,143-token request and retries
with 4,097 tokens. Compare the first verification pass's draft and
acceptance counts to a cold request as well as the verified IDs.

`3501671` passed the checkpoint probe, 43/43 CTests and all 716
frozen oracle tokens with zero top-k KL and maximum absolute error.
All 24 finite logit rows and 384 continuation IDs matched the
[prior boundary fixtures](phase43.md#gung-570-cold-retrieval-prefill).
`eval_last_logits` without a session bypasses draft warmup, so its wall
time cannot measure this change. In the 5,436-row baseline trace,
2,816 wide Q8 draft kernels took 34.55 ms in the first chunk; 924
took 11.45 ms in the remainder. Their raw fetch counts were 3.66
and 1.20 GB respectively.

**Keep the draft window change.** Repeat the [cold retrieval
comparison](phase43.md#paired-timings) against `ec14d85`. Start
one server per leg with 8,192 context and no prefix caching.
All 80 answers, stop reasons and usage counts matched the frozen
responses. Each leg used 35 decode cycles and allocated 24.97 GiB.

| HTTP seconds | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 2,134–2,136 | 3.811 | 3.707 | 3.699 | 3.702 | −1.42% |
| 3,234–3,236 | 5.314 | 5.220 | 5.220 | 5.287 | −1.52% |
| 4,334–4,336 | 7.209 | 7.055 | 7.052 | 7.183 | −1.98% |
| 5,434–5,436 | 9.161 | 8.936 | 8.918 | 9.127 | −2.37% |
| All 20 | 25.495 | 24.918 | 24.890 | 25.299 | −1.94% |

Mean summed HTTP time fell from 25.397 to 24.904 seconds.
Internal prefill fell from 24.273 to 23.799 seconds. Eighteen
prompts were faster in both pairs. The shortest group's improvement
was concentrated in A1/B1. These are complete retrieval responses,
separate from time to first text on the full streaming subset.

## Packed projections for the second chunk

At 5,436 tokens the baseline trace and `FETCH_SIZE` collection
matched 11,752 dispatches by ID, name and grid. The 4,096-row chunk
spent 129.28 ms on the 40 packed wide input projections and 100.42 ms
on 38 fused routed HC updates. The 1,340-row remainder spent 55.25 ms
on wide inputs, 38.31 ms in 80 HC combines, 12.15 ms combining expert
outputs and 49.91 ms in HC projections and gates. Try the packed path
from 1,024 rows, preserving the exact chunk split. A 15% saving across
these four groups would recover 23 ms per affected request. Use the
consumed QKV rows past the block output for expanded GDN weights
when the Z allocation alone would be too small.

The trial passed 43/43 CTests, 716/716 frozen IDs with zero top-k KL
and maximum absolute error, and paired spans at 1,024, 2,048 and
3,840 total rows with and without MTP. Compare to `ec14d85` with and
without DFlash2 on 1,023, 1,024, 1,025, 1,338, 1,339, 1,340, 1,536,
2,047, 2,048, 5,119, 5,120, 5,436 and 6,143 tokens. All 26 complete
logit rows matched exactly and were finite. All 416 continuation
IDs matched. No chunk boundary, expert tile or persistent weight changed.

**Keep packed prefill from 1,024 rows.** Repeat the retrieval test
against `3501671`. Only the five longest prompts had a chunk in the
new range. Each was faster in both comparisons by 26–36 ms.

| HTTP seconds | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 5,434–5,436 | 8.914 | 8.756 | 8.766 | 8.920 | −1.75% |
| All 20 | 24.882 | 24.728 | 24.729 | 24.879 | −0.61% |

Across all 20, internal prefill fell from 23.785 to 23.630 seconds.
All 80 responses matched. Each leg again had 35 cycles and 24.97 GiB
allocated. The 4,334–4,336 group still uses the original 238–240-row
remainder path.

## Short expert tiles

At 53 input tokens the baseline kernel trace and `FETCH_SIZE` collection
matched all 1,496 dispatches. Routed gate/up and down took 38.13 ms
and fetched 6.78 raw GB. Just 424 assignments were spread across up
to 256 experts. Try 32-row tiles throughout the grid at up to 256
tokens. This reduces the per-wave accumulator count from eight fragments
to two and the activation prefetch from four vectors to one. It can
also cause another tile to read the same expert.

**Reject.** Compare against `ec14d85` under the benchmark lock using
synthetic shelf records, 8,192 context and DFlash2. Check full logits
and 16-token continuations at 26 lengths from 5 to 512 before timing
three more passes of one-token generation per leg. All rows and IDs
matched, including three unchanged controls. The trial passed 43/43
CTests and the 300-token oracle with zero top-k KL and maximum error.
Mean warm prefill across the 23 affected lengths rose from 96.00 to
97.20 ms (+1.25%). All 23 means regressed, including 78.65 to 79.34 ms
at 53 and 140.80 to 143.45 ms at 240.

## One cold prefill for medium remainders

At 4,336 rows the separate trace and `FETCH_SIZE` pass matched 9,927
dispatches. The 240-row remainder consumed 31.4 ms in routed experts
and 11.3 ms in HC down, while fetching 4.50 and 0.24 raw GB. The
remainder repeats all the weight reads and has too few rows to pack
projections. Try a single chunk on cold single-slot DFlash2 requests
of 4,225–6,144 rows. Avoid the short GDN scan and every checkpoint
path. Keep 2,048-row attention spans and compare both sides of the
merge before timing. Saving 50 ms on each of the five 4,336-row
requests would recover a quarter second of first-text latency.

**Keep the cold merge.** Against `e2fc372`, check 21 shelf-record
lengths from 4,097 to 7,936, including 4,224/4,225 and 6,144/6,145.
All 21 finite logit rows and 336 continuation IDs matched. The
candidate passed 43/43 CTests, paired prefill bounds with and without
MTP, and 716/716 frozen greedy tokens with zero top-k KL and maximum
error. Repeat the cold HTTP retrieval ABBA with the same context
and hardware. Every leg took 35 verification cycles. All 80 responses
matched frozen content, stop reasons and token counts.

| Summed HTTP seconds | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 2,134–3,236 (unchanged) | 8.934 | 8.933 | 8.934 | 8.942 |
| 4,334–4,336 | 7.060 | 6.766 | 6.776 | 7.049 |
| 5,434–5,436 | 8.785 | 8.477 | 8.479 | 8.781 |
| All 20 | 24.778 | 24.176 | 24.189 | 24.772 |

All ten affected prompts improved in both pairs, 15.837→15.249
seconds (−3.71%). Total HTTP time fell 24.775→24.182 seconds
(−2.39%). Engine allocation rose from 24.97 to 25.33 GiB. Require
room for the larger arena plus 3 GiB for other allocations and the
normal reserve. Keep the original schedule with prefix caching,
multiple slots, Q8 KV, a lower prefill limit or insufficient memory.
Preserve the 7,936-row merge threshold for plain MTP.

## Packed projection schedule on merged requests

The 4,096-row trace spent 129.28, 51.59 and 62.80 ms on the three
specialized Q8 projections, with 12.20, 3.17 and 5.24 raw GB of
fetches. A merged 4,225–6,144-row request packs the operands but
falls back to the generic 256-thread reader. Test the 128-thread
reader with 64×64 wave tiles and direct activation loads there.
At 5,436 rows a 10% saving on those projections would recover
about 32 ms per request, scaling the original timings by row count.

**Keep the 128-thread reader.** Against `e81dcad`, test the
three projection shapes at 4,225, 5,436 and 6,144 rows. The trial
passed 43/43 CTests and the 300-token oracle with zero top-k KL
and maximum error. Repeat the 21 shelf-record lengths from 4,097
through 7,936 at 12,288 context. All 21 full logit rows were finite
and identical to the saved references, as were 336 continuation IDs.

Repeat the cold retrieval ABBA at 8,192 context. All 80 HTTP
responses reproduced the frozen content, stop and usage. Each
leg used 75,708 input tokens, 140 output tokens and 35 verification
passes. Pass and proposal counts matched per request. No major
faults during prefill or decode. Times are summed client seconds.

| Input tokens | n | A1 | B1 | B2 | A2 | B faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| 2,134–3,236 (control) | 10 | 8.951 | 8.944 | 8.932 | 8.927 | 1 |
| 4,334–4,336 | 5 | 6.803 | 6.723 | 6.722 | 6.772 | 5 |
| 5,434–5,436 | 5 | 8.522 | 8.399 | 8.390 | 8.476 | 5 |
| All | 20 | 24.276 | 24.066 | 24.044 | 24.176 | 11 |

Mean time fell 24.226→24.055 s (−0.70%). On the ten affected
requests, HTTP time fell 15.287→15.117 s (−1.11%) and engine
prefill fell 14.704→14.535 s. Each of the ten improved on both
measures in both pairs. The five longest prompts saved 20.9 ms
each on average.
