# Qwen4 time to first text (GUNG-571)

Baseline `ec14d85`, original Q4_K_XL and Q8_0 DFlash2, FP16 KV,
automatic drafting and greedy verification. On the [138 matched
answers](../history/34-43-serving/phase43.md#where-identical-answers-take-longer), 3.14 of
the 4.12 extra seconds occurred before the first visible text.
The ten longest prompts contributed 1.70 seconds of that difference.

## Avoid overwritten DFlash2 ring entries

The 3,235-row profile for the [prefill investigation](../history/34-43-serving/phase43.md#gung-570-cold-retrieval-prefill)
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
[prior boundary fixtures](../history/34-43-serving/phase43.md#gung-570-cold-retrieval-prefill).
`eval_last_logits` without a session bypasses draft warmup, so its wall
time cannot measure this change. In the 5,436-row baseline trace,
2,816 wide Q8 draft kernels took 34.55 ms in the first chunk; 924
took 11.45 ms in the remainder. Their raw fetch counts were 3.66
and 1.20 GB respectively.

**Keep the draft window change.** Repeat the [cold retrieval
comparison](../history/34-43-serving/phase43.md#paired-timings) against `ec14d85`. Start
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

## Short Q8 projections

In the same 53-row trace, 80 HC down projections (260 × 8,192) took
8.59 ms and 40 block outputs (2,048 × 4,096) took 4.65 ms. Each
wave synchronized twice and staged weights through LDS per K32.
Exchange the two decoded Q8 halves directly between lanes 16 apart
and unroll four steps. Retain the original K16 order, BF16 rounding
and FP32 accumulator. A 30% saving here would recover about 4 ms.

The isolated build based on `3501671` passed 43/43 CTests and the
300-token oracle with zero top-k KL and maximum error. Repeat the
same shelf-record comparison against `ec14d85`. All 26 full logit
rows were finite and identical, as were all 416 continuation IDs.
All 33 warm samples across the 11 affected lengths improved in both
pairs. Mean prefill fell from 69.39 to 65.98 ms (−4.91%).

| Prompt rows | Baseline ms | Register exchange ms |
|---|---:|---:|
| 5 | 45.56 | 42.87 |
| 16 | 57.65 | 54.78 |
| 17 | 58.61 | 56.12 |
| 32 | 68.25 | 65.21 |
| 53 | 78.78 | 74.87 |
| 64 | 83.14 | 78.44 |
| 65 (unchanged) | 92.63 | 92.55 |

## Matched streaming comparison

`ed4ef8c` combines the three prefill improvements above. It passed
43/43 CTests, the prefix replay, paired prefill with and without MTP
and 716/716 frozen tokens with zero top-k KL and maximum error.
The 26 short and 26 packed-boundary logit rows were finite and
matched their controls, as did all 832 continuation IDs.

Repeat the [streaming comparison](../history/34-43-serving/phase43.md#where-identical-answers-take-longer)
on the same gfx1151 with ROCm Clang 22 Release. Keep the original
model, 8,192 context, no prefix caching, thinking off, greedy
decoding and the same Loom 0.3.0 preset and 29,184 MiB budget.
All 552 streams reproduced the frozen content, natural stop and
usage, with 2,872 completion tokens per leg. Times below are summed
seconds from the HTTP call, averaged over the two runs per engine.

| Input tokens | n | First text G / L | Complete G / L | G first-text wins by mean / in both pairs |
|---|---:|---:|---:|---:|
| Up to 64 | 73 | 5.769 / 5.742 | 9.410 / 9.113 | 20 / 9 |
| 65–2,047 | 45 | 5.441 / 4.779 | 16.311 / 14.901 | 0 / 0 |
| 2,134–2,136 | 5 | 3.487 / 3.325 | 3.748 / 3.522 | 0 / 0 |
| 3,234–3,236 | 5 | 5.048 / 4.661 | 5.287 / 4.882 | 0 / 0 |
| 4,334–4,336 | 5 | 6.875 / 6.394 | 7.115 / 6.642 | 0 / 0 |
| 5,434–5,436 | 5 | 8.510 / 7.827 | 8.833 / 8.120 | 0 / 0 |
| Total | 138 | 35.131 / 32.729 | 50.705 / 47.180 | 20 / 9 |

First text took 35.228, 32.731, 32.727 and 35.034 seconds in
G/L/L/G order. Both pairs missed parity. Compared with the previous
panel, Gungnir saved 0.776 s to first text; use the individual
ABBA trials above to attribute changes. Retrieval accounts for
1.713 s of the remaining 2.402 s first-text deficit. Gungnir
finished first on 14 prompts by mean time. This subset excludes
the 62 prompts with different answers.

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

After integration, `f692274` passed 43/43 CTests, prefix replay,
paired prefill bounds with and without MTP, and all 716 oracle
tokens with zero top-k KL and maximum error. The 26 short and
26 packed-boundary rows were finite and matched the references,
as did all 832 continuation IDs. The four-stream smoke check used
fixed tables; it does not measure the changing essay goal.

Check memory fallback on `f692274` with a 12,288-token context,
FP16 KV, DFlash2, no prefix cache and the usual 2 GiB reserve.
At the default 32 GiB cap the engine allocated 25.425 GiB. Lowering
the cap to 28 GiB gave exactly the same allocation as explicitly
limiting prefill to 4,096 rows: 26,919,577,600 bytes (25.071 GiB),
362.79 MiB less than the default. At 4,224, 4,225, 4,336, 5,436,
6,144 and 6,145 input tokens, all three configurations matched the
saved references on every finite logit row and all 16 continuation
IDs per request (18 rows and 288 IDs total).

## Medium prompts: narrow HC and router grids

At 97 tokens the baseline trace showed 11.75 ms for 78 HC down
projections (six blocks per launch) and 4.06 ms for 40 BF16 routers
(two blocks per launch). Test wave-sized 16×16 tiles through 128
rows, retaining the existing gate and sum order. Keep HC input
row-major at these lengths and read native BF16 router fragments
directly. Cutting these intervals in half would recover about 8 ms
per request, against a mean first-text gap of 12.75 ms at 65–128.

The kernel trace and separate `FETCH_SIZE` collection matched all
1,418 dispatches. Raw fetch was 150.4 MB on HC down and 28.94 MB on
the routers. Keep the reduction order of the wide WMMA reference.
At 97 inputs, the new kernels launch 119 blocks for HC down and 112
for the router. At 64 or fewer inputs only the router changes.

Run the short shelf-record probe against `0325986`, with 8,192
context and DFlash2 depth seven. The candidate passed 43/43 CTests
and the 300-token frozen oracle with zero top-k KL and maximum error.
All 26 finite logit rows and 416 continuation IDs matched the saved
references in each leg. Compare the three warm one-token runs at
each length. Times below are mean prefill milliseconds.

| Prompt rows | A1 | B1 | B2 | A2 | Change | Faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| 5–64 | 64.69 | 64.26 | 64.23 | 64.81 | −0.78% | 32/33 |
| 65, 80, 96, 127, 128 | 100.52 | 92.05 | 91.99 | 100.90 | −8.63% | 15/15 |
| 129–512 (control) | 150.07 | 149.95 | 149.83 | 150.37 | −0.22% | 19/30 |

**Keep both narrow grids.** After expanding the GPU operator tests,
`6ab01c5` passed 43/43 CTests, prefix replay, paired bounds with
and without MTP and all 716 frozen oracle tokens with zero top-k
KL and maximum error. The 52 short and packed-boundary logit rows
were finite and matched, as did the 832 continuation IDs.

Repeat the [streaming protocol](#matched-streaming-comparison)
with Gungnir on both sides, A = `0325986`, B = `6ab01c5`.
All 552 responses matched the frozen text, stop and usage (83,408
input and 2,872 output tokens per leg). Each request took the same
number of passes, proposals and acceptances across legs. Each leg
used 512 passes and 3,135 proposals. Times are summed HTTP seconds.

| Input tokens | n | First text A1 | B1 | B2 | A2 | B faster in both pairs | Mean completion A / B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Up to 64 | 73 | 5.711 | 5.632 | 5.630 | 5.647 | 45 | 9.288 / 9.187 |
| 65–128 | 43 | 5.168 | 4.727 | 4.718 | 5.109 | 43 | 15.488 / 14.937 |
| Longer | 22 | 24.236 | 24.206 | 24.191 | 24.199 | 6 | 25.785 / 25.743 |
| All | 138 | 35.115 | 34.565 | 34.539 | 34.956 | 94 | 50.562 / 49.868 |

Mean first text fell 35.035→34.552 s (−1.38%). The 65–128 group
saved 0.416 s (−8.10%, 9.68 ms per prompt). All 43 also finished
sooner in both pairs. Verification took 13.657 s on A1 versus
13.244, 13.266 and 13.267 s on the following legs, so attribute
only the prefill improvement to these grids. A fresh matched run
is needed to assess parity with Loom.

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

## Matched streaming after the packed reader (`a47bc0f`)

Repeat the [matched streaming comparison](#matched-streaming-comparison)
with the cold merge, stop trimming, medium HC and router grids and
extended packed Q8 reader. This build predates encoder batching,
prompt screening and early callback delivery. It passed 43/43 CTests,
both prefix modes, the six paired prefill bounds checks and 716
oracle tokens with zero top-k KL and maximum error. The 26 short,
26 packed and 21 merged-boundary checks reproduced all 73 finite
logit rows and 1,168 continuation IDs.

All 552 streams matched frozen text, stop and usage (83,408 inputs
and 2,872 outputs per leg). Both Gungnir runs used 512 passes and
2,678 proposals, with matching counts per request and zero major
decode faults. Peak sampled VRAM plus GTT during Loom was 28.98 GiB.
Times are summed client seconds across the same prompts.

| Input tokens | n | First text G1 | L1 | L2 | G2 | Mean completion G / L | G first-text wins by mean / in both pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Through 64 | 73 | 5.732 | 5.734 | 5.745 | 5.761 | 8.908 / 9.124 | 54 / 33 |
| 65–128 | 43 | 4.815 | 4.615 | 4.539 | 4.797 | 14.978 / 14.269 | 4 / 1 |
| 129–2,047 | 2 | 0.287 | 0.244 | 0.247 | 0.281 | 0.769 / 0.720 | 0 / 0 |
| Retrieval | 20 | 23.294 | 22.261 | 22.273 | 23.210 | 24.225 / 23.230 | 0 / 0 |
| All | 138 | 34.128 | 32.853 | 32.804 | 34.049 | 48.879 / 47.343 | 58 / 34 |

Mean first text was 34.089 vs 32.828 s (+3.84%). Gungnir trailed
by 1.275 and 1.245 s in the two pairs. Retrieval accounted for
0.986 s of the 1.260 s mean gap. Gungnir finished 64 answers faster
by mean and 61 in both pairs. Verification took 12.905 and 12.520 s
in the two Gungnir runs, while decode storage reads fell from
47.9 to 0.8 MB.

## Batch complete groups in the draft encoder

The 5,436-row trace above used 24.52 ms and 1.01 raw GB for
3,400 KV projections, versus 21.48 ms and 3.86 raw GB for 340
input projections. After skipping overwritten rows, 128 complete
groups remain. Each KV projection launches only 16 blocks. Batch up
to eight groups in the same grid, placing adjacent groups on the
same weights and retaining the eight-wave reduction. Halving KV
time alone would save about 4.6 ms per retrieval request. Compare
the final partial group through the original dispatch.

**Keep the batched encoder.** Verify both Q8_0 projection shapes
at every multiple of 16 from 32 through 128 against independent
16-row calls, including guards around the outputs. Keep partial
tails and decode updates on their original path. The additional
scratch is 3.20 MiB per drafter, within the existing 24 MiB
allowance for scratch, logits and ring.

The trial passed 43/43 CTests, prefix replay, paired prefill
bounds with and without MTP and all 716 frozen tokens with zero
top-k KL and maximum error. All 52 short and packed-boundary
logit rows were finite and matched, as did 832 continuation IDs.

Repeat the 20 cold retrieval prompts against `f692274` at 8,192
context. All 80 HTTP responses matched the frozen content, stop
and usage. Each leg used 75,708 input tokens, 140 output tokens
and 35 verification passes. Proposal and pass counts agreed per
request. Neither prefill nor decode recorded major faults.

| Summed seconds | A1 | B1 | B2 | A2 | Mean A / B |
|---|---:|---:|---:|---:|---:|
| HTTP | 24.121 | 23.898 | 23.908 | 24.167 | 24.144 / 23.903 |
| Engine prefill | 23.032 | 22.792 | 22.801 | 23.071 | 23.052 / 22.797 |

Each prompt improved in both pairs on both measures. HTTP time
fell 1.00%, saving 12.1 ms per request. This test predates the
extended packed Q8 reader and measures the encoder in isolation.

### Full Q8 dots for DFlash2 prompt history

The input and KV projections above took 46 ms at 5,436 rows
before skipping overwritten groups and batching. Try two full
integer WMMA operations per 32-code Q8 group in place of four
partly filled ones. Apply the scales once per group. This changes
FP32 rounding in the draft ring. Restrict it to complete 16-row
groups in the prompt encoder. Keep partial tails, decode updates
and target verification unchanged.

Both projection shapes passed guard, finiteness, SNR (>120 dB)
and peak-relative error (<2 × 10⁻⁶) checks at every multiple of
16 rows through 128. At 128 rows the 10,240-input projection
measured 134.93 dB and maximum absolute error 4.58 × 10⁻⁵;
the 2,048-input projection measured 139.31 dB and 1.53 × 10⁻⁵.

After one untimed retrieval panel, all four legs completed 20
requests and 35 verification passes apiece.

| Summed ms | A1 | B1 | B2 | A2 | B − A by pair |
|---|---:|---:|---:|---:|---:|
| Client completion | 22,796.6 | 22,758.0 | 22,758.5 | 22,766.1 | −38.6 / −7.6 |
| Engine prefill | 21,528.9 | 21,544.4 | 21,542.3 | 21,497.7 | +15.5 / +44.6 |
| Client minus prefill | 1,267.7 | 1,213.6 | 1,216.2 | 1,268.4 | −54.1 / −52.2 |

Completion improved 0.10% overall. The longest five requests
saved 4.0 ms in one pair and lost 8.4 ms in the other. With
[early delivery](#integrated-streaming-checks-2819403), engine
prefill waits for the seed event recorded before the prompt
encoder. Subtracting prefill gives a saving of 2.66 ms per request
on average, including decode and HTTP overhead. This difference
does not isolate kernel time.

Against `2095fea`, the candidate passed 43 CTests, both prefix
replays, six prefill bounds, 716 oracle tokens with zero top-k KL
and maximum error, 73 exact finite logit rows and 1,168 output IDs.
All 80 timed replies matched frozen content, stops and usage. Each
leg used 75,708 inputs, 140 outputs, 113 proposals and 101 accepted.
Per-request counts agreed, with zero timed reads or major faults.
Draft time fell by 54.28 and 54.08 ms. All 20 requests improved
twice on draft and decode time; 15 improved twice on completion.

### Streaming with full Q8 dots

Repeat against `2095fea` with a warm panel and A/B/B/A order.
All 552 measured streams matched the frozen content, stop and
usage. The subsequent proposal-count comparison failed on the
third timed request. Inspect all four legs: each build repeated
its own counts, but four requests differed between builds.

| Request | Input rows | Passes / proposals / accepted A | B |
|---|---:|---:|---:|
| 4 | 93 | 9 / 58 / 52 | 9 / 54 / 52 |
| 31 | 121 | 6 / 38 / 26 | 7 / 37 / 25 |
| 45 | 117 | 11 / 70 / 59 | 11 / 66 / 59 |
| 98 | 56 | 3 / 11 / 10 | 3 / 17 / 12 |

Each leg processed 83,408 inputs and 2,872 output tokens.
All requests satisfied the natural-stop accounting bounds.
Only B1 read from storage (159,744 bytes on 98 and 49,152
on 108). No major faults. Request 31 took 18.0 and 17.4 ms
longer in the engine. Verification of 98 took an extra 68.0
and 12.6 ms, including the first pair's storage activity.

| Completion, summed seconds | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 73 prompts through 64 rows | 8.509 | 8.558 | 8.514 | 8.504 | +0.34% |
| 45 at 65–512 rows | 15.324 | 15.322 | 15.320 | 15.302 | +0.06% |
| 20 retrieval | 22.981 | 22.945 | 22.938 | 22.991 | −0.20% |
| All 138 | 46.815 | 46.825 | 46.772 | 46.797 | −0.02% |

**Reject the general dispatch.** Completion moved in opposite
directions overall. Retrieval repeated the earlier saving:
each pair saved 54.2 ms of draft time, with all 20 requests
faster on drafting and 17 faster both times on completion.
All retrieval prompts had at least 2,134 inputs and unchanged
proposal counts. Test only full 128-row batches when a single
update covers the entire 2,048-row DFlash2 ring. This leaves
shorter updates and partial tails on the existing arithmetic.

### Full Q8 dots during a complete ring refresh

`0e16969` applies the new accumulation order only when at least
2,048 rows remain after skipping overwritten groups and the current
batch has 128 rows. Optimized and sanitized C++ checked 327,680
combinations of prompt length, chunk limit and checkpoint policy.
On the 138 streamed requests, only the 20 retrieval prompts qualified,
with 16 full batches each. Target verification is unchanged. Rounding
in the draft history can still change proposals on other long prompts.

Against `ee52fac`, all 43 CTests, the 300-token oracle, 47 exact
sweep rows, both prefix replays, six multi-prefill bounds, scheduler
checks and three width-eight repetitions passed. After one untimed
control panel, all 552 timed streams matched frozen content, stop and
usage. Every request reproduced its pass, proposal and acceptance
counts across all legs, including requests 4, 31, 45 and 98. Each
leg used 512 passes and accepted 2,257 of 2,678 proposals, with zero
timed storage reads and major faults.

| Summed time, ms | A1 | B1 | B2 | A2 | B − A by pair |
|---|---:|---:|---:|---:|---:|
| Retrieval first text | 21,628.7 | 21,637.1 | 21,639.6 | 21,643.6 | +8.4 / −4.0 |
| Retrieval draft | 435.9 | 381.9 | 381.5 | 436.6 | −54.0 / −55.1 |
| Retrieval completion | 22,848.4 | 22,797.2 | 22,798.9 | 22,859.2 | −51.1 / −60.4 |
| All 138 complete | 46,429.4 | 46,377.8 | 46,345.9 | 46,459.4 | −51.6 / −113.5 |

All 20 retrieval requests improved twice on drafting and on time from
first text to completion. Eighteen finished sooner twice. Mean retrieval
completion fell 0.24%, with no consistent first-text improvement.
The 118 unaffected requests contributed 0.5 and 53.1 ms of the panel
savings. Keep the estimate specific to retrieval. Test `a8c305d`
against `8c5f4a2` with the compact third-step policy, all 200 frozen
answers and a separate reverse-order non-streaming retrieval comparison.

Both `8c5f4a2` and `a8c305d` reproduced all 200 frozen natural
answers, stops and usage. The pass, proposal and acceptance counts
matched per request (2,469 passes, 7,978 proposals and 5,683
accepted). The 138 shared answers retained the original 512
passes. The runs recorded 0 and 332 MB of reads respectively;
use these single legs for correctness only.

### Reverse-order retrieval with full-ring encoding

Warm each build on all 20 retrieval prompts, then run `a8c305d`
(B), `8c5f4a2` (A), A, B. All 120 replies matched the frozen
text, stop and usage. Each leg used 75,708 input tokens, produced
140 outputs and accepted 101 of 113 proposals in 35 passes. Counts
matched per request, with zero major faults and storage reads.

| Summed ms | B1 | A1 | A2 | B2 | Saved per pair |
|---|---:|---:|---:|---:|---:|
| Server prefill | 21,329.2 | 21,330.4 | 21,338.9 | 21,338.2 | 1.2 / 0.7 |
| Server draft | 379.0 | 432.8 | 432.8 | 380.5 | 53.8 / 52.3 |
| Client completion | 22,529.8 | 22,577.7 | 22,591.7 | 22,537.0 | 47.9 / 54.7 |

All 20 saved draft time twice. Seventeen completed sooner twice
and all 20 improved on average. Completion fell 0.23%, consistent
with the streamed comparison. Retain full-ring encoding at `ee9a762`
and check its interaction with six-bit drafting separately.

## Prompt-final greedy selection

The 53- and 97-row traces each spend 1.84 ms reading the entire
417 MB Q6_K output head for the first token. With 211 MB raw fetch
in the 97-row trace, this is close to the bandwidth ceiling. For
greedy generation with no need for full logits, test the exact
three-bit screen used for verification. Saving 0.7 ms per prompt
would save 97 ms summed over the streaming panel. Preserve dense
exports, contextual proposals and reusable checkpoints.

Against `0325986`, the initial trial passed 43/43 CTests and the
300-token oracle, with zero top-k KL and maximum error. All 26
exported dense rows and 416 continuation IDs matched in every leg.
The short shelf-record probe gave these mean warm prefill times
in milliseconds:

| Input rows | A1 | B1 | B2 | A2 | Faster in both pairs |
|---|---:|---:|---:|---:|---:|
| 5 | 41.33 | 41.63 | 41.65 | 41.27 | 0/3 |
| 16–64 | 66.99 | 66.03 | 66.03 | 66.86 | 30/30 |
| 65–128 | 100.51 | 99.47 | 99.30 | 100.24 | 15/15 |
| 129–512 | 150.07 | 149.03 | 148.72 | 149.71 | 29/30 |

Leave inputs shorter than 16 on the original dense path. Screening
cost depends on the number of candidate rows requiring exact rescoring.

**Keep the guarded screen.** `cba2c81` passed all 43 CTests,
prefix replay, paired bounds with and without MTP and 716 frozen
oracle tokens with zero top-k KL and maximum error. Compare the
first callback with the dense winner at 4, 5, 15, 16, 17, 53, 97,
255 and 256 rows. All 52 short and packed-boundary dense rows were
finite and matched, along with 832 continuation IDs.

Repeat the streaming ABBA against `0325986`. All 552 streams
matched the frozen text, natural stop and usage. Each leg used
83,408 input and 2,872 output tokens, with 512 passes and 3,135
proposals. Counts matched per request. No major decode faults.

| Summed HTTP seconds | A1 | B1 | B2 | A2 | B faster in both pairs |
|---|---:|---:|---:|---:|---:|
| First text | 34.884 | 34.800 | 34.829 | 34.975 | 103/138 |
| Completion | 50.149 | 50.041 | 50.118 | 50.316 | 103/138 |

Mean time to first text fell 34.929→34.814 s (−0.33%). The 73
prompts through 64 tokens contributed 69.5 ms of the 115.3 ms
saving. All 73 improved by mean and 65 improved in both pairs.
Mean completion fell 50.232→50.080 s. This comparison changes only
the prompt head; it keeps predictor setup before the callback.

After integrating the prompt screen with the batched encoder,
`04a775c` passed 43/43 CTests, prefix replay with and without
DFlash2, and all six paired prefill bounds checks. The 716 oracle
tokens matched with zero top-k KL and maximum error. The 26 short,
26 packed and 21 merged-boundary checks matched all 73 finite
logit rows and 1,168 continuation IDs.

## Publish the first verified ID while preparing speculation

In the 5,436-token trace, the first chunk's 14 MTP cache kernels
took 22.17 ms with 1.477 raw GB of fetches. The retained draft
window also needs about 17 ms of Q8 projections. Neither affects
the target's first greedy ID. For streaming generation, copy that
ID to pinned memory before filling the last chunk's MTP and draft
caches. Keep both fills in the same stream ahead of every proposal.
Check first text and completion separately: this moves work into
the interval after first text and saves no projection traffic.
At 4,096 rows, the expected first-text saving is about 40 ms.

**Keep early callback delivery.** Compare against `f692274` before
batching the draft encoder or screening the prompt winner. Read the
last trunk row from its saved copy so the first row stays intact
for MTP. Use the cold estimate for the first budget observation:
the first draft interval can include unfinished setup. Keep exact
checkpoint creation and restoration synchronous. The final stream
wait covers cancellation, early stops and single-token responses.

The trial passed 43/43 CTests, prefix replay, paired bounds with
and without MTP, and 716 oracle tokens with zero top-k KL and max
error. All 52 short and packed-boundary logit rows were finite and
matched, along with 832 continuation IDs. Compare cancellation at
the first callback and a subsequent 32-token generation with the
synchronous reference at 4, 5, 97, 2,049, 4,100 and 4,101 inputs.

All 552 streams matched content, natural stop and usage (83,408
input and 2,872 output tokens per leg). Proposal and pass counts
agreed per request, totaling 3,135 proposals and 512 passes per leg.
No major decode faults. Times are summed HTTP seconds.

| Input tokens | n | First text A1 | B1 | B2 | A2 | B faster in both pairs | Mean completion A / B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Through 64 | 73 | 5.654 | 5.554 | 5.573 | 5.664 | 64 | 9.218 / 9.181 |
| 65–128 | 43 | 5.095 | 4.993 | 4.994 | 5.104 | 42 | 15.314 / 15.296 |
| 129–2,047 | 2 | 0.279 | 0.274 | 0.274 | 0.280 | 2 | 0.768 / 0.767 |
| Retrieval | 20 | 23.317 | 22.369 | 22.380 | 23.331 | 20 | 24.379 / 24.390 |
| All | 138 | 34.345 | 33.190 | 33.221 | 34.380 | 128 | 49.678 / 49.633 |

First text improved on all 138 by mean, saving 1.157 s (−3.37%).
The draft interval grew from 1.908 to 3.041 s. Full completion
changed by only −0.09%, improving in both pairs on 59 requests.
Retrieval saved 0.949 s to first text but took 0.011 s longer
to finish. Measure the combined result directly: faster predictor
setup reduces the amount of work moved past the callback.

## Integrated streaming checks (`2819403`)

With encoder batching, prompt screening and early delivery together,
43/43 CTests passed. Prefix replay passed with and without DFlash2,
as did the six paired prefill bounds checks at 1,024, 2,048 and
4,096 rows with and without MTP. All 716 oracle IDs matched with
zero top-k KL and maximum error. The 26 short, 26 packed and 21
merged-boundary checks reproduced 73 finite logit rows and 1,168
continuation IDs. The four-slot smoke test used fixed tables.

Exclude the incomplete G/L/L/G comparison. The first Loom warmup
returned an empty HTTP reply before any measured Loom request.
Peak sampled VRAM plus GTT was 28.68 GiB. Restart all four legs in
L/G/G/L order with the same 29,184 MiB budget, preset, warmup and
138 frozen requests.

### Matched first text in reverse order

Run the [same streaming protocol](#matched-streaming-comparison)
with 15 seconds between Loom reporting ready and its warmup. All
552 streams reproduced the frozen text, natural stop and usage:
83,408 input tokens and 2,872 output tokens per leg. Peak sampled
Loom VRAM plus GTT was 28.98 GiB. Each Gungnir leg took 512 passes,
2,678 proposals and 2,257 acceptances. These counts matched per
request, with zero major decode faults and zero storage bytes read.

| Summed HTTP seconds | Loom 1 | Gungnir 1 | Gungnir 2 | Loom 2 |
|---|---:|---:|---:|---:|
| First text | 32.6683 | 32.4941 | 32.5449 | 32.6605 |
| Complete | 46.9187 | 47.8123 | 47.9229 | 46.9335 |

**Gungnir delivered first text sooner in both pairs**, by 174 and
116 ms across the panel (0.44% by mean). Compare the mean of the
two summed times per engine and count individual prompt wins:

| Input tokens | n | First text G / L, s | G wins by mean / twice | Complete G / L, s | G wins by mean / twice |
|---|---:|---:|---:|---:|---:|
| Up to 64 | 73 | 5.494 / 5.710 | 73 / 73 | 8.615 / 9.034 | 62 / 60 |
| 65–128 | 43 | 4.571 / 4.529 | 10 / 6 | 14.657 / 14.063 | 5 / 5 |
| 129–2,047 | 2 | 0.272 / 0.244 | 0 / 0 | 0.753 / 0.714 | 0 / 0 |
| Retrieval | 20 | 22.182 / 22.181 | 12 / 10 | 23.842 / 23.115 | 1 / 1 |
| All | 138 | 32.519 / 32.664 | 95 / 89 | 47.868 / 46.926 | 68 / 66 |

The shortest prompts saved 216 ms to first text, covering the
71 ms deficit elsewhere. Retrieval was within 1.3 ms in aggregate
but took 727 ms longer to finish. Overall completion was 942 ms
slower (+2.01%). This comparison covers only the identical answers.

### First-text confirmation in original order

Repeat `2819403` in G/L/L/G order with the same readiness delay.
All 552 streams matched the frozen text, natural stop and usage.
Input, output, pass and proposal counts matched the reverse run
per request. Peak sampled Loom VRAM plus GTT was 29.33 GiB.

| Summed HTTP seconds | Gungnir 1 | Loom 1 | Loom 2 | Gungnir 2 |
|---|---:|---:|---:|---:|
| First text | 32.5394 | 32.8026 | 32.7755 | 32.5566 |
| Complete | 47.8330 | 47.3612 | 47.2167 | 48.0338 |

| Input tokens | n | First text G / L, s | G wins by mean / twice | Complete G / L, s | G wins by mean / twice |
|---|---:|---:|---:|---:|---:|
| Up to 64 | 73 | 5.491 / 5.759 | 73 / 73 | 8.617 / 9.152 | 63 / 61 |
| 65–128 | 43 | 4.580 / 4.569 | 22 / 12 | 14.686 / 14.243 | 10 / 8 |
| 129–2,047 | 2 | 0.272 / 0.245 | 0 / 0 | 0.752 / 0.719 | 0 / 0 |
| Retrieval | 20 | 22.205 / 22.217 | 13 / 11 | 23.878 / 23.176 | 2 / 1 |
| All | 138 | 32.548 / 32.789 | 108 / 96 | 47.933 / 47.289 | 75 / 70 |

Gungnir saved 263 and 219 ms to first text (0.74% by mean).
Neither leg had major faults. Gungnir 1 recorded zero storage
reads; Gungnir 2 read 1.37 MB during prefill and 2.78 MB during
decode. On the 23 requests with no Gungnir reads in either leg,
first text also improved in both pairs (13.028 vs 13.107 s and
13.021 vs 13.134 s).

**GUNG-571 complete.** Across both orders, first text averaged
32.534 vs 32.727 s per panel (−0.59%). Gungnir led on 102 of 138
prompts by mean and on 87 in every pair. Completion averaged
47.901 vs 47.108 s (+1.68%). The four pairs repeat the same 138
answers; the [200-answer comparison](comparison.md) measures
natural responses separately.

## Internal GDN state layout

The 5,436-token trace (4,096 + 1,340) recorded 330 C16 scans
taking 108.15 ms, 3.96 raw GB of fetches, 192 VGPRs and no
scratch. At nine internal boundaries per layer each wave stores
and reloads FP32 state with adjacent lanes 128 floats apart.
Test storing each register across all 512 threads consecutively.
Keep the original layout on entry and exit and preserve C16 cuts.

Against `2819403`, the boundary test passed with aligned splits
through 1,027 rows. The [operator replay](../history/24-26-accuracy/phase24-511.md#qualification)
matched FP32 outputs, packed words, history and state for both
convolution widths and gates at all 12 lengths. All 300 oracle
tokens matched with zero top-k KL and maximum error.

| Rows | A1 ms | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| 4,047 | 2.7425 | 2.8164 | 2.8173 | 2.8066 | +1.52% |
| 4,096 | 2.8107 | 2.8524 | 2.8811 | 2.9164 | +0.11% |

**Reject the layout.** Each leg timed 12 calls after warmup.
Both pairs slowed at 4,047 rows and the direction reversed
between pairs at 4,096. Skip HTTP qualification.

## Defer MTP prompt projections beyond the dense attention window

The 4,096-row MTP setup above costs 22.17 ms. After position 2,051
DFlash2 does not use the MTP vote, so only a subsequent switch to
MTP needs the prompt keys and values. Save the FP32 trunk rows in
the unused draft feature space after warming the ring. At 220 GB/s
the extra 128 MiB read and write should cost about 1.2 ms. Test
whether this saves about 20 ms for a short answer, while preserving
the original prompt projection shape and accepted-token updates
when an answer does switch. Keep checkpoint creation synchronous.

**Keep the deferral for complete, cold, single-chunk prompts from
2,052 rows** with adaptive DFlash2, an empty session and output limit
above one. Use the spare feature rows after the first eight, without
allocating more memory. Write each committed suffix at its usual MTP
position, postponing pooling until the prompt is present. On fallback
restore the original prompt projections without advancing the current
hidden state or position. Exclude the restore cost from the first
MTP width decision, but count it in elapsed time.

43/43 CTests, both prefix replays and all six paired prefill bounds
passed. All 716 oracle IDs matched with zero top-k KL and maximum
error, as did the 73 finite logit rows and 1,168 continuation IDs.
Compare 64 output tokens after eager checkpoint setup and cold
generation. Each run switched after three DFlash2 passes. Output IDs,
total cycles and draft counts agreed at 2,051 (25/60), 2,052 (26/56),
2,053 (26/53) and 4,096 (19/49).

| Retrieval, 20 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Client HTTP completion, s | 23.614 | 23.243 | 23.288 | 23.687 |
| Server prefill, s | 21.917 | 21.946 | 21.986 | 21.986 |

Against `2819403`, all 80 natural responses matched frozen content,
stops and usage. Each leg used 75,708 prompt tokens, 140 outputs,
35 passes and 113 proposals with 101 accepted. No major decode faults.
Mean HTTP completion fell from 23.650 to 23.266 s (−1.63%). All 20
improved in both pairs. Early callback delivery already moved these
projections past the first token. This comparison measures completion.

### Integration with the draft network (`7becb28`)

Repeat the checks after adding the [two draft network changes](proposals.md#combined-draft-network-comparison).
All 43 CTests, both prefix replays and six paired prefill bounds
passed. The 716 oracle tokens matched with zero top-k KL and
maximum error. All 73 finite logit rows and 1,168 continuation IDs
matched. At all four lengths above, eager and cold generation each
ran three DFlash2 passes before switching. The 64 output IDs per
request matched across modes, with unchanged cycle and proposal
counts at every length. The four-stream smoke test used fixed
tables and does not measure changing essay throughput.

### Keep deferred MTP prompt rows in place

At 4,096 rows, saving the residuals before decoding reads and
writes 128 MiB each way. Try placing the decode workspace and
rollback buffers after the residuals when both fit in the existing
prefill allocation. Keep graph addresses fixed and use eager setup
if there is insufficient space. Across 75,708 retrieval prompt tokens,
avoiding the copies could save 22.6 ms at 220 GB/s.

Compare against `f35a302` at 12,288 context with prefix caching
disabled. Use shelf records ending in a request for the history
of the printing press. Force eager setup with a nonempty session,
then repeat with an empty session. Generate 64 tokens ignoring
stops, checking every callback. Both modes handed off to MTP.

| Prompt rows | DFlash2 passes (32 GiB / 28 GiB) | Total passes | Proposals |
|---|---:|---:|---:|
| 2,051 | 3 / 3 | 25 | 60 |
| 2,052 | 3 / 3 | 26 | 56 |
| 2,053 | 3 / 3 | 26 | 53 |
| 4,096 | 3 / 3 | 19 | 49 |
| 4,224 | 3 / 3 | 25 | 51 |
| 4,225 | 4 / 3 | 26 | 60 |
| 5,436 | 3 / 3 | 30 | 62 |
| 6,144 | 3 / 3 | 28 | 54 |
| 6,145 | 3 / 3 | 27 | 59 |

Both builds allocated 25.428 GiB by default and 25.074 GiB under
the 28 GiB cap, retaining the 2 GiB reserve. Explicitly limiting
prefill to 4,096 rows reproduced the lower allocation, IDs and
counts. Across 108 complete runs, eager and cold generation agreed
on IDs, pass and proposal counts, acceptances and per-depth counts.
At each configuration the builds matched on allocation, output IDs,
DFlash2 passes, total passes and proposals. At 4,225 and 6,144 rows,
cancelling after 1, 3 or 25 callbacks reproduced the eager prefix
in all 36 cases.

The trial passed 43 CTests, both prefix replays and all six paired
prefill bounds. The 716 oracle tokens matched with zero top-k KL
and maximum error. All 73 finite logit rows and 1,168 continuation
IDs matched. For retrieval, warm up on the 20 requests once, then
compare against `f35a302` at 8,192 context in ABBA order.

| Retrieval, 20 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Client completion, s | 22.942 | 22.976 | 22.920 | 22.934 |
| Server prefill, s | 21.676 | 21.729 | 21.672 | 21.666 |
| Server time after prefill, ms | 1,221 | 1,200 | 1,202 | 1,221 |

All 80 timed replies matched frozen content, stops and usage.
Every leg took 35 passes and accepted 101 of 113 proposals.
No timed storage reads or major faults. The server interval
after prefill improved on 18 of 20 requests twice, saving 20.6
and 19.3 ms in total. Prefill took 52.3 and 5.9 ms longer.
Client completion rose 34.1 ms then fell 13.7 ms (+0.04% pooled);
11 of 20 requests finished faster twice. **Keep the existing
copy.** The measured saving after prefill did not translate to
a repeatable reduction in completion time.

## Keep packed HC output on layers without draft taps

At 4,096 rows, the trace has 40 separate activation transposes
before the wide input projections (3.68 ms, 336 raw MB). The draft
network reads row-major features at five layers. Use the existing
direct K32 stores on the other eligible GDN layers instead of
disabling them for the entire prompt. Saving 23 transposes at
the mean cost would recover 2.1 ms before producer effects. Keep
attention, the five taps and the initial unnormalized layers on
their existing paths.

**Keep the direct stores.** Against `2819403`, 43/43 CTests, both
prefix replays, six paired bounds and all 716 frozen tokens passed
with zero top-k KL and maximum error. All 73 finite logit rows and
1,168 continuation IDs matched. The 80 retrieval responses matched
content, stops and usage. Per leg: 35 passes, 113 proposals, 101
accepted, zero major decode faults.

| Retrieval, 20 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Client HTTP completion, s | 23.666 | 23.626 | 23.620 | 23.681 |
| Server prefill, s | 21.973 | 21.928 | 21.920 | 21.984 |

Mean prefill fell 54.6 ms (−0.25%) and completion fell 49.7 ms
(−0.21%). Completion improved on 16 requests by mean and 15 in
both pairs. The gain is small but requires only reusing the tap
condition at dispatch.

## Reuse packed activations for the router and shared expert

The 4,096-row trace spent 29.94 ms (481 raw MB) on 40 BF16 router
projections and another 6.39 ms (336 raw MB) transposing the same
inputs for shared gate/up after the routed experts. Pack the input
once, immediately after HC, in its consumed normalization buffer.
Use consecutive K32 reads for both router operands, preserving
the K16 accumulation order. The shared expert can reuse that copy
after routed down. A 25% router improvement would save 7.5 ms
per request before charging the small weight transpose.

**Keep reuse from 1,024 rows.** The 8,192 BF16 elements per row
in the normalized HC buffer cover the packed input plus either
the 256 router rows or the 1,024 expanded gate/up rows. Routed
outputs start beyond that buffer. The shared expert overwrites
only the dead router weights. No increase in workspace.

The router matched the reference at 1,024, 1,025, 4,047 and 6,144
rows and the shared gate/up output matched both with and without
input reuse. 43/43 CTests, both prefix replays and six paired bounds
passed. The 716 frozen IDs matched with zero top-k KL and maximum
error. All 73 finite logit rows and 1,168 continuation IDs matched.

| Retrieval, 20 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Client HTTP completion, s | 23.631 | 23.410 | 23.388 | 23.643 |
| Server prefill, s | 21.928 | 21.710 | 21.687 | 21.946 |

Against `2819403`, mean prefill fell 1.09% and completion fell
1.01%. Both improved on all 20 requests in both pairs. All 80
responses reproduced frozen content, stops and usage; per leg,
35 passes, 113 proposals, 101 accepted and no major decode faults.

### Combined streaming comparison at `b69babb`

**Exclude the first L/G/G/L attempt.** The last Loom server
reported ready with admission open and no compilation errors.
After the 15-second readiness delay its warmup returned an empty
HTTP reply (`curl` 52). The server log contained only the ready
event. Sampled VRAM plus GTT peaked at 28.57 GiB in that leg.
The cause is unknown.

The first three legs reproduced all 414 frozen responses, natural
stops and usage. Both Gungnir legs matched the `2819403` per-request
counts (512 passes, 2,678 proposals and 2,257 acceptances per leg).
Preserve those checks and discard the timings. Repeat the full
sequence with the same preset, memory budget and warmup.

**Exclude the repeat as well.** All 414 measured responses again
passed validation. The two Gungnir legs reproduced the counts above
per request, with zero major faults or storage reads. The last Loom
warmup again returned `curl` 52, with zero bytes in the answer file
and only the ready event in the server log. Its peak sampled VRAM
plus GTT was 28.68 GiB. Across both attempts and the interrupted
natural panels at `187e2b8` and `bef330f`, the last sample came
6.66–6.69 seconds after the first sample above 2 GB of VRAM.
Sampling every 200 ms cannot rule out a shorter spike. Successful
warmups also took around this long to load the weights. Keep this
build's isolated retrieval results separate from the later matched
streaming comparison.

## Dense attention value transpose

The 5,436-row trace spent 44.71 ms across ten dense attention
calls on the initial 2,048 rows (0.231 GB raw fetches, 256 VGPRs
and 28,544 bytes LDS per block). In the FP16 value transpose, 16
adjacent lanes wrote halfwords eight channels apart at a 36-half
stride. Their 144-word spacing hit just two of 32 banks. Group
four positions per lane to write each column as a 64-bit vector.
Keep the WMMA and softmax order and the existing Q8 KV path.
Compare two layouts:

1. XOR each channel index with its 16-channel group number to
   permute the stores across 16 pairs of banks.
2. Add one 36-half row per 16 channels (576 bytes per block).
   Starting rows 0, 8, 17, 25, … cover the same 16 bank pairs,
   with constant offsets for each lane's eight stores.

Both passed `flash-stride`, including a 33-row uniform causal
average with distinct values per channel, position and KV head.
Both matched the 300-token oracle with zero top-k KL and maximum
error. Compare shared libraries on identical random inputs at
bases 0 and 67 and 14 lengths from 1 to 2,051. All 28 BF16 outputs
were finite and exact in each comparison.

Time the complete BF16 attention call with HIP events. Each cell
is the median of five intervals after one warm interval, with 128
calls per interval through 512 rows and 15 above that. Run the
original against XOR, then XOR against padding in a separate ABBA.

| A → B | Rows | A1 ms | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|---:|
| Original → XOR | 128 | 0.0595 | 0.0576 | 0.0576 | 0.0601 | −3.58% |
| | 512 | 0.3539 | 0.3206 | 0.3107 | 0.3480 | −10.07% |
| | 1,024 | 1.3133 | 1.1518 | 1.1513 | 1.3164 | −12.42% |
| | 2,048 | 4.4643 | 3.7700 | 3.9269 | 4.5455 | −14.57% |
| | 2,051 | 4.6627 | 4.0018 | 4.0051 | 4.6819 | −14.31% |
| XOR → padded | 128 | 0.0575 | 0.0560 | 0.0560 | 0.0576 | −2.64% |
| | 512 | 0.3234 | 0.3096 | 0.3043 | 0.3077 | −2.72% |
| | 1,024 | 1.1457 | 1.1068 | 1.1087 | 1.1471 | −3.37% |
| | 2,048 | 3.7672 | 3.5857 | 3.7056 | 3.8867 | −4.74% |
| | 2,051 | 3.9818 | 3.8126 | 3.8183 | 3.9950 | −4.34% |

Both comparisons improved in both pairs at each length. Static
scratch loads and stores went from two to 20 with XOR and back
to eight with padding. At 2,048 rows padding saved 0.181 ms per
call against XOR. Measure retrieval over HTTP against each trial's
own control before selecting a layout.

### Retrieval with XOR indexing

Against `2819403`, the XOR candidate passed 43/43 CTests, both
prefix replays and all six paired prefill bounds. All 716 frozen
tokens matched with zero top-k KL and maximum error. All 73 finite
logit rows and 1,168 continuation IDs matched.

| Retrieval, 20 requests | A1 s | B1 s | B2 s | A2 s | Change |
|---|---:|---:|---:|---:|---:|
| Server prefill | 22.106 | 22.000 | 21.966 | 22.127 | −0.60% |
| HTTP completion | 23.810 | 23.701 | 23.670 | 23.833 | −0.57% |

All 80 replies matched frozen content, stops and usage. Per leg,
75,708 inputs, 140 outputs, 35 passes and 113 proposals with 101
accepted. Counts matched per request. No storage reads or major
faults. Completion improved by 135.5 ms per panel, or 6.78 ms
per request. All 20 improved by mean and 19 in both pairs. At
5,434 inputs one request took 12.4 ms longer in the first pair
and 19.7 ms less in the second. Each group of five at about
2,135, 3,235, 4,335 and 5,435 inputs improved in both pairs.

### Retrieval with padding

**Keep the padded FP16 transpose (`4b7df7d`).** Against `187e2b8`
it passed the same 43 CTests, both prefix replays, six paired
prefill bounds, 716 oracle tokens with zero top-k KL and maximum
error, 73 finite logit rows and 1,168 continuation IDs.

| Retrieval, 20 requests | A1 s | B1 s | B2 s | A2 s | Change |
|---|---:|---:|---:|---:|---:|
| Server prefill | 22.133 | 21.923 | 21.960 | 22.094 | −0.78% |
| HTTP completion | 23.801 | 23.584 | 23.626 | 23.757 | −0.73% |

All 80 replies matched the frozen content, stops and usage. Each
leg reproduced the same per-request counts as the XOR trial, with
zero storage reads and major faults. Completion fell by 216.9 and
131.6 ms, averaging 8.71 ms saved per request. All 20 improved by
mean and 18 in both pairs. The second pair lost 3.6 and 1.9 ms on
two requests. All four length groups improved in both pairs.

The two HTTP trials used different controls. Choose padding based
on the direct operator comparison, fewer scratch instructions and
consistent HTTP gains against its own control. The extra 576 bytes
leave room for two blocks in 64 KiB of LDS.

## Contiguous stores for routed down projections

At 4,096 rows the 16 Q5_K and 24 Q6_K down projections took
40.15 and 66.43 ms (1.39 and 4.12 raw GB of fetches). The
[earlier scatter](../history/24-26-accuracy/phase24-500.md#operator-screens) exchanged
results between half-waves. Instead, within each group of 16,
map weight column `2i + h` to output channel `8h + i`. Each
lane then owns eight consecutive BF16 results. Keep the global
scatter, K order and rounding unchanged. For both formats,
disassembly replaced 80 halfword LDS stores with ten vector
stores at 160 rows, and 64 with eight at 128. No scratch.

The trial passed 43/43 CTests, both prefix replays and all six
paired prefill bounds. All 716 oracle tokens matched with zero
top-k KL and maximum error. All 73 finite logit rows and 1,168
continuation IDs matched. Against `0738177`, short prefill time
changed by +0.007% at 5–64 rows, −0.052% at 65–128 and −0.065%
at 129–512. Only 7/33, 5/15 and 9/30 repetitions respectively
were faster in both pairs.

**Exclude the first retrieval timings.** All 80 responses matched
content, stop and usage. Each leg used 75,708 inputs, 140 outputs,
35 passes and 113 proposals with 101 accepted. No major faults.
A1 read 18.40 MB in prefill and 1.09 MB in decode, the other legs
zero. The first request alone accounted for 50.0 ms of the first
pair's 101.1 ms prefill difference. The second pair saved 6.9 ms
in prefill and 10.0 ms in completion over all 20 requests, with
11 faster on each metric.

Repeat against `0738177` after warming all 20 retrieval requests.
The candidate also contains `bef330f`'s multi-slot ring reservation,
which is inactive on this single-slot workload. All 80 timed
responses and per-request counts matched. No storage reads or major
faults in either prefill or decode.

| Summed seconds | A1 | B1 | B2 | A2 | Faster in both pairs |
|---|---:|---:|---:|---:|---:|
| Prefill | 21.8292 | 21.7838 | 21.7976 | 21.7569 | 7/20 |
| HTTP completion | 23.0998 | 23.0540 | 23.0662 | 23.0252 | 6/20 |

**Reject the channel remapping.** The first pair saved 45.81 ms
to completion and the second lost 41.07 ms. The mean saving of
0.01% gives no convincing reason to change the layout.

## Q6_K scale loads in routed prefill

At 53 and 97 input tokens the 24 routed Q6_K down projections
cost 9.59 and 12.01 ms, with 2.38 and 3.01 raw GB fetched. The
4,096-row trace spent 66.43 ms here (4.12 raw GB). Both tile
sizes loaded the 16 scale bytes as eight halfwords and read the
shared FP16 multiplier twice per superblock. Load the scales as
one unaligned vector and the multiplier once before processing
either half. Retain the 210-byte stride, FP32 product, BF16
rounding and WMMA order.

Disassembly of both tile sizes showed 11 → 2 static global
halfword loads apiece, one additional 128-bit load and no scratch.
The trial passed 43/43 CTests, six paired prefill bounds, 716
oracle tokens with zero top-k KL and maximum error, 73 finite
exact logit rows and 1,168 continuation IDs. Compare short prompts
against `187e2b8` with three warm measurements at each length:

| Prompt rows | A1 ms | B1 ms | B2 ms | A2 ms | Mean change |
|---|---:|---:|---:|---:|---:|
| 5–64 | 63.429 | 63.426 | 63.476 | 63.539 | −0.05% |
| 65–128 | 90.798 | 90.755 | 90.749 | 90.847 | −0.08% |
| 129–512 | 147.763 | 147.692 | 147.713 | 147.788 | −0.05% |

The two pairs saved 0.037 and 0.075 ms per request. Nine of 26
lengths improved in both pairs. These lengths use 128-row tiles.

**Exclude the first retrieval timings.** All 80 responses matched
content, stop and usage. Each leg used 75,708 inputs, 140 outputs,
35 passes and 113 proposals with 101 accepted. No major faults.
A1 read 33.71 MB in prefill and 0.63 MB in decode; the other legs
read zero. The first prompt accounted for 95.1 ms of the first
pair's 103.5 ms HTTP difference. The second pair saved 1.8 ms in
prefill and 5.9 ms in completion across 20 prompts. The five
longest prompts together took 20.8 and 3.3 ms longer in the two
pairs.

Repeat against `187e2b8` after a full retrieval warmup. All 80
timed replies matched the frozen content, stop and usage. Each
request reproduced its pass, proposal and acceptance counts.
Storage reads occurred only during warmup. No major faults.

| Summed seconds | A1 | B1 | B2 | A2 | Faster in both pairs |
|---|---:|---:|---:|---:|---:|
| Prefill | 22.0789 | 22.0657 | 22.0869 | 22.0593 | 6/20 |
| HTTP completion | 23.7440 | 23.7263 | 23.7497 | 23.7237 | 4/20 |

**Reject the scale-load change.** Completion saved 17.78 ms in
the first pair and lost 26.01 ms in the second. The five longest
requests together took 1.28 and 8.38 ms longer. The small short
prefill gains did not carry over to retrieval.

## Short Q8 projections with 2,048 input channels

At 53 prompt rows, the Q8 projections with 2,048 inputs and 512
outputs (shared gate/up and attention K/V) took 3.172 ms across
100 calls, with 66.57 raw MB fetched. Another 30 calls for GDN
beta/alpha took 0.814 ms and 5.35 raw MB. Extend the [register
exchange](#short-q8-projections) to this input width through 64
rows. Keep longer prompts and wider projections unchanged.

The candidate passed 43/43 CTests including the 2,048-channel
comparison against 64×64 WMMA. Both prefix replays, six paired
prefill bounds, 716 oracle tokens with zero top-k KL and maximum
error, 73 finite exact logit rows and 1,168 continuation IDs
passed. Compare against `187e2b8` at 26 prompt lengths with
three warm measurements at each length:

| Rows | A1 ms | B1 ms | B2 ms | A2 ms | Mean prefill change |
|---|---:|---:|---:|---:|---:|
| 5–64 | 63.423 | 62.350 | 62.316 | 63.335 | −1.65% |
| 65–128 (control) | 90.668 | 90.877 | 90.774 | 90.493 | +0.27% |
| 129–512 (control) | 147.586 | 147.758 | 147.658 | 147.400 | +0.15% |

All 33 affected measurements improved in both pairs. Mean savings
at the 11 affected lengths ranged from 0.88 to 1.23 ms per request.

**Exclude the first streaming comparison from qualification.** All
552 responses reproduced content, stop and usage. Every leg used
83,408 input tokens, 2,872 outputs, 512 passes and 2,678 proposals
with 2,257 accepted. All per-request counts agreed. No major faults.
A1 read 33.85 MB during prefill and 19.71 MB in decode, the other
legs zero. On the 73 affected prompts (33–57 inputs), the second
pair saved 71.4 ms to first text (−1.30%) and 87.7 ms to completion
(−1.01%).

### Warmed streaming with 2,048 input channels

Repeat against `187e2b8` after an untimed 138-request panel.
All 552 timed streams reproduced content, stops, usage and
per-request proposal counts. Every measured leg had zero storage
reads and major faults. The warmup read 57.12 MB in prefill and
35.89 MB in decode.

| Summed seconds | n | A1 | B1 | B2 | A2 | Change | Faster twice |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short prefill | 73 | 5.376 | 5.286 | 5.285 | 5.388 | −1.80% | 71 |
| Short first text | 73 | 5.513 | 5.422 | 5.423 | 5.527 | −1.77% | 71 |
| Short completion | 73 | 8.633 | 8.518 | 8.523 | 8.635 | −1.32% | 69 |
| All first text | 138 | 32.707 | 32.608 | 32.606 | 32.712 | −0.31% | 90 |
| All completion | 138 | 48.004 | 47.825 | 47.889 | 47.972 | −0.27% | 88 |

**Keep the short Q8 dispatch.** All 73 affected prompts improved
by mean on all three metrics. The 65 unchanged requests varied
by −0.02% to first text and −0.04% to completion. The comparison
isolates `cac46ef`; it predates the short expert decoder and GDN
scan changes on the integration branch.

## GDN beta and alpha on medium prompts

At 97 rows the 30 Q8 projections from 2,048 inputs to 64 beta
and alpha channels took 1.216 ms (8.06 raw MB). Each launch has
two 128-thread blocks. Even at 240 rows, four blocks take 39 µs
per layer. Try the existing narrow Q8 kernel for 65–512 rows to
spread this work across four waves per 16 tokens, preserving the
split and arithmetic. Halving the projection time would save
0.61 ms at 97 rows. Keep the short and packed dispatches unchanged.

The trial on `bef330f` passed all 43 CTests, both prefix replays
and six paired prefill bounds. All 716 oracle tokens matched with
zero top-k KL and maximum error. All 73 finite logit rows and
1,168 continuation IDs matched.

Compare against `0738177` in a single slot. The intervening GDN
ring change affects only multi-slot verification. Measure three
warm prefills per length:

| Rows | A1 ms | B1 ms | B2 ms | A2 ms | Change | Faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| 5–64 (control) | 63.983 | 63.749 | 63.797 | 63.782 | −0.17% | 15/33 |
| 65–128 | 91.339 | 90.618 | 90.443 | 91.121 | −0.77% | 15/15 |
| 129–512 | 148.682 | 147.905 | 147.835 | 148.195 | −0.38% | 23/30 |

Mean prefill improved in both pairs at each of the 15 affected
lengths. Compare streaming against `bef330f` after an untimed
panel. All 552 timed streams matched content, stops, usage and
per-request counts. No storage reads or major faults.

| Summed seconds, 45 affected prompts | A1 | B1 | B2 | A2 | Change | Faster twice |
|---|---:|---:|---:|---:|---:|---:|
| Prefill | 4.763 | 4.744 | 4.744 | 4.771 | −0.48% | 34 |
| First text | 4.867 | 4.853 | 4.848 | 4.874 | −0.40% | 29 |
| Completion | 15.315 | 15.320 | 15.331 | 15.341 | −0.02% | 22 |

**Keep the existing dispatch.** Affected completion cost 5.30 ms
more in the first pair and saved 9.96 ms in the second. Across all
138 answers completion took 47.142 vs 47.151 s, slower in both
pairs. The small first-text gain did not carry through to completion.

## Reuse the long gate/up decoder on short expert tiles

At 53 rows the 24 Q4_K and 16 Q5_K routed gate/up projections
took 12.44 and 11.16 ms with 1.91 and 1.74 raw GB fetched.
At 1,340 rows the same projections took 55.39 ms. Both shapes
use 128-row expert tiles. Test the [160-row decoder](../history/24-26-accuracy/phase24-500.md#isolated-decoder-comparison)
on gate/up only: convert four bytes from a single masked word and
permute the high halves after the same BF16 rounding bias. A 4%
improvement here would save 0.94 ms per 53-row request. Leave the
Q5_K down projection and narrow predictor arithmetic alone.

Against `2819403`, the candidate passed 43/43 CTests, prefix
replay with and without DFlash2, six paired prefill bounds checks
and all 716 oracle tokens with zero top-k KL and maximum error.
All 73 finite logit rows and 1,168 continuation IDs matched.

| Rows | A1 ms | B1 ms | B2 ms | A2 ms | Change | Faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| 5–64 | 63.585 | 63.234 | 63.163 | 63.495 | −0.54% | 30/33 |
| 65–128 | 90.837 | 90.406 | 90.354 | 90.759 | −0.46% | 14/15 |
| 129–512 | 148.099 | 146.799 | 146.847 | 147.702 | −0.73% | 30/30 |

Mean warm prefill improved at all 26 shelf-record lengths.
The 53-row saving was 0.27 ms; at 240 rows it was 1.13 ms.

In the first streaming ABBA, all 552 streams matched the frozen
content, stops and usage. Each leg used 83,408 input tokens,
2,872 outputs, 512 cycles, 2,678 proposals and 2,257 acceptances.
Counts matched per request. First text took 32.741 / 32.487 /
32.488 / 32.597 s; completion took 48.476 / 47.788 / 47.807 /
47.905 s. A1 read 75.25 MB during prefill and 35.73 MB during
decode. B1 had one major decode fault and a 4 KiB read.

Exclude this ABBA from the decision. In the second pair alone,
neither leg recorded a major fault or storage read. Across the
128 prompts below 3,840 rows, first text fell from 18.475 to
18.359 s (−0.63%, 100 faster), and completion from 32.880 to
32.772 s (−0.33%, 93 faster). The ten unchanged long prompts
took 0.05% longer to first text. Repeat after one untimed panel
to warm the file cache, still with prefix caching disabled.

**Keep the decoder after the warmed repeat.** All 552 timed
responses again reproduced content, stops, usage and proposal
counts. No timed leg recorded storage reads or major faults.
Across the 128 affected prompts, summed client times were:

| Metric | A1 s | B1 s | B2 s | A2 s | Change | Faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| First text | 18.532 | 18.435 | 18.420 | 18.519 | −0.53% | 74/128 |
| Completion | 33.069 | 32.901 | 32.916 | 33.047 | −0.45% | 93/128 |

Server prefill fell 0.57% on these requests. All ten retrieval
prompts below 3,840 rows improved in both pairs on both client
metrics. The ten longer controls changed by −0.03% on each.
Across all 138 prompts, first text fell from 32.714 to 32.612 s
and completion from 48.151 to 47.996 s.

### Integrated short expert decoder (`f35a302`)

After merging the decoder into `bef330f`, all 43 CTests, both
prefix replays and six paired prefill bounds checks passed. The
five oracle runs matched 716 tokens with zero top-k KL and maximum
error. All 47 medium and packed-boundary comparisons reported zero
error and matching continuation IDs.

The scheduler passed stalled-reader, cancellation and reuse checks.
Three width-eight runs of 196 cycles each matched the [span
control](concurrency.md#integrated-span-reservation-bef330f)
on all token IDs and 784 per-slot counts per run. Each committed
1,315 tokens. The single fixed HTTP smoke window checks serving only.

## Short FP32 GDN scan

At 53 rows, 30 short GDN scans took 3.91 ms with 57.74 MB of
raw fetches, 96 VGPRs and 16,512 bytes of LDS per block. Each
wave performs two 32-lane sums per column for eight columns at
every token. Use the ordered lane permutations from decode for
both sums, preserving all five XOR steps and the 64-row boundary.

Compare the two libraries on the same random inputs and initial
state at 15 lengths from 1 to 64, convolution widths three and
four and both gate settings. All 60 comparisons matched for
history, final state, packed results and FP32 outputs. Time 100
calls per leg with HIP events after warmup. Mean milliseconds
per call across the four configurations:

| Rows | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| 5 | 0.0280 | 0.0242 | 0.0244 | 0.0281 | −13.38% |
| 32 | 0.1010 | 0.0781 | 0.0804 | 0.1048 | −23.04% |
| 53 | 0.1586 | 0.1265 | 0.1298 | 0.1631 | −20.36% |
| 64 | 0.1892 | 0.1504 | 0.1523 | 0.1934 | −20.90% |

In the shelf-record replay against `2819403`, all 26 logit rows
were finite and exact and all 416 continuation IDs matched per
leg. Mean prefill through 64 rows took 63.599 / 62.749 / 62.662 /
63.614 ms (−1.42%). Of 33 warm samples, 30 improved in both pairs.
At 53 rows prefill fell from 72.30 to 71.05 ms. The 65–128 and
129–512 controls moved −0.002% and −0.11%.

The timed implementation passed 43/43 CTests, both prefix replays,
six paired prefill bounds, 716 oracle tokens with zero top-k KL
and maximum error, 73 finite logit rows and 1,168 continuation IDs.
All 552 timed streams matched frozen content, stops and usage.
Each leg reproduced 83,408 prompt tokens, 2,872 outputs, 512 passes,
2,678 proposals and 2,257 accepted. Counts matched per request.
No storage reads or major faults. For the 73 affected prompts
(33–64 rows):

| Metric | A1 s | B1 s | B2 s | A2 s | Change | Faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| Server prefill | 5.380 | 5.296 | 5.300 | 5.370 | −1.43% | 70/73 |
| First text | 5.516 | 5.432 | 5.441 | 5.506 | −1.36% | 64/73 |
| Completion | 8.659 | 8.550 | 8.598 | 8.638 | −0.86% | 55/73 |

The other 65 prompts took 0.02% longer to first text and 0.04%
longer to finish. Across all 138, first text fell from 32.697 to
32.626 s and completion from 48.123 to 48.066 s.

**Keep the shared reduction (`9e0fdba`).** After moving it to
`gdn_wave.hpp`, gfx1151 instruction encodings matched the timed
scan and all four `2819403` decode recurrence specializations.

### Integrated short scan (`2095fea`)

The merged build includes the short expert decoder and padded
attention transpose. All 43 CTests, both prefix replays and six
paired prefill bounds passed. All 716 oracle tokens matched with
zero top-k KL and maximum error. The 47 medium and packed-boundary
comparisons reported zero error and matching continuation IDs.

Eager and cold generation switched to MTP after three DFlash2
passes at each of the four [prompt boundaries](#defer-mtp-prompt-projections-beyond-the-dense-attention-window).
Both reproduced 25/60, 26/56, 26/53 and 19/49 passes/proposals
at 2,051, 2,052, 2,053 and 4,096 rows respectively. The scheduler
passed stalled-reader, cancellation and reuse checks. Three
196-cycle width-eight runs matched the span control on all IDs
and 784 per-slot counts per run, with 1,315 commits each.

## Matched streaming at `bef330f`

Repeat the [G/L/L/G comparison](#first-text-confirmation-in-original-order)
through multi-slot span reservation, before the short expert decoder,
attention transpose and short scan. All 552 streams matched the frozen
answers, stops and usage. Each leg used 83,408 prompt and 2,872 output
tokens. Gungnir reproduced the `2819403` per-request counts in both
orders: 512 passes, 2,678 proposals and 2,257 accepted per leg.
Startup used 25.33 GiB. Peak sampled Loom VRAM plus GTT was 29.33 GiB.

| Summed HTTP seconds | Gungnir 1 | Loom 1 | Loom 2 | Gungnir 2 |
|---|---:|---:|---:|---:|
| First text | 32.3941 | 32.8410 | 32.9066 | 32.3531 |
| Complete | 47.2662 | 47.3527 | 47.4382 | 47.1644 |

Gungnir finished the 138 identical answers sooner in both pairs,
by **86 and 274 ms**. Mean time fell 1.52% to first text and 0.38%
to completion.

| Input tokens | n | First text G / L, s | G wins by mean / twice | Complete G / L, s | G wins by mean / twice |
|---|---:|---:|---:|---:|---:|
| Up to 64 | 73 | 5.519 / 5.751 | 73 / 73 | 8.632 / 9.131 | 63 / 63 |
| 65–128 | 43 | 4.596 / 4.580 | 16 / 11 | 14.608 / 14.288 | 13 / 10 |
| 129–2,047 | 2 | 0.273 / 0.245 | 0 / 0 | 0.751 / 0.720 | 0 / 0 |
| Retrieval | 20 | 21.985 / 22.298 | 15 / 14 | 23.224 / 23.256 | 13 / 13 |
| All | 138 | 32.374 / 32.874 | 104 / 98 | 47.215 / 47.395 | 89 / 86 |

From first text to completion, Gungnir still took 14.842 vs 14.522 s.
It saved 267 ms on the shortest prompts but lost 304 ms at 65–128
tokens and 281 ms on retrieval. The latter gap was 714 ms in the
earlier G/L/L/G run. These are separate matched panels; use the
isolated comparisons above to attribute individual changes.

Gungnir read 38.78 / 0.004 MB during prefill and 8.36 / 3.62 MB
during decode. The second leg recorded one major prefill fault on
the first request. No major decode faults. As a sensitivity check,
exclude requests with any Gungnir major fault or over 1 MB read
across its two legs. For the remaining 134 answers, completion still
favored Gungnir in each pair (43.631 vs 43.783, 43.587 vs 43.888 s).

### Reverse-order streaming at `bef330f`

Both Loom warmups succeeded in L/G/G/L order. All 552 streams
matched the frozen content, natural stop and usage, with 83,408
input and 2,872 output tokens per leg. Sampled Loom VRAM plus
GTT peaked at 29.33 GiB. Both Gungnir legs matched the original
order per request (512 passes, 2,678 proposals, 2,257 accepted),
with zero storage reads and major faults in prefill and decode.

| Summed HTTP seconds | Loom 1 | Gungnir 1 | Gungnir 2 | Loom 2 |
|---|---:|---:|---:|---:|
| First text | 32.8396 | 32.3553 | 32.3687 | 32.9365 |
| Complete | 47.3394 | 47.1377 | 47.1311 | 47.5496 |

Gungnir finished sooner by 202 and 419 ms, winning on 91 of 138
requests by mean and 85 in both pairs. First text arrived sooner
on 100 requests by mean and 94 in both pairs.

**Gungnir won all four pairs across both orders** on the same 138
streamed answers. Averaging the four panel totals per engine,
first text took 32.368 vs 32.881 s (−1.56%) and completion took
47.175 vs 47.420 s (−0.52%). The 513 ms first-text advantage
covered a 268 ms deficit from first text to completion (14.807
vs 14.539 s). This measures repeatability on one panel.

| Endpoint | G faster by four-run mean | G faster in every pair | L faster in every pair |
|---|---:|---:|---:|
| First text | 100/138 | 92/138 | 21/138 |
| Completion | 88/138 | 82/138 | 37/138 |

| Input tokens | n | Mean completion across both orders, G / L (s) | G − L (ms) |
|---|---:|---:|---:|
| Up to 64 | 73 | 8.609 / 9.148 | −540 |
| 65–512 | 45 | 15.351 / 14.994 | +356 |
| Retrieval | 20 | 23.216 / 23.277 | −62 |

The original G/L/L/G traces identify where the middle group lost
time. Split the [frozen prompts](../history/34-43-serving/phase41.md) by task and subtract
each request's first-text timestamp from its completion timestamp:

| Task | n | Outputs | G passes | Mean interval G / L (s) | G − L by pair (ms) |
|---|---:|---:|---:|---:|---:|
| C++ generation | 21 | 1,729 | 257 | 7.653 / 7.388 | +276 / +253 |
| C++ repair | 12 | 503 | 83 | 2.521 / 2.451 | +71 / +71 |
| Conversation | 12 | 54 | 12 | 0.315 / 0.345 | −23 / −36 |

The 33 C++ answers accounted for 340 passes, with 1,872 accepted
proposals out of 2,210. Gungnir spent 1.193 s drafting and 8.915 s
verifying. Closing the 335 ms interval gap at unchanged yield would
require saving about 0.99 ms per pass. These naturally stopped
answers are separate from the fixed 512-token coding workload.
The reverse order confirmed this gap: the same 33 answers took
10.153 vs 9.830 s after first text, losing 418 and 227 ms.
Including first text, the four-run mean for identical C++ answers
was 13.821 vs 13.445 s. Gungnir finished six of 33 sooner by mean,
five in every pair.

### Interrupted natural panel

Exclude the separate 200-request L/G/G/L timings. The final Loom
warmup returned an empty reply (`curl` 52) after reporting ready
with zero compilation errors. Its log recorded only readiness and
peak sampled VRAM plus GTT was 28.68 GiB. The cause remains unknown.
All 600 completed responses matched their own frozen answers, stops
and usage. Each leg used 87,513 prompt tokens; Gungnir generated
8,282 tokens and Loom 8,850. Both Gungnir legs matched per request
at 2,456 passes, 8,089 proposals and 5,699 accepted. The [fresh
G/L/L/G run](comparison.md#complete-answers-at-bef330f)
completed all four legs with the same warmup and memory budget.

## One packed input for all FFN projections

At 4,096 rows, Q4_K and Q5_K routed gate/up took 95.84 and
67.63 ms with 6.53 and 5.78 raw GB fetched. The router already
packs the same inputs in 32-channel tiles for the shared expert.
Check whether scattered token reads with this stride are fast
enough to dispense with the row-major copy.

Operator probe on `bef330f`: spread eight assignments per token
over 256 experts. Compare with the reference at 128 and 160 rows
per tile. The prefill WMMA test and all ten BF16 comparisons
passed. Time 32 calls per leg after warmup, excluding packing.
The last column estimates the saving over 24 Q4_K and 16 Q5_K
calls on these synthetic routes.

| Tokens | Tile | Q4_K change | Q5_K change | Estimated ms saved |
|---|---:|---:|---:|---:|
| 1,025 | 128 | −3.75% | −7.61% | 4.13 |
| 2,135 | 128 | −0.84% | −0.52% | 0.88 |
| 3,839 | 128 | −1.24% | −1.63% | 2.50 |
| 4,096 | 160 | −0.29% | −1.38% | 1.29 |
| 5,436 | 160 | +0.74% | −3.81% | 2.96 |

Only Q4_K at 5,436 rows changed direction between pairs. The
second Q5_K pair at that length saved 482 µs versus 29 µs in
the first. Writing packed HC output directly removes 40 packing
launches and 1.34 GB of reads plus writes at 4,096 rows, about
6.1 ms at 220 GB/s before cache effects.

**Keep the direct stores (`b4f8f5e`, integrated at `ee52fac`).**
From 1,024 rows, use them with packed HC, BF16 routers, matching
Q4_K or Q5_K routed gate/up and Q8_0 shared gate/up. Keep the
mixed input live in its existing buffer. Reuse the consumed HC
normalization buffer for the packed router weights and then the
expanded shared weights. Other combinations retain their old layout.

The candidate passed 43 CTests, both prefix replays, six prefill
bounds, scheduler checks and four-slot token and count comparisons.
All 716 oracle tokens matched with zero top-k KL and maximum error.
The 73 finite logit rows and 1,168 continuation IDs matched.
After one warmup panel, compare against `2095fea` at 8,192 context.

| Retrieval, 20 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Client completion, s | 22.813 | 22.681 | 22.732 | 22.777 |
| Server prefill, s | 21.543 | 21.414 | 21.461 | 21.506 |

All 80 timed replies reproduced the frozen text, stop and usage.
Each leg took 35 passes and accepted 101 of 113 proposals, with
zero timed storage reads or major faults. Prefill fell 0.40%;
completion fell 0.39% (132 and 45 ms saved). Completion improved
on 17 of 20 requests by mean and 14 in both pairs. The five
longest prompts saved 67 and 38 ms. At roughly 3,235 rows the
pairs disagreed, saving 14 ms then losing 13 ms.

## Interrupted streaming comparison at `1b1c573`

The integrated build through the short Q8 reader passed 43 CTests,
both prefix replays, six prefill bounds and the oracle, continuation
and scheduler checks. All three 196-cycle repetitions matched the
width-eight control IDs and counts. The first streaming leg validated
138 answers (83,408 input and 2,872 output tokens), with 512 passes
and 2,257 accepted proposals out of 2,678.

**Exclude the timing.** The first Loom warmup returned an empty
reply after the usual 15-second delay. With a 29,184 MiB budget,
the initial status showed ready, with 26,937,995,264 primary bytes
reserved and none committed. The server remained reachable. Its
next status showed registration failed, code 8, “model residency
is waiting for capacity”. Peak sampled VRAM plus GTT was 28.67 GiB.
This identifies the reported error for this attempt only. Earlier
empty replies lack a post-failure status. Use a complete comparison
on the newer integrated engine.

## Matched streaming at `ee52fac`

Both Loom warmups passed at 29,184 MiB. The integrated build through
shared packed FFN inputs ran in G/L/L/G order, before the third-step
confidence change. All 552 streams matched the frozen text, stop,
`[DONE]` and usage. Each leg used 83,408 input and 2,872 output tokens.
Both Gungnir legs reproduced the `bef330f` per-request counts: 512
passes, 2,678 proposals and 2,257 accepted. Gungnir started at 25.33
GiB allocated. Loom's sampled VRAM plus GTT peaked at 28.98 GiB.

| Summed HTTP seconds | Gungnir 1 | Loom 1 | Loom 2 | Gungnir 2 | Mean G / L |
|---|---:|---:|---:|---:|---:|
| First text | 31.829 | 32.697 | 32.681 | 31.735 | 31.782 / 32.689 |
| After first text | 14.830 | 14.478 | 14.406 | 14.756 | 14.793 / 14.442 |
| Complete | 46.659 | 47.175 | 47.087 | 46.491 | 46.575 / 47.131 |

**First text arrived 2.77% sooner and completion took 1.18% less
time.** The full panel finished 516 and 596 ms sooner. Of 138
requests, 96 reached first text sooner in both pairs and 88 finished
sooner in both. This confirms the advantage for one order on this
build. The [two-order result](#reverse-order-streaming-at-bef330f)
uses the earlier build.

| Prompt group | n | Mean completion G / L (s) | G − L after first text (ms) |
|---|---:|---:|---:|
| Up to 64 input tokens | 73 | 8.440 / 9.079 | −261 |
| 65–2,047 | 45 | 15.287 / 14.845 | +375 |
| Retrieval | 20 | 22.848 / 23.206 | +237 |

The 33 C++ requests in the middle group took 13.764 vs 13.323 s
to complete (+3.31%). After first text, generation lost 333 ms
and repair lost 71 ms. Together they used 340 passes, with 1.192 s
drafting and 8.907 s verifying on average. Closing the 404 ms
post-first-text gap at unchanged yield requires 1.19 ms per pass.
These are naturally stopped answers, separate from the
[fixed-work coding panel](comparison.md#reverse-order-fixed-work-at-ee52fac).

Gungnir read 59.07 / 0 MB during prefill and 26.64 / 3.89 MB
during decode. The only major fault was on request 1 during the
first prefill. Applying the earlier sensitivity check (exclude any
major fault or over 1 MB read across both Gungnir legs) leaves
119 requests. Gungnir still finished 773 and 841 ms sooner. On
the 22 remaining C++ answers it took 212 ms longer in each pair.
This filter removes 11 of 33 C++ answers, so keep the full panel
as the primary comparison.

## Streaming in L/G/G/L order at `bc68b54`

Both Loom warmups passed at 29,184 MiB. All 552 responses passed
the frozen text, stop, `[DONE]` and usage checks. Each leg used
83,408 inputs and 2,872 outputs. Both Gungnir legs matched all 138
per-request counts in the [non-streaming run](comparison.md#non-streaming-completion-in-lggl-order-at-bc68b54):
514 passes, 2,699 proposals and 2,258 accepted.

| Summed HTTP seconds | Loom 1 | Gungnir 1 | Gungnir 2 | Loom 2 | Mean G / L |
|---|---:|---:|---:|---:|---:|
| First text | 32.816 | 31.807 | 31.780 | 32.761 | 31.793 / 32.789 |
| After first text | 14.630 | 14.649 | 14.542 | 14.447 | 14.595 / 14.538 |
| Complete | 47.446 | 46.455 | 46.322 | 47.208 | 46.389 / 47.327 |

First text arrived 3.04% sooner and completion took 1.98% less
time. Of 138 requests, 101 reached first text sooner in both pairs
and 94 finished sooner twice. The 33 identical C++ answers took
13.657 vs 13.422 s to complete (+1.75%). The 20 retrieval answers
took 22.803 vs 23.241 s (−1.88%).

Gungnir allocated 25.34 GiB. Loom's sampled peak was 28.98 GiB.
Gungnir read 3.79 / 0 MB. The strict zero-major-fault check failed
on request 1 in G1, with one fault and 196,608 bytes read during
decode. Excluding it leaves 137 requests with no major faults and
at most 1 MB of reads each across the two Gungnir legs. Completion
still saved 1,002 and 920 ms (45.886 vs 46.847 s, −2.05%).

## Streaming in both orders at `bc68b54`

G/L/L/G reproduced all 552 frozen responses, including text, stop,
`[DONE]` and usage. Both orders together checked 1,104 streams.
Each Gungnir leg matched the corresponding non-streaming counts on
every request. The last column averages the four legs per engine.

| Summed HTTP seconds | G1 | L1 | L2 | G2 | Both orders G / L |
|---|---:|---:|---:|---:|---:|
| First text | 31.999 | 32.769 | 32.758 | 31.753 | 31.835 / 32.776 |
| After first text | 14.808 | 14.432 | 14.407 | 14.604 | 14.651 / 14.479 |
| Complete | 46.807 | 47.201 | 47.165 | 46.358 | 46.485 / 47.255 |

Gungnir delivered first text 2.87% sooner and finished 1.63% sooner.
All four pairs favored Gungnir on both sums. Of 138 requests, 95
reached first text sooner in all four pairs and 84 finished sooner
in all four. The time after first text averaged 172 ms longer across
the panel. Completion on the 33 C++ answers took 13.706 vs 13.379 s
(+2.44%) and on the 20 retrieval answers 22.822 vs 23.210 s (−1.67%).

The G/L/L/G servers allocated 25.34 GiB for Gungnir and peaked at
29.33 GiB sampled for Loom. Gungnir read 177.16 / 0.39 MB with no
major faults. Restrict both comparisons to the same requests with no
major faults and at most 1 MB of reads across the two Gungnir legs
in **each** order. The remaining 83 took 28.331 vs 29.194 s to
complete (−2.95%), saving 931, 894, 767 and 859 ms. The full result
above includes the earlier fault and all heavy reads.
