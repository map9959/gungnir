# Merged prefill and medium prompts

[Qwen4 history](../README.md) · [Qwen4 time to first text](../latency.md)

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

Repeat the [streaming protocol](short-prefill.md#matched-streaming-comparison)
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

Repeat the [matched streaming comparison](short-prefill.md#matched-streaming-comparison)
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

---

[Previous: Draft cache and short prompt projections](short-prefill.md) · [All chapters](../latency.md) · [Next: Draft encoder batching and Q8 precision](draft-encoder.md)
