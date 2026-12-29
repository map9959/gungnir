# Shared feed-forward inputs and matched streaming

[Qwen4 history](../README.md) · [Qwen4 time to first text](../latency.md)

## Matched streaming at `bef330f`

Repeat the [G/L/L/G comparison](first-token.md#first-text-confirmation-in-original-order)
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
[individual experiments](../latency.md) to attribute changes.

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
time. Split the [frozen prompts](../../history/34-43-serving/phase41.md) by task and subtract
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
G/L/L/G run](../comparison/matched-answers.md#complete-answers-at-bef330f)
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
[fixed-work coding panel](../comparison/draft-precision.md#reverse-order-fixed-work-at-ee52fac).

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
per-request counts in the [non-streaming run](../comparison/integrated.md#non-streaming-completion-in-lggl-order-at-bc68b54):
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

---

[Previous: Short Q8, expert and GDN kernels](short-kernels.md) · [All chapters](../latency.md)
