# Short Q8, expert and GDN kernels

[Qwen4 history](../README.md) · [Qwen4 time to first text](../latency.md)

## Short Q8 projections with 2,048 input channels

At 53 prompt rows, the Q8 projections with 2,048 inputs and 512
outputs (shared gate/up and attention K/V) took 3.172 ms across
100 calls, with 66.57 raw MB fetched. Another 30 calls for GDN
beta/alpha took 0.814 ms and 5.35 raw MB. Extend the [register
exchange](short-prefill.md#short-q8-projections) to this input width through 64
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
use 128-row expert tiles. Test the [160-row decoder](../../history/24-26-accuracy/phase24-500.md#isolated-decoder-comparison)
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
control](../concurrency/span-reservation.md#integrated-span-reservation-bef330f)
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
passes at each of the four [prompt boundaries](packed-state.md#defer-mtp-prompt-projections-beyond-the-dense-attention-window).
Both reproduced 25/60, 26/56, 26/53 and 19/49 passes/proposals
at 2,051, 2,052, 2,053 and 4,096 rows respectively. The scheduler
passed stalled-reader, cancellation and reuse checks. Three
196-cycle width-eight runs matched the span control on all IDs
and 784 per-slot counts per run, with 1,315 commits each.

---

[Previous: Attention layout and routed prefill](attention.md) · [All chapters](../latency.md) · [Next: Shared feed-forward inputs and matched streaming](matched-streams.md)
