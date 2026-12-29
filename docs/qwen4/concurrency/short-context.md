# Projection fusion and short-context attention

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## Fuse width-eight HC postprocessing into the down projection

In the 36-cycle trace, 2,880 native Q8 folded down calls averaged
12.62 µs (64 VGPRs, no scratch). Each separate postprocessing
launch averaged 1.70 µs. Write the four injection values directly,
apply SiLU at each low-rank producer and let the last producer per
group of 32 columns quantize the eight rows. Reuse the shared expert's
self-resetting counters on the same stream. This removes 80 launches
per pass (0.136 ms before synchronization costs).

Against `bef330f`, the trial passed 43 CTests and 300 oracle tokens
with zero top-k KL and maximum error. The operator test poisoned the
outputs and checked codes, scales, injection and reset counters over
eight successive calls. In the fixed native comparison all IDs and
per-slot counts matched, including 1,315 commits per 196 cycles.
No storage reads or major faults in the timed repetitions.

| Native ms/cycle | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Warm repetition 1 | 29.484 | 29.424 | 29.397 | 29.538 |
| Warm repetition 2 | 29.523 | 29.406 | 29.443 | 29.544 |

Warm median latency fell from 29.531 to 29.415 ms/cycle (−0.39%).
The paired means saved 0.089 and 0.121 ms.

Repeat the [four-stream HTTP comparison](span-reservation.md#integrated-span-reservation-bef330f)
against `bef330f`. All 208 timed streams completed 400 tokens
without errors or cancellation. Fixed prompt event counts matched
across legs. Each server allocated 23.91 GiB with four predictors
and 16 verification rows.

| Work | Windows per build | Mean overlap tok/s A / B | Change | Mean first text ms A / B |
|---|---:|---:|---:|---:|
| Changing essays | 10 | 222.231 / 221.565 | −0.30% | 214.43 / 214.11 |
| Tables | 4 | 281.480 / 281.782 | +0.11% | 283.42 / 281.42 |
| Code | 4 | 218.959 / 219.883 | +0.42% | 216.18 / 220.52 |
| Additional tables | 4 | 306.059 / 307.306 | +0.41% | 289.53 / 285.50 |
| Additional code | 4 | 242.157 / 241.943 | −0.09% | 219.18 / 218.48 |

**Reject the fusion.** Changing essays averaged 221.93 / 220.11 /
223.02 / 222.53 tok/s in A/B/B/A order (−0.82%, +0.22% by pair).
Window ranges overlapped at 219.24–225.24 and 214.85–227.49 tok/s.
The native improvement did not repeat on the target workload.

## Move Q6_K centering to the activation

The 864 width-eight Q6_K down calls averaged 96.46 µs, or
2.315 ms per cycle. Try computing the dot of each four-byte
activation with four copies of −32 once, then use that integer
as the accumulator for unsigned six-bit weights throughout the
stripe. This preserves each dot and the FP32 evaluation order.

For all group sizes, 32-row stripes grew from 59 to 77 VGPRs,
16-row stripes from 65 to 81, without spills. Skip timing this
version. Restricting the change to groups of one or two consumers
kept both original register counts and zero scratch. The latter
passed 43 CTests and matched 300 oracle tokens with zero top-k KL
and maximum error. All four timed legs reproduced the reference
IDs, per-slot counts and 1,315 commits per 196 cycles.

| Native ms/cycle against `bef330f` | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Warm repetition 1 | 29.474 | 29.521 | 29.489 | 29.504 |
| Warm repetition 2 | 29.482 | 29.529 | 29.482 | 29.499 |

**Reject both variants.** The restricted version cost 0.047 ms
in the first pair and saved 0.016 ms in the second. Warm median
latency rose from 29.491 to 29.505 ms per cycle.

## Read the normalized residual before the wide HC barrier

In 36 width-eight cycles the 2,916 HC up projections took 1.152
ms/cycle with 101.01 raw MB of fetches. At `bef330f` the four
coalesced FP32 residual loads followed the barrier. Each wave
consumes one row at this width. Starting those reads before the
sigmoid could save 0.041 ms/cycle if it hid 0.5 µs per projection.

Moving the loads in source left all four after the barrier in
disassembly (213 VGPRs). With a compiler scheduling barrier and
explicit register inputs the loads preceded the first exponential
and the barrier (212 VGPRs, no scratch). Only time this second
version. All 43 CTests passed and 300 oracle tokens matched with
zero top-k KL and maximum error. All 12 fixed 196-cycle repetitions
reproduced the reference IDs, 784 per-slot counts and 1,315 commits.
Discard repetition zero in each process. A1 read 48.69 MB during
that repetition. All eight warm repetitions had zero storage reads
and major faults.

| Native ms/cycle against `bef330f` | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Warm repetition 1 | 29.4723 | 29.4945 | 29.5417 | 29.5336 |
| Warm repetition 2 | 29.5358 | 29.5310 | 29.5326 | 29.5276 |

**Reject the prefetch.** The paired means cost an additional
8.7 and 6.6 µs per cycle. Warm median latency was effectively
unchanged at 29.5306 vs 29.5318 ms. Skip HTTP qualification.

## Schedule heavily shared experts first

The routed projections took 10.95 ms per cycle in the 36-cycle
width-eight profile. Gate/up used 224 VGPRs for Q4_K and 112 for
Q5_K. Blocks serving four consumers do more integer dots and
reductions than singletons at the same register allocation. Try
running those blocks first to reduce the wait for the last blocks
in each grid. Reserve groups by consumer count (4+, 3, 2, 1),
keeping split experts adjacent and preserving each token's ranks.

Against `2095fea`, all 43 CTests passed, including checks for split
experts and 64 singletons. All 300 oracle tokens matched with zero
top-k KL and maximum error. All 12 fixed 196-cycle runs reproduced
the reference IDs, 784 per-slot counts and 1,315 commits. Exclude
the first repetition per process. The eight warm repetitions had
zero storage reads and major faults.

| Native ms/cycle | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Warm repetition 1 | 29.5434 | 29.6356 | 29.6370 | 29.5542 |
| Warm repetition 2 | 29.5067 | 29.6319 | 29.6385 | 29.5114 |

**Reject the reordering.** Mean cycle time increased by 109 and
105 µs in the two pairs. Warm median latency rose from 29.5274
to 29.6363 ms (+0.37%). Skip HTTP qualification.

## Skip sparse index work when context capacity rules out QSA

The 36-cycle width-eight trace used a 1,024-token context. The
ten target key index projections and stores took 0.0733 ms/cycle
(2.97 raw MB), with additional index work during prediction and
catch-up. Sparse attention first runs at 2,052 tokens. The engine
requires capacities divisible by 256, so through 2,048 tokens we
can omit both index histories, their projections and stores and
their checkpoint copies. At 1,024 this saves 13.75 MiB across
four slots and four predictors. At 2,304 and above, retain the
index from the first token, including during dense prefill.

Against `bef330f`, the candidate passed 43 CTests, both prefix
replays, all six long multi-prefill bounds and the short six-slot
bounds with and without MTP. Both the default and 2,048-context
300-token oracle checks returned zero top-k KL and maximum error.
The scheduler, ordinary and mixed sparse MTP paths passed, including
stalled readers, cancellation, slot reuse and swapped histories.
All 12 runs of the fixed 196-cycle probe matched the 1,315 IDs
and 784 per-slot counts. No warm repetition had a major fault
or storage read.

| Native ms/cycle | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Warm repetition 1 | 29.5267 | 29.3772 | 29.3723 | 29.4874 |
| Warm repetition 2 | 29.5276 | 29.4159 | 29.3790 | 29.5315 |

Warm median latency fell 29.5272→29.3781 ms/cycle (−0.50%).
The two paired means saved 131 and 134 µs.

### Short-context checkpoint restores

Compare `bef330f` with `d341fe6` using two slots, two predictors,
FP16 KV and 256-token prefill chunks. Save the last full non-final
chunk. Overwrite the slot with unrelated work, reject another
session and an edited prefix, then restore the original. Append
1, 4, 5 or 239 tokens, verify widths 4, 2, 3 and 4 and request
the next full logit row. At 2,304 capacity this includes prompts
of 2,049, 2,052, 2,053 and 2,287 tokens.

| Capacity | Restored tokens | GPU allocation saved, bytes |
|---|---:|---:|
| 512 | 256 | 5,406,208 |
| 2,048 | 1,792 | 21,626,368 |
| 2,304 | 2,048 | 0 |

All 12 cases in each build matched uncached seeds, commit counts,
output IDs and finite logits exactly. The two builds also matched
each other's seeds, counts and IDs. Only the two dense capacities
saved memory, including checkpoint storage.

### Four-stream HTTP at dense capacities

Repeat the [four-stream comparison](span-reservation.md#integrated-span-reservation-bef330f)
at 1,024 context with `bef330f` as A and `d341fe6` as B. All
208 timed streams completed 400 tokens without cancellation or
error. Each essay delivered 400 events; fixed event counts matched
across legs. Greedy parity, swapped histories and mixed MTP passed
with seven rejected spans and zero maximum AR KL. Report arithmetic
means of the common-window rates.

| Mean overlap tok/s | Windows per build | A1 | B1 | B2 | A2 | A / B | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Changing essays | 10 | 219.26 | 220.55 | 221.79 | 220.37 | 219.82 / 221.17 | +0.62% |
| Tables | 4 | 281.27 | 282.94 | 282.86 | 279.86 | 280.56 / 282.90 | +0.83% |
| Code | 4 | 219.81 | 220.15 | 220.28 | 219.64 | 219.73 / 220.22 | +0.22% |
| Additional tables | 4 | 309.30 | 307.10 | 307.31 | 307.72 | 308.51 / 307.21 | −0.42% |
| Additional code | 4 | 243.14 | 246.35 | 241.07 | 242.05 | 242.59 / 243.71 | +0.46% |

Essays improved 0.59% and 0.64% in the two pairs. Ranges overlapped
at 216.64–222.50 and 218.22–224.83 tok/s. Mean first text took
214.37 and 213.95 ms. Over the 40 essay streams per build, A accepted
6,204 of 9,844 proposals and B accepted 6,244 of 9,836. Summed
server decode time per step fell from 29.869 to 29.816 ms. This
includes admissions and tails outside the common interval. The
changing prompts also differed in yield.

Additional tables lost both pairs. Every stream reached width
16. B needed 1,964 steps versus 1,953, with 4,420 versus 4,431
acceptances. Time per step fell from 43.135 to 43.018 ms. Repeat
with the latest prefill and decode changes in reverse order. At
unchanged essay yield the 230 tok/s goal still requires 3.84% less
time per cycle.

### Reverse-order check of dense-only capacities

Compare `ee52fac` (A) and `7b47acc` (B) in B/A/A/B order. The
candidate passed 43 CTests, 47 exact sweep rows, 104 prefill seeds,
both prefix replays, eight prefill bounds and three width-eight
repetitions. Both 300-token oracle checks had zero top-k KL and
maximum error. Checkpoint restores at 2,048 and 2,304 capacity
matched uncached generation after four-row speculation. The scheduler,
swapped histories and mixed MTP checks passed with zero maximum AR KL.
All 208 timed HTTP streams completed 400 tokens. Each essay delivered
400 events and the fixed event counts matched across builds.

| Mean overlap tok/s | Windows per build | B1 | A1 | A2 | B2 | A / B | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Changing essays | 10 | 221.52 | 221.22 | 221.66 | 219.26 | 221.44 / 220.39 | −0.48% |
| Tables | 4 | 283.56 | 282.79 | 283.46 | 283.34 | 283.13 / 283.45 | +0.11% |
| Code | 4 | 218.49 | 220.17 | 220.30 | 220.75 | 220.24 / 219.62 | −0.28% |
| Additional tables | 4 | 310.59 | 307.37 | 309.57 | 310.08 | 308.47 / 310.33 | +0.60% |
| Additional code | 4 | 245.05 | 245.43 | 245.52 | 247.08 | 245.48 / 246.06 | +0.24% |

Across the 40 essay streams per build, A accepted 6,231 of 9,838
proposals and B accepted 6,210 of 9,863. Each stream contributes
399 decode tokens minus its accepted proposals to the slot step count.
Summed server decode time rose from 289.757 to 290.547 slot-seconds.
The 21 extra steps account for 0.625 s at A's rate. Time per step
also rose slightly, from 29.783 to 29.800 ms. These durations include
tails outside the common window. In the slower second pair B accepted
41 fewer proposals; the timestamped prompts differ between legs.
Additional tables reversed the earlier loss, taking 1,939 steps
versus 1,946 with nearly equal time per step.

**Leave the omission out of integration.** The earlier native gain
did not produce a repeatable improvement on changing essays. Essay
ranges were 216.33–224.41 and 213.37–225.51 tok/s. Mean first text
took 207.79 and 206.78 ms. Neither build reached 230 tok/s.

---

[Previous: Expert bandwidth and predictor state costs](expert-traffic.md) · [All chapters](../concurrency.md) · [Next: Proposal reuse, reranking and paired recurrence](proposal-reuse.md)
