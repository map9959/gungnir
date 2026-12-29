# Verification waits and recurrent state reservations

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## CPU waiting during verification

The [last changing-prompt HTTP comparison](../../history/34-43-serving/phase43.md#gung-562-width-16-expert-locality)
averaged 220.33 tok/s. At unchanged acceptance, 230 tok/s requires
4.2% less time per cycle. Since the CPU and GPU share a power budget,
test whether blocking host waits free enough power to reduce that time.

Use `ec14d85`, gfx1151, ROCm Clang 22 Release. Restrict
[`verify_width`](../../../bench/verify_width.cpp) to eight rows and extend
its cycle limit to 220 in a temporary build. Four slots, one proposal
each, fixed printing press prompts, 1,024 context, FP16 KV. Call
`hipSetDeviceFlags(hipDeviceScheduleBlockingSync)` before creating
the engine in B. `hipGetDeviceFlags` returned 1 in A and 4 in B.
Run 24 cycles per repetition first, then 196 in ABBA order under
the benchmark lock. Compare IDs and commit counts across builds.

| Leg | User CPU s | System CPU s | Warm ms/cycle, reps 1 / 2 | Warm tok/s, reps 1 / 2 |
|---|---:|---:|---:|---:|
| A1 | 22.63 | 16.84 | 29.540 / 29.507 | 227.12 / 227.38 |
| B1 | 4.24 | 17.38 | 30.358 / 30.367 | 221.00 / 220.94 |
| B2 | 4.23 | 17.43 | 30.443 / 30.391 | 220.39 / 220.76 |
| A2 | 23.05 | 16.32 | 29.549 / 29.513 | 227.05 / 227.33 |

**Reject blocking waits.** User CPU time over the whole process
fell, but mean warm latency rose from 29.53 to 30.39 ms/cycle.
All legs committed the same 1,315 tokens per repetition. The native
probe measures synchronous verification; the goal remains a mean
of 230 tok/s over the standard changing HTTP essay windows.

## Can an eight-row verifier skip expert work on uncertain proposals?

In the width-eight native probe, profile three repetitions of 12
cycles with the baseline waiting policy. Kernel trace and `FETCH_SIZE`
agreed on 41,764 dispatch IDs, names and grids. Exclude the four-row
predictor and prefill. Per cycle:

| Projection | Device ms | Raw MB |
|---|---:|---:|
| Q4_K gate/up | 4.084 | 334.9 |
| Q5_K gate/up | 2.860 | 283.2 |
| Q6_K down | 2.315 | 241.8 |
| Q5_K down | 1.692 | 137.2 |

The [earlier pruning experiment](../../history/24-26-accuracy/phase24-506.md) found a seven-row
pass slower than eight. Consider retaining all dense work and masking
only routed assignments belonging to discarded proposals. Price each
removed row at one eighth of the 10.95 ms above (1.37 ms), or 1.90 ms
using the higher [solo table cost](../../history/34-43-serving/phase43.md#profile-a-sustained-wide-request).
Both estimates ignore the cost of changing the routing and commit logic.
Shared experts may still need to be read for retained rows.

Replay the four 400-position lighthouse captures. Advance each slot
by one plus a hit only when its proposal's lead over the best other
chunk winner reaches the threshold. Stop at the first cursor ≥399.
Normalize the 1,545-commit, 236-cycle control to 220.33 tok/s
(29.71 ms/cycle). Use this cost per cycle less the per-row saving.

| Minimum lead | Cycles | Commits | Removed | ms needed per removal for 230 | Modeled tok/s at 1.37 / 1.90 ms |
|---|---:|---:|---:|---:|---:|
| 0.5 | 242 | 1,557 | 104 | 4.05 | 220.91 / 222.65 |
| 1 | 248 | 1,563 | 207 | 2.77 | 220.60 / 224.07 |
| 1.5 | 250 | 1,562 | 282 | 2.26 | 221.82 / 226.63 |
| 2 | 258 | 1,565 | 382 | 2.25 | 219.11 / 225.50 |
| 3 | 271 | 1,571 | 537 | 2.28 | 214.72 / 223.41 |

The best estimate at the measured average row cost gains under 1%.
Keep all four proposals. Reconsider if a discarded row also avoids
enough dense traffic or a better signal predicts more misses.

## Cache policy for streamed gate/up

With 618 MB of raw fetches and 6.94 ms per width-eight cycle, test
non-temporal reads of Q4_K and Q5_K headers and paired Q4_K payload
words. Leave activations and the Q5_K plane words cached. In the
two adjacent gate/up kernels, gfx1151 disassembly confirmed `slc dlc`
on 72 global loads. The candidate passed 43/43 CTests and the
300-token oracle with zero top-k KL and maximum error.

Repeat the native probe above against `0325986` with the default
host waits in both builds. All IDs and counts matched, including
1,315 committed tokens per 196-cycle repetition.

| Leg | Warm ms/cycle, reps 1 / 2 | Warm tok/s, reps 1 / 2 |
|---|---:|---:|
| A1 | 29.501 / 29.547 | 227.42 / 227.07 |
| B1 | 30.496 / 30.497 | 220.00 / 220.00 |
| B2 | 30.509 / 30.510 | 219.91 / 219.91 |
| A2 | 29.553 / 29.524 | 227.02 / 227.25 |

**Reject the hints.** Warm median latency rose from 29.535 to
30.503 ms/cycle. Both pairs regressed, so skip HTTP qualification.

## Supply Q5_K activation sums from the joined router

The width-eight Q5_K gate/up projection took 178.76 µs per layer
(112 VGPRs, no scratch). Its single-row loop loads the same Q8
words and scale and recomputes their integer sum four times per
wave. The [Q4_K test](../../history/24-26-accuracy/phase25-519.md) paid for an extra launch.
Here eight extra blocks in the 25.16 µs joined router wrote the
two words, sum and scale into unused gate storage. Each consumer
could then use one vector load in place of three loads and two dots.

Compare with `2819403` using the same native four-slot probe.
The trial passed 43/43 CTests including exact routed comparisons
and 300 oracle tokens with zero top-k KL and maximum error.
All IDs and counts matched, with 1,315 commits per 196 cycles.
Warm repetitions had no major faults or storage reads.

| Leg | Warm ms/cycle, reps 1 / 2 | Warm tok/s, reps 1 / 2 |
|---|---:|---:|
| A1 | 29.539 / 29.536 | 227.13 / 227.15 |
| B1 | 29.555 / 29.566 | 227.01 / 226.93 |
| B2 | 29.544 / 29.540 | 227.09 / 227.13 |
| A2 | 29.516 / 29.549 | 227.30 / 227.06 |

**Reject the extra packing.** Warm median latency rose from
29.538 to 29.549 ms/cycle (+0.04%). Neither pair improved on
average, so skip the changing-prompt HTTP comparison.

## Reserve only the current span in the GDN ring

The 1,080 multi-span recurrence dispatches in the width-eight trace
averaged 50.55 µs and 4.577 raw MB each (56 VGPRs, 16,512 bytes LDS).
Replaying the 196-cycle commitment counts from A1 predicts 237
state writes at five pending rows. With two rows per slot, reserving
only those two entries in the eight-row ring predicts 174 writes
but 3,522 instead of 2,756 replayed rows. The saved 20.22 MB per
cycle could recover about 0.09 ms at 220 GB/s before extra replay.
Keep solo overflow handling unchanged. Test mixed widths and the
transition to ordinary decoding against the snapshot reference.

The trial on `73fea66` passed 43/43 CTests, the 300-token oracle
with zero top-k KL and maximum error, and the scheduler checks for
cancellation, stalled readers and reuse. Nine cycles of heterogeneous
spans checked every deferred count before a transition to AR. The
native comparison used `f692274` as control; the intervening stop
trimming applies only to DFlash2. Both arms committed 1,315 tokens
per 196 cycles with identical IDs and per-slot counts.

| Leg | Warm ms/cycle, reps 1 / 2 | Warm tok/s, reps 1 / 2 |
|---|---:|---:|
| A1 | 29.557 / 29.555 | 226.99 / 227.01 |
| B1 | 29.442 / 29.470 | 227.88 / 227.66 |
| B2 | 29.441 / 29.438 | 227.88 / 227.91 |
| A2 | 29.560 / 29.534 | 226.97 / 227.17 |

Warm median latency fell 29.556→29.442 ms (−0.39%). Compare over
HTTP against `73fea66` using the [changing essay and fixed groups](../../history/34-43-serving/phase42.md#automatic-width-for-predictable-streams).
Exclude an incomplete run: a scratch client aborted when opening
a missing prompt file. Restart all four legs using the repository
client and four checked `--prompt-file` groups. Each server used
23.91 GiB with four predictors and 16 verification rows.

| Mean overlap tok/s | Windows per build | A1 | B1 | B2 | A2 | A / B |
|---|---:|---:|---:|---:|---:|---:|
| Changing essays | 10 | 219.08 | 221.07 | 220.49 | 220.14 | 219.61 / 220.78 |
| Tables | 4 | 283.20 | 282.59 | 279.75 | 281.53 | 282.37 / 281.17 |
| Code | 4 | 219.32 | 220.23 | 220.40 | 217.87 | 218.60 / 220.31 |
| Additional tables | 4 | 308.75 | 306.78 | 307.49 | 307.37 | 308.06 / 307.13 |
| Additional code | 4 | 240.43 | 241.75 | 244.14 | 245.66 | 243.04 / 242.95 |

Use the arithmetic mean of timed windows, separate from the client's
per-leg median. All 208 timed streams finished 400 tokens without
errors or cancellations. The fixed groups repeated the same content
event counts per prompt. Essay windows had 400 events per stream;
mean first text took 213.26 / 214.38 ms.

Mean essay results by client index over ten windows per build:

| Client | Decode tok/s A / B | First text ms A / B |
|---|---:|---:|
| 1 | 54.35 / 55.00 | 255.55 / 256.89 |
| 2 | 54.46 / 54.58 | 170.91 / 171.73 |
| 3 | 55.11 / 55.84 | 238.80 / 239.93 |
| 4 | 54.90 / 54.94 | 187.78 / 188.98 |

Individual streams ranged from 51.44 to 56.91 tok/s in A and
52.63 to 57.62 in B. Each uses its own decode interval. The
aggregate uses only the interval common to all four streams.

**Keep the span reservation.** Both essay pairs improved (+0.53%
overall), consistent with the fixed native timing. The two table
groups lost 0.43% and 0.30%. Essay ranges overlap (217.24–222.16
vs 216.01–226.59 tok/s); even the fastest window missed 230.

### Integrated span reservation (`bef330f`)

Check the merged engine after the [dense verification overlap](../comparison/draft-network.md#dense-verification-overlap-0738177).
All 156 source, test, benchmark and build configuration files matched
the commit. All 43 CTests, both prefix replays and the six paired
prefill bounds passed. The 716 frozen tokens matched with zero top-k
KL and maximum error. All 73 logit rows were finite and exact, and
all 1,168 continuation IDs matched. Eager and deferred MTP handoffs
at 2,051, 2,052, 2,053 and 4,096 prompt rows reproduced the same
64 outputs, pass counts and proposal counts after three draft blocks.

The four-slot scheduler passed stalled-reader, cancellation and
reuse checks. In three 196-cycle repetitions at width eight, all
output IDs and all 784 per-slot commit counts per repetition matched
the isolated A1 control. Each repetition committed 1,315 tokens.
Including the seed, the four streams had 336, 325, 329 and 329
tokens, consistent with the individual commit counts. The single
fixed HTTP smoke window checks serving only.

Repeat the changing essay and fixed HTTP groups with `0738177`
as A and `bef330f` as B. The four-slot greedy, swapped-history and
mixed MTP checks passed, including seven rejected spans with zero
maximum AR KL. All four servers used 23.91 GiB, four predictors and
16 verification rows. All 208 timed streams completed 400 tokens
without errors or cancellation. The fixed prompts and their event
counts matched across legs. Each essay stream delivered 400 events.

| Mean overlap tok/s | Windows per build | A1 | B1 | B2 | A2 | A / B |
|---|---:|---:|---:|---:|---:|---:|
| Changing essays | 10 | 221.61 | 220.50 | 221.79 | 219.40 | 220.51 / 221.15 |
| Tables | 4 | 279.51 | 280.33 | 280.81 | 280.86 | 280.19 / 280.57 |
| Code | 4 | 217.38 | 218.48 | 219.88 | 218.81 | 218.10 / 219.18 |
| Additional tables | 4 | 305.33 | 308.50 | 306.26 | 307.40 | 306.37 / 307.38 |
| Additional code | 4 | 240.32 | 244.28 | 242.29 | 241.79 | 241.06 / 243.28 |

Essay throughput averaged 0.29% higher, down 0.50% in the first
pair and up 1.09% in the second. Ranges overlapped at 217.04–222.95
and 216.91–225.56 tok/s. Both code groups improved twice. Neither
table group repeated the isolated regression in both pairs.

| Essay client | Decode tok/s A / B | First text ms A / B |
|---|---:|---:|
| 1 | 54.81 / 55.19 | 239.93 / 257.79 |
| 2 | 54.72 / 55.06 | 205.33 / 257.86 |
| 3 | 54.98 / 54.92 | 171.40 / 121.04 |
| 4 | 54.81 / 54.94 | 239.49 / 223.59 |

Individual essay rates ranged from 51.80 to 56.43 tok/s in A and
52.65 to 58.10 in B. Mean first text took 214.04 and 215.07 ms.
Across the 40 timed essay streams per build, A accepted 6,233 of
9,829 proposals and B accepted 6,248 of 9,796. Subtract accepted
proposals from 15,960 post-seed tokens to count per-stream decode
steps. Summed server decode time per step fell from 29.936 to
29.878 ms. That includes staggered admissions and tails outside
the common four-client interval. Changing prompts also vary in
yield; the small mean difference does not establish a repeatable
HTTP gain. At fixed yield, reaching 230 tok/s requires 3.85% less
time in the common interval.

---

[All chapters](../concurrency.md) · [Next: Expert bandwidth and predictor state costs](expert-traffic.md)
