# Four simultaneous essay streams (GUNG-562)

## CPU waiting during verification

The [last changing-prompt HTTP comparison](../history/34-43-serving/phase43.md#gung-562-width-16-expert-locality)
averaged 220.33 tok/s. At unchanged acceptance, 230 tok/s requires
4.2% less time per cycle. Since the CPU and GPU share a power budget,
test whether blocking host waits free enough power to reduce that time.

Use `ec14d85`, gfx1151, ROCm Clang 22 Release. Restrict
[`verify_width`](../../bench/verify_width.cpp) to eight rows and extend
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

The [earlier pruning experiment](../history/24-26-accuracy/phase24-506.md) found a seven-row
pass slower than eight. Consider retaining all dense work and masking
only routed assignments belonging to discarded proposals. Price each
removed row at one eighth of the 10.95 ms above (1.37 ms), or 1.90 ms
using the higher [solo table cost](../history/34-43-serving/phase43.md#profile-a-sustained-wide-request).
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
wave. The [Q4_K test](../history/24-26-accuracy/phase25-519.md) paid for an extra launch.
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
HTTP against `73fea66` using the [changing essay and fixed groups](../history/34-43-serving/phase42.md#automatic-width-for-predictable-streams).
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

Check the merged engine after the [dense verification overlap](comparison.md#dense-verification-overlap-0738177).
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

## Reduce three or four expert consumers together

The two 32-row routed down kernels took 4.01 ms per eight-row cycle
in the four-slot trace. A 2% reduction would save 0.08 ms per cycle.
For three and four consumers, apply the [gate/up reduction](../history/24-26-accuracy/phase25-519.md)
across consumers of a single output channel. Preserve the XOR tree
and store from lanes 0, 8, 16 and (only at four) 24 together. Keep
smaller fanouts and narrower stripes unchanged.

In both Q5_K and Q6_K, static global stores fell from ten to five,
`permlane16` from ten to five and `permlanex16` from ten to seven.
Neither build used scratch. The candidate passed 43/43 CTests and
300 oracle tokens with zero top-k KL and maximum error. Against
`187e2b8`, all 196-cycle repetitions matched IDs and per-slot counts
with 1,315 commits.

| Native ms/cycle | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Warm repetition 1 | 29.501 | 29.558 | 29.511 | 29.539 |
| Warm repetition 2 | 29.530 | 29.532 | 29.548 | 29.497 |

**Reject the combined reduction.** Warm median latency rose from
29.515 to 29.540 ms/cycle (+0.08%). Both paired means regressed.

## Dense input bandwidth at eight rows

In the same 36-cycle trace, the 30 GDN input projections took
3.762 ms per pass. Their 406.73 raw MB correspond to 806.34 MB
of logical weights (`30 × 12,352 × 64 × 34` bytes), about 214 GB/s.
Even at 230 GB/s that leaves 0.256 ms, compared with about 1.18 ms
needed per cycle at unchanged essay yield. This agrees with the
[earlier reader measurements](../history/22-23-fusion/phase22-476.md). Defer changes
that leave the dense payload unchanged.

### Could lossless code compression remove enough reads?

Price a compact representation that preserves every quantized code,
scale and minimum. Sample 64 consecutive groups of 256 codes from
each quarter of each trunk matrix (MT19937 seed 43802), including
410 dense Q8_0 and 120 routed matrices. The optimized and sanitized
C++ scans agreed on 34,734,080 codes. Weight the results by matrix
size and, for routed weights, the [mean groups per layer](../history/19-21-projections/phase21-461.md#route-census)
divided by 256. This assumes sampled experts represent active ones
and counts repeated groups as fresh reads.

Keep the low `b−2` bits of each `b`-bit code. A bitmap marks codes
outside the middle quarter of the range; only these require the two
high bits. Compare the size in whole bytes with the original, taking
the smaller for each 256-code group. Also round that representation
up to a 16-byte boundary before comparing. Ignore offsets, mode flags
and decoding cost. For context, estimate a zero-order coder with the
empirical symbol entropy of each matrix and no overhead.

| Projection | Logical MB/cycle | Entropy bits/code | Exceptions | MB saved at entropy | MB saved bitmap / aligned |
|---|---:|---:|---:|---:|---:|
| Dense Q8_0 | 1,856.4 | 7.494 | 45.6% | 110.43 | 23.205 / 2.430 |
| Q4_K gate/up | 1,009.3 | 3.860 | 60.2% | 31.49 | 0.006 / 0 |
| Q5_K gate/up | 755.5 | 4.861 | 61.3% | 19.12 | 0.006 / 0 |
| Q5_K down | 423.8 | 4.862 | 61.4% | 10.60 | 0.002 / 0 |
| Q6_K down | 680.8 | 5.786 | 59.7% | 22.20 | 0.036 / 0 |

At 220 GB/s, 193.84 MB at empirical entropy corresponds to 0.881 ms.
The bitmap saves an estimated 0.106 ms, falling to 0.011 ms with
alignment. The [changing essay gap](#combined-four-slot-http-check-at-746376c)
was 1.23 ms per step. These estimates exclude possible correlations
between symbols and are not measured GPU savings. Skip implementing
this bitmap format: the common routed groups almost always need
the original payload even before charging for unpacking.

## Rescore compact MTP candidates at width eight

The four-row Q4_0 draft head took 0.351 ms/cycle in the 36-cycle
profile. Rescoring the 515 chunk winners per slot with the original
Q6_K weights would read another 3.46 MB per cycle, about 16 µs at
220 GB/s before gather and reduction overhead. Measure the effect
on proposal accuracy first.

Use a diagnostic build of `06865b9` with the [fixed timestamp
prefixes](../history/24-26-accuracy/phase24-506.md#mixed-tail-and-width-costs). Ask for a
300-word printing press essay or a 500-word essay on the construction
and history of coastal lighthouses. Verify four two-row spans and
commit only the anchor, even on a hit. At every position score all
248,320 IDs with Q6_K on the same MTP activation. Compare the best
of the 515 Q4_0 chunk winners, the entire compact set (65,536 IDs
and 276 controls) and the full vocabulary, all ranked by Q6_K.
Only Q4_0 proposals went to verification. Break ties by smaller ID.

43/43 CTests and 300 oracle tokens passed with zero top-k KL and
maximum error. Each essay had 400 positions per slot. All adjacent
anchors and reachable bonus IDs matched. Advance each cursor by
one plus a hit. For the first 230 cycles this reproduced **all
1,840 per-slot counts** from ordinary generation over both essays.
Every common greedy prefix matched, including 1,541 and 1,488
commits respectively. For each policy stop the replay at the first
cursor reaching 399. Count hits and substitutions over all 1,600
positions per essay, before advancing.

| Essay | Draft ranking | Hits | Recovered / displaced | Commits / cycles | Commits per cycle |
|---|---|---:|---:|---:|---:|
| Printing press | Q4_0 | 1,128 | — | 1,569 / 234 | 6.705 |
| | Q6_K chunk winners | 1,128 | 13 / 13 | 1,551 / 232 | 6.685 |
| | Q6_K compact | 1,128 | 14 / 14 | 1,553 / 232 | 6.694 |
| | Q6_K full | 1,154 | 42 / 16 | 1,561 / 230 | 6.787 |
| Lighthouse | Q4_0 | 1,003 | — | 1,579 / 243 | 6.498 |
| | Q6_K chunk winners | 1,005 | 11 / 9 | 1,571 / 242 | 6.492 |
| | Q6_K compact | 1,004 | 12 / 11 | 1,571 / 242 | 6.492 |
| | Q6_K full | 1,043 | 51 / 11 | 1,558 / 237 | 6.574 |

**Reject chunk rescoring.** Changing 48 and 58 proposals reduced
advancing yield by 0.30% and 0.10% even before charging for the
extra work. Full Q6_K recovered 28/53 and 39/73 targets outside
the compact set. Only five and four of those recoveries had appeared
earlier in the same generated stream. Replacing the compact head
with full Q6_K adds about 1.55 ms of weight reads at 220 GB/s.
Even granting perfect recovery of all 73 excluded lighthouse IDs
without displacing any hits gives 1,559 commits in 235 cycles.
That allows 28.84 ms/cycle for 230 tok/s, below the 29.44 ms
fixed printing press measurement. These are replay estimates;
no HTTP comparison was run.

## Joint MTP hidden normalization on identical histories

The [earlier trial](../history/09-10-baselines/phase9-norm.md) diverged on the printing press
essay at token 154. Recheck the predictor on `bef330f` at fixed
verification width eight. Replace the four independent hidden RMS
reductions of 2,048 values with one over 8,192 for both BF16 prompt
setup and Q8 proposals. Keep embedding normalization, the compact
Q4_0 draft head and all target operations unchanged.

The diagnostic passed 43/43 CTests and 300 oracle tokens with
zero top-k KL and maximum error. Both essays reproduced all four
401-token histories from the [compact head replay](#rescore-compact-mtp-candidates-at-width-eight).
All anchors, target IDs and reachable bonus IDs agreed. The replay
matched all 3,680 per-slot commit counts from 230 ordinary cycles
per essay and arm. The intervening router packing and GDN span
reservation changes are included in the joint build; compare
proposal counts on the matched histories only.

| Essay | Changed out of 1,600 | Hits recovered / displaced | Commits in 230 cycles, separate / joint | Replay commits per cycle, separate / joint |
|---|---:|---:|---:|---:|
| Printing press | 152 | 25 / 52 | 1,541 / 1,537 | 6.705 / 6.688 |
| Lighthouse | 170 | 37 / 46 | 1,488 / 1,471 | 6.498 / 6.417 |

**Keep separate normalization.** Advancing until the first cursor
reached 399 gave 1,545 commits in 231 cycles and 1,553 in 242 with
joint RMS. Yield fell 0.25% and 1.24% even before accounting for
the repeated hidden reads. Skip HTTP timing.

## Cost of predictor catch-up and state commit

Join the 36-cycle width-eight trace and `FETCH_SIZE` by dispatch
ID, name and grid. All 41,764 dispatches matched. For each fused
commit, measure from the immediately preceding MTP input preparation
through the last KV store, then measure commit separately. Sum kernel
durations only. The preparation uses the verified anchor's hidden
state and the accepted proposal ID. Each hit adds two store launches.

| Work | Cycles | Dispatches/cycle | Mean µs | Raw MB |
|---|---:|---:|---:|---:|
| Catch up two slots | 12 | 11 | 99.58 | 8.39 |
| Catch up three slots | 9 | 13 | 118.36 | 11.34 |
| Catch up four slots | 15 | 15 | 137.54 | 14.30 |
| Commit GDN and PLE | 36 | 1 | 179.79 | 12.62 |

The packed fill averaged 120.09 µs, including 59.79 µs in the
embedding/hidden projection. Even eliminating both fill and commit
would save at most 0.30 ms of device work against the roughly
1.18 ms/cycle gap. The [earlier overlap test](../history/19-21-projections/phase21-470.md)
also regressed. Keep the current stream order.

Replay the 784 commit counts from the 196-cycle printing press
control with a two-row reservation per slot. Estimate state writes
at 30 × 2 MiB per flush. Charge 30 × 24,704 bytes per additional
pending row read (shared K, delta and 32 decay values). This gives
the following logical traffic, ignoring caching, repeated head reads
and extra recurrence arithmetic:

| Ring capacity | Flushes | State writes MB/cycle | Extra reads MB/cycle | Net saving at 220 GB/s |
|---|---:|---:|---:|---:|
| 8 | 174 | 55.85 | 0 | — |
| 12 | 113 | 36.27 | 5.65 | 0.063 ms |
| 16 | 84 | 26.96 | 11.42 | 0.079 ms |

At 16 entries, the recurrence would replay 6,542 pending rows
instead of 3,522 and double its ring staging in LDS. Keep eight.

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

Repeat the [four-stream HTTP comparison](#integrated-span-reservation-bef330f)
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

Repeat the [four-stream comparison](#integrated-span-reservation-bef330f)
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

## Reusing predictions after an MTP miss

The [earlier lighthouse replay](../history/24-26-accuracy/phase24-506.md#replay-with-changing-cycle-starts)
considered the target prediction made on a rejected draft row.
Check a second possibility on the [two fixed essay histories](#rescore-compact-mtp-candidates-at-width-eight):
the original draft might have been one token early. Both IDs are
already available without another predictor round. Keep them private
to the same slot and use them only on the next step after a miss.

The ordinary replay matched all 1,840 commit counts over the first
230 cycles per essay. Of 470 and 595 rejected drafts followed by
another position, the draft itself predicted the next ID 20 and
22 times. Only **three and two** would recover an ordinary MTP miss.
Always taking the rejected ID would displace 287 and 325 hits.

Give the replay perfect foresight when choosing between these IDs
and the current proposal. Advance each slot independently until
one reaches position 399. Separately, minimize the passes needed
to reach 399 in every slot by walking backward, allowing a one-
or two-token advance when any allowed ID is right. This second
calculation even allows a previous miss on an unvisited row.

| Available predictions | Printing press commits / cycles | Lighthouse commits / cycles | Minimum total slot calls, press / lighthouse |
|---|---:|---:|---:|
| Current | 1,569 / 234 | 1,579 / 243 | 955 / 983 |
| Also previous rejected draft | 1,571 / 234 | 1,581 / 243 | 953 / 981 |
| Also previous rejected row's target prediction | 1,572 / 232 | 1,567 / 239 | 941 / 968 |
| All three | 1,574 / 232 | 1,568 / 239 | 939 / 966 |

With both alternatives and free perfect selection, advancing yield
rose only 1.18% and 0.97%. Even the optimistic slot count fell
less than 1.8% on either essay. Optimized and sanitized C++ agreed.
Keep ordinary MTP. These fixed histories do not measure changing
HTTP throughput.

## Rerank MTP proposals with the previous target scores

The previous target row chose the current anchor. Test whether
its scores also help rank the next ID. In a diagnostic build of
`33e5569`, retain the eight highest-scoring winners from the 515
compact MTP chunks per slot. Recompute dense Q6_K target logits
on the [two fixed histories](#rescore-compact-mtp-candidates-at-width-eight)
after every verification. All 6,400 rows were finite and agreed
with the screened winners. Save only the preceding anchor row's
scores for the next step, using zero for the first step. Never
use the rejected row's scores on a corrected history.

43 CTests passed and 300 oracle tokens matched with zero top-k
KL and maximum error. The forced one-token walks reproduced all
3,200 original anchors, proposals, target and bonus IDs. Ordinary
generation matched both 230-cycle controls including 1,840 counts
and 3,029 commits. Exclude diagnostic timing.

Rank by `MTP score + α × previous target score`, breaking ties by
smaller ID. Count substitutions over all 1,600 positions per essay,
then advance each slot by one plus a hit until one reaches 399.
Select on printing press and test only the highest-yield alternative
on lighthouse. Optimized and sanitized C++ agreed.

| Essay | α | Changes | Hits gained / lost | Commits / cycles | Commits per cycle |
|---|---:|---:|---:|---:|---:|
| Printing press | 0 | 0 | 0 / 0 | 1,569 / 234 | 6.705 |
| | −0.05 | 27 | 2 / 12 | 1,569 / 235 | 6.677 |
| | +0.05 | 40 | 9 / 10 | 1,557 / 232 | 6.711 |
| | −0.10 | 65 | 10 / 25 | 1,561 / 234 | 6.671 |
| | +0.10 | 71 | 12 / 19 | 1,541 / 230 | 6.700 |
| | −0.20 | 128 | 17 / 50 | 1,562 / 236 | 6.619 |
| | +0.20 | 124 | 23 / 39 | 1,525 / 229 | 6.659 |
| Lighthouse | 0 | 0 | 0 / 0 | 1,579 / 243 | 6.498 |
| | +0.05 | 49 | 8 / 6 | 1,574 / 242 | 6.504 |

**Reject reranking.** At α = 0.05 yield rose 0.091% and 0.095%,
allowing only 27 and 28 µs of extra work at 29.44 ms/cycle.
The production screen retains compact survivor scores, so arbitrary
dense scores would require extra work. At a fixed 230 cycles the
same rule added three commits on printing press and none on
lighthouse. Continuing each slot separately to position 399 saved
one slot call per essay (955→954 and 983→982). Skip live timing.

## Convolve paired spans inside the GDN recurrence

The 36-cycle profile recorded 1,080 multi-span convolutions averaging
5.88 µs and 0.394 raw MB, followed by 1,080 recurrences at 50.55 µs
and 4.577 raw MB. When every span has two rows, `76878ea` stages
both rows from the raw projection and convolution history inside
the recurrence. The two value heads sharing a key each compute Q
and K, but only one writes K. Commit reads K and the verified
deltas. This removes 30 launches per cycle. Saving half the
convolution time would remove 0.088 ms per cycle.

The isolated candidate against `ee52fac` passed 43 CTests, the
300-token oracle with zero top-k KL and maximum error, 47 exact
sweep rows, both prefix replays, six multi-prefill bounds and the
scheduler checks. The operator test switches from heterogeneous
widths to pairs, poisons the capture buffer before the fused call,
varies accepted counts and then resumes ordinary decoding. All 12
native repetitions matched the 1,315 committed IDs and 784 counts.

| Native ms/cycle | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Warm repetition 1 | 29.4100 | 29.3195 | 29.3392 | 29.4527 |
| Warm repetition 2 | 29.4101 | 29.3262 | 29.3342 | 29.4051 |

Warm medians fell from 29.4101 to 29.3302 ms/cycle (−0.27%). The
paired means saved 87 and 92 µs. Only the first, excluded repetition
of A1 read from storage (62.06 MB, 30.2406 ms/cycle). No major
faults occurred. Repeat in reverse order after a full 196-cycle
warmup per build. Require zero timed reads and major faults, both
paired gains, then confirmation on changing essay streams.

### Paired GDN confirmation

After a full 196-cycle warmup per build, repeat in B/A/A/B order.
All 18 repetitions including warmup matched the reference IDs and
counts. None of the 12 timed repetitions incurred reads or major
faults. Mean time over repetitions one and two in each process was
29.3533 / 29.4619 / 29.4301 / 29.3891 ms per cycle, saving 109 and
41 µs. The native gain held in both orders.

The [four-stream HTTP comparison](#integrated-span-reservation-bef330f)
completed all 208 timed streams. Essays returned 400 events each;
fixed prompt event counts matched. Both builds allocated 23.91 GiB.

| Mean overlap tok/s | Windows per build | A1 | B1 | B2 | A2 | A / B | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Changing essays | 10 | 220.66 | 220.40 | 221.29 | 221.17 | 220.91 / 220.84 | −0.03% |
| Tables | 4 | 281.44 | 282.87 | 283.75 | 282.33 | 281.88 / 283.31 | +0.51% |
| Code | 4 | 218.47 | 220.47 | 220.49 | 220.29 | 219.38 / 220.48 | +0.50% |
| Additional tables | 4 | 308.21 | 310.09 | 307.22 | 307.03 | 307.62 / 308.66 | +0.34% |
| Additional code | 4 | 240.99 | 244.49 | 247.02 | 244.12 | 242.55 / 245.75 | +1.32% |

Essay ranges were 216.62–225.00 and 216.93–226.04 tok/s; mean
first text took 207.27 and 207.74 ms. A accepted 6,237 of 9,841
proposals and B accepted 6,220 of 9,852. Summed decode time including
tails rose from 289.237 to 289.998 slot-seconds. The extra 17 slot
steps account for 0.506 s at A's rate. Time per step also rose,
29.748→29.774 ms. Additional code used 88 fewer steps but took
1.14% longer per step. The timing gains on that group cannot all
be attributed to faster recurrence.

**Keep `76878ea` isolated.** The changing essay comparison split
by pair and the mean stayed below 230 tok/s. All four fixed groups
improved in both pairs, so retain the branch for a future combined
test if the surrounding kernels change.

## Transfer a proposal row to a sibling without another MTP round

The [earlier row transfer](../history/22-23-fusion/phase23-494.md) paid for a second
predictor traversal. In the 36-cycle trace the first round occupied
971.5 µs in 29 dispatches per cycle, including 351.2 µs for the
compact head and 249.6 µs for routed gate/up and down. All 41,764
dispatches matched the counter run. Instead of computing another
round, try moving a weak proposal's row to another slot's second
choice at the same position. Keep all four anchors and eight total
rows. Assume free, independent branch state for this estimate.

On the [captured top eight chunk winners](#rerank-mtp-proposals-with-the-previous-target-scores),
apply softmax to the eight MTP scores per slot. Move one row when
the recipient's second probability exceeds the donor's first by
more than a margin. Choose the largest difference, allow one or two
disjoint transfers and advance to new cycle starts. Test temperatures
0.5, 1 and 1.5 and margins 0, 0.05 and 0.1 on printing press. Only
test the best advancing yield on lighthouse. Optimization and ASan/UBSan
agreed, including all 1,840 control counts.

| Essay | Transfers | Hits recovered / displaced | Control commits / cycles | Trial commits / cycles |
|---|---:|---:|---:|---:|
| Printing press | 9 | 2 / 2 | 1,569 / 234 | 1,564 / 233 |
| Lighthouse | 5 | 1 / 1 | 1,579 / 243 | 1,579 / 243 |

**Reject sibling transfers.** Temperature 1.5 and margin 0.1
increased yield by 0.11% on printing press and left lighthouse
unchanged even before charging for selection, separate causal
attention and recurrent state. No second disjoint transfer fired
on any printing press replay.

## Adjust MTP scores from previous prediction errors

The [correction dictionary](../history/22-23-fusion/phase23-494.md#proposal-replay) replaced
an entire prediction after a miss. Instead, estimate a score adjustment
per token from its earlier errors in the same request. Reuse the
[eight compact chunk winners](#rerank-mtp-proposals-with-the-previous-target-scores)
without another head traversal. For each previously visited start,
compute probabilities `p` by softmax over those eight scores. For
each candidate accumulate `E += hit − p` and `V += p × (1 − p)`,
where `hit` compares that candidate with the verified next ID.
Apply `strength × E / (prior + V)` to subsequent scores. Only update
after choosing the proposal. Skip any positions passed over by a hit.

The two 400-position captures reproduced all 1,840 ordinary commit
counts. Search strengths 0.25, 0.5, 1 and 2, temperatures 0.5, 1
and 1.5 and priors 0.5 and 2 on printing press. Maximize commits
per cycle until the first stream reaches position 399. Test only
the best combination (all three values 0.5) on lighthouse. The
optimized and ASan/UBSan replays agreed.

| Essay | Commits / cycles, control → trial | Yield change | Commits in 230 cycles | Steps to finish all slots |
|---|---|---:|---:|---:|
| Printing press | 1,569 / 234 → 1,565 / 233 | +0.173% | 1,541 → 1,545 | 955 → 954 |
| Lighthouse | 1,579 / 243 → 1,573 / 242 | +0.032% | 1,488 → 1,489 | 983 → 982 |

**Reject the adjustment.** It saves one slot step on each essay.
The held-out yield would cover only 9 µs of additional work per
29.44 ms cycle, before collecting the top eight, looking up errors
and updating the per-request history. No GPU timing was run.

## Scan a larger draft vocabulary at four slots

In the [fixed essay captures](#rescore-compact-mtp-candidates-at-width-eight),
119 of the 132 targets outside the compact vocabulary fell in
`[65536, 98304)`. Full Q6_K recovered 65 of those 119. At `d56ef1a`,
use the existing mixed-bit bank to scan 98,304 IDs on four dense
two-row spans. Rescore 192 candidates and all 276 controls per slot
using Q6_K. This changes draft selection. The target continues to
verify against the entire vocabulary.

Compare against `e99f041` in A/B/B/A order at 1,024 context. Both
passed 43 CTests, the 300-token oracle with zero top-k KL and maximum
error, 47 exact sweeps and 104 prefill seeds. The new GPU test checks
slot independence, both cutoffs, ties, control IDs, scratch guards
and all gathered scores against dense Q6_K. Swapped histories, mixed
MTP slots, cancellation and reuse passed.

Run 220 eight-row cycles per repetition with fixed prefixes. Exclude
the first repetition of each process. Each timed repetition matched
the frozen greedy prefixes and repeated its build's commit counts.
Warmups incurred storage reads. All 16 timed repetitions had zero
reads and major faults.

| Fixed essay | A1 | B1 | B2 | A2 | Mean tok/s A / B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Printing press | 225.33 | 226.40 | 227.27 | 224.98 | 225.16 / 226.84 | +0.75% |
| Lighthouse | 216.21 | 219.75 | 220.12 | 216.57 | 216.39 / 219.94 | +1.64% |

Estimate prefix winners using the full Q6_K winner if covered and
the compact Q6_K winner otherwise. Advance each history independently.
Optimized and sanitized replays agreed on all 1,840 control counts
and on the analysis of both 880-decision candidate runs.

| Essay | Commits A / estimate / B | New range hits at B starts | Cycle ms A / B |
|---|---:|---:|---:|
| Printing press | 1,471 / 1,486 / 1,485 | 16 / 30 | 29.697 / 29.757 |
| Lighthouse | 1,423 / 1,444 / 1,447 | 23 / 34 | 29.892 / 29.906 |

At the candidate's starting positions, the new head gained 23 hits
and lost 15 against the compact head on printing press. It gained
34 and lost five on lighthouse. Those differences do not directly
predict total commits because each hit changes the next start.
More commits per cycle covered the additional 61 and 13 µs per
cycle respectively. The two fixed essays averaged 220.77→223.39
tok/s (+1.18%).

### Changing HTTP essays with the larger vocabulary

Compare `e99f041` (A) and `d56ef1a` (B) with four slots and 1,024
context. Both servers allocated 23.91 GiB. After three essay warmups
per leg, all 208 timed streams completed 400 tokens without errors
or cancellations. Every essay delivered 400 events. Event counts
for the fixed requests matched across builds. Average the individual
four-stream overlap rates, giving each window equal weight.

| Mean tok/s | Windows per build | A1 | B1 | B2 | A2 | A / B | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Changing essays | 10 | 220.90 | 222.63 | 221.75 | 220.43 | 220.67 / 222.19 | +0.69% |
| Tables | 4 | 281.49 | 278.35 | 280.58 | 281.83 | 281.66 / 279.46 | −0.78% |
| Code | 4 | 217.72 | 223.92 | 224.88 | 218.97 | 218.34 / 224.40 | +2.77% |
| Additional tables | 4 | 307.59 | 307.12 | 309.27 | 308.78 | 308.19 / 308.19 | +0.002% |
| Additional code | 4 | 243.55 | 248.91 | 246.88 | 245.00 | 244.27 / 247.89 | +1.48% |

Essay windows ranged from 217.14 to 225.98 tok/s on A (median
219.88) and 215.87 to 227.62 on B (median 223.30). Mean time to the
first event fell from 211.0 to 206.9 ms. Across 40 timed essay
streams per build, A accepted 6,265 of 9,843 proposals and B accepted
6,292 of 9,761. Summed decode time including tails fell from 290.252
to 288.657 slot-seconds. There were 9,695 versus 9,668 slot steps
at 29.938 versus 29.857 ms each. Only one of the 27 steps saved
came from the second pair. Timestamps vary between essay requests.

The first table group lost nine accepted proposals in each pair.
Across both pairs, prompts of length 63, 66, 70 and 78 lost eight,
four and seven hits and gained one, respectively. All reached 16
rows. Time per step fell slightly (41.766→41.730 ms); the extra
18 steps explain the loss. The two code groups saved 85 and 129
steps. These are concurrent controls; the single-request table and
code comparisons use a different draft path.

Carry the wider vocabulary forward for integrated testing. The
essay gain repeated in both pairs, though the mean remains 7.81
tok/s below the goal. At unchanged output per step, reaching 230
would require about 1.01 ms less per 29.86 ms step.

### Combined four-slot HTTP check at `746376c`

Compare `e905d06` (A) against `746376c` (B) in A/B/B/A order.
Both include wider forecasts and full-vocabulary fallback for solo
requests. B also uses the 98,304-ID draft scan at four slots.
Keep the same changing essay windows, structured groups and warmups.
All 208 timed streams completed 400 tokens without cancellation or
error. Every essay produced 400 events and fixed request event counts
matched across legs. Each server allocated 23.91 GiB.

| Mean overlap tok/s | A1 | B1 | B2 | A2 | A / B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Changing essays | 219.15 | 221.04 | 220.12 | 220.84 | 220.00 / 220.58 | +0.26% |
| Tables | 280.86 | 281.33 | 280.20 | 283.47 | 282.16 / 280.77 | −0.50% |
| Code | 217.39 | 223.79 | 224.83 | 219.53 | 218.46 / 224.31 | +2.68% |
| Additional tables | 308.60 | 308.80 | 309.73 | 308.86 | 308.73 / 309.26 | +0.17% |
| Additional code | 242.16 | 245.55 | 247.80 | 243.51 | 242.84 / 246.67 | +1.58% |

Each build contributed ten essay windows and four per fixed group.
Essay windows ranged from 217.03 to 225.48 on A and 217.40 to
223.90 on B. Per-stream rates ranged from 52.30 to 57.89 and 52.82
to 57.57 tok/s. First event times averaged 207.91 and 207.93 ms.
The four clients on B averaged 54.50, 55.07, 54.67 and 55.56 tok/s.

Including tails, accepted proposals rose from 6,216/9,853 to
6,281/9,835 across 40 timed essay streams per build. The 65 fewer
slot steps saved an estimated 1.95 slot-seconds at A's rate, but
mean time per step rose from 29.928 to 30.028 ms, costing 0.97
slot-seconds. The first pair saved 57 steps and the second only
eight. The first table group lost 12 and 16 acceptances; both
code groups gained in both pairs.

The essay pairs split. The 220.58 tok/s mean leaves 9.42 tok/s
to reach 230, equivalent to about 1.23 ms per step at unchanged
yield. Keep the broader four-slot scan isolated pending stronger
evidence. The [matched natural answers](comparison.md#non-streaming-completion-at-746376c)
exercise the solo path.

## Select a common width from the four current proposals

The [earlier confidence tests](../history/19-21-projections/phase21-470.md) allowed many different
span layouts. Here keep four equal spans, either two or three rows
each. If routing and screening bring twelve rows below 37 ms, test
whether the **current** four first probabilities are enough to select
the extra round. A second threshold on the sum of the four two-step
probability products can still cancel a wider verification after
paying for the second round. The measured four-slot draft graph
took 0.972 ms. At 36 ms, twelve rows have to recover roughly 1.5
additional tokens per pass. Compare to eight rows at 29.44 ms.

Use the [historical three-round lighthouse log](../history/22-23-fusion/phase23-494.md)
as a preliminary screen. Check all 2,831 first, 2,829 second and
2,828 third proposals against the accepted prefixes and next anchors.
Remove the four incomplete cycles. Select thresholds in increments
of 0.25 on the first three groups (526 cycles); apply them unchanged
to the last group (178 cycles). Count commits at the original starts.
Pay 0.972 ms for a discarded second round and ignore the cost of
collecting scores, synchronization and graph capture. Optimized and
sanitized C++ replays agreed.

| Assumed twelve-row ms | First sum / product sum | Last group second rounds / wide passes | Extra hits | Estimated rate change, first three / last |
|---|---:|---:|---:|---:|
| 35 | 3 / 2 | 118 / 108 | 176 | +2.96% / +3.17% |
| 36 | 3.25 / 2.25 | 78 / 67 | 121 | +1.54% / +1.70% |
| 37 | 3.5 / 2.75 | 46 / 28 | 58 | +0.62% / +0.61% |
| 38 | 3.5 / 2.75 | 46 / 28 | 58 | +0.15% / +0.09% |

At 36 ms, using only the first threshold gives +1.26% / +1.24%;
always widening loses 1.37% / 1.22%. At the earlier 39.8 ms cost
the best rule never widens. For sixteen rows at an assumed 42 ms,
thresholds 3.5 / 3 yield +0.56% / +1.38%, broadening only 15 passes
in the last group. These are estimates on fixed starts. Check the
rules on advancing histories before any scheduler change. Use a
separate diagnostic build to record three proposals and probabilities
at every anchor. Require the ordinary one-proposal replay to match
the fixed controls, then check the effect of the changed starts on
both essays and price the extra rounds with measured width costs.

### Measured width costs and advancing replay

Capture all three proposals, their probabilities and the verified
prefix at each of 400 positions in four slots per essay. Commit
only one token per slot in the diagnostic. All 3,200 anchors, first
choices, first target IDs and second target IDs matched the earlier
captures. The ordinary eight-row run reproduced all 1,840 control
counts. Printing press matched through proposals one, two and three
at 1,128, 666 and 382 starts respectively. Lighthouse matched at
1,003, 548 and 282.

Measure `d37eb89` without instrumentation for 96 cycles at each
width. Discard a full first repetition and average the next two.
Both timed repetitions reproduced the same counts and frozen greedy
prefixes with zero reads and major faults.

| Essay | Rows | Commits | ms/cycle | Mean tok/s | Replay commits |
|---|---:|---:|---:|---:|---:|
| Printing press | 8 | 650 | 29.176 | 232.07 | 650 |
| Printing press | 12 | 801 | 38.995 | 213.97 | 802 |
| Printing press | 16 | 870 | 42.139 | 215.08 | 878 |
| Lighthouse | 8 | 630 | 28.881 | 227.23 | 630 |
| Lighthouse | 12 | 725 | 39.030 | 193.51 | 732 |
| Lighthouse | 16 | 769 | 41.399 | 193.49 | 767 |

Replay advances each slot by its own predicted count. At the actual
starts instead, twelve-row counts differed on 11/384 and 10/384
decisions; sixteen-row counts differed on 22/384 and 15/384.
Eight-row counts matched throughout. A real wider span can retain
MTP keys from speculative hidden states where the one-token capture
uses verified states. Treat changing-width estimates as approximate
even though all greedy IDs match.

Apply the previous thresholds unchanged until any slot reaches
position 399. Charge 0.972 ms for a discarded second round. Both
optimized and sanitized runs agreed. The 3.25 / 2.25 rule widened
99 of 207 cycles on printing press and 75 of 221 on lighthouse.
Break-even costs were 36.60 and 35.40 ms. At the measured costs
the modeled changes were −3.38% and −3.80%. The stricter 3.5 / 2.75
rule also lost on both (−0.98% and −1.92%). Sixteen rows at 3.5 / 3
gave +1.28% and −0.52%. These estimates omit the cost of collecting
confidence and selecting the graph. Keep the existing automatic
policy. Check whether faster routing and screening can bring
twelve-row costs below both break-even points.

### Cost of routing and screening at four slots

Repeat the 96-cycle measurements on the same histories for
[streamed expert routing and exact screening](proposals.md#stream-routed-projections-at-twelve-rows)
separately. All IDs and counts matched `d37eb89` at each width.
Exclude repetition zero. The 24 timed repetitions had zero reads
and major faults. Use these costs for replay only; the builds ran
separately from the control.

| Build | Essay | 8 rows ms | 12 rows ms | 16 rows ms | Estimated change at 3.25 / 2.25 |
|---|---|---:|---:|---:|---:|
| Routing `5383abf` | Printing press | 29.185 | 36.242 | 41.792 | +0.53% |
| Routing `5383abf` | Lighthouse | 28.874 | 35.914 | 41.366 | −0.56% |
| Screening `b775123` | Printing press | 29.184 | 38.455 | 41.243 | −2.62% |
| Screening `b775123` | Lighthouse | 28.909 | 38.180 | 41.021 | −2.90% |

Routing crossed the twelve-row threshold on printing press only.
Assuming both savings add and holding the original eight-row cost
fixed gives 35.70 and 35.06 ms at twelve rows. The same advancing
replay estimates +1.32% and +0.37%, falling to +1.01% and +0.05%
with 100 µs of selection overhead per cycle. Optimized and sanitized
replays agreed. These estimates use the compact predictor histories.
Keep the scheduler unchanged. Neither isolated result justifies a
changing-essay HTTP run for this policy.

### Reassign the same eight rows on advancing histories

The [earlier transfer test](../history/22-23-fusion/phase23-494.md#row-allocation-replay)
ranked drafts on fixed cycle starts. Repeat its choices on the new
traces, advancing each slot by its own accepted prefix plus the bonus.
Keep the four anchors. Use the recorded first probability and the
product of first and second probabilities to rank proposals. Compare
three rules without tuning on these essays:

* **Single transfer:** when the first probabilities span at least
  0.45, compute a second round for the strongest slot and all others
  at or above 0.80. Transfer at most one row at a margin above 0.30.
* **Best four:** compute both rounds and keep the four highest scores,
  taking each slot's first choice before its second. Check the sum
  against a full sort at every step.
* **Two transfers:** keep the same 0.30 margin and allow two disjoint
  transfers. Skip round two if even a perfect second probability could
  not clear the margin.

Charge 0.972 ms per second round. Assume no additional cost for
selection, graph changes or catch-up. Compare with the compact
eight-row controls above. Optimized and sanitized replays agreed.

| Essay | Rule | Commits / cycles | Second rounds | Transfers | Hits gained / lost at visited starts | Yield change | Estimated rate change |
|---|---|---:|---:|---:|---:|---:|---:|
| Printing press | Single transfer | 1,553 / 226 | 106 | 90 | 61 / 22 | +2.48% | +0.91% |
| Printing press | Best four | 1,573 / 225 | 225 | 280 | 169 / 114 | +4.27% | +0.90% |
| Printing press | Two transfers | 1,552 / 223 | 163 | 145 | 101 / 42 | +3.80% | +1.33% |
| Lighthouse | Single transfer | 1,537 / 231 | 138 | 121 | 83 / 27 | +2.40% | +0.38% |
| Lighthouse | Best four | 1,582 / 234 | 234 | 290 | 173 / 87 | +4.04% | +0.66% |
| Lighthouse | Two transfers | 1,527 / 229 | 177 | 162 | 103 / 34 | +2.62% | +0.02% |

Best four used all 19 possible layouts on both essays. At the modeled
round cost, it leaves 272 and 196 µs per cycle for all other overhead
before losing to the compact control. The broader vocabulary already
gained 1.64% on the fixed lighthouse essay. These compact traces do
not predict how a broader second round would rank the choices. Leave
the scheduler unchanged.

### Redistribute rows when choosing between eight and twelve

At the [measured routing costs](#cost-of-routing-and-screening-at-four-slots),
four more target rows cost 6.09 and 6.06 ms after paying for a second
round. At 230 tok/s that requires about 1.4 extra commits. Keep the
3.25 first-probability gate. Once the second round has run, try
recovering its cost even on cycles that stay narrow:

* Rank chains by their probability products, keeping every anchor.
  At eight rows, allow a second proposal to replace a weak first.
  At twelve, allow a third to replace a weak second. Alternatively
  use another first choice from the eight captured chunk winners,
  multiplying the first probability by the exponential of the score
  difference. Such a sibling can only recover a first miss.
* Compare the earlier 2.25 second gate with selecting twelve when
  its predicted extra hits cover the target cost at 230 tok/s.
  For third proposals charge the third round even on narrow passes
  if the decision uses its scores. Charge 0.972 ms per extra round.
  Ignore selection, graph capture and branch-state costs.

Advance the same two histories until one cursor reaches 399. Search
all valid allocations, either permitting one transfer or unrestricted
transfers. Unrestricted scores agreed with sorting the individual
probabilities. Optimized and sanitized C++ agreed. Estimated throughput
changes relative to ordinary eight-row verification, one transfer:

| Twelve-row choice | Gate | Printing press | Lighthouse |
|---|---|---:|---:|
| Third proposal | 2.25 | +1.03% | −0.61% |
| Third proposal | Marginal cost | −0.20% | −1.21% |
| Sibling | 2.25 | +0.87% | −1.01% |
| Sibling | Marginal cost | +1.44% | +0.20% |

The last rule recovered six first misses on each essay in 19 and 11
attempts. It left only 64 µs per lighthouse cycle for all omitted
costs. Unrestricted transfers did no better on lighthouse. Even with
the estimated additive screening savings, the best lighthouse gain
was 1.31%, below the 1.64% measured with the broader vocabulary alone.
Skip a live implementation. These are compact-history estimates;
no timing or branch-specific state is inferred from sibling matches.

## Four independent DFlash2 histories under a sixteen-row cap

The [previous assessment](../history/optimization-history.md#what-would-justify-concurrent-dflash2)
called for an advancing replay on structured requests. The
[six-bit captures](proposals.md#six-bit-replay-of-numeric-extensions)
now cover all 16 prompts in the four fixed HTTP groups, in the same
order within each group. Replay the first 400 tokens, including the
seed. Stop when the first slot reaches 400, clipping the final
advances to the output cap. Keep all four anchors. Test:

* **Equal:** give each slot one, two or three proposals.
* **Ranked:** allocate the next row to the highest product of
  probabilities through that proposal, up to seven per slot.
* **Pairs:** start at one proposal each and allocate four pairs by
  the sum of their two products. Cap each slot at five proposals.
  This limits verification to 19 layouts, fitting the engine's 32
  graph entries in isolation.

Check both allocations against exhaustive enumeration at every
visited start. Optimized and sanitized runs agreed. With 16 rows:

| Fixed group | Equal commits / cycles | Ranked commits / cycles | Pairs commits / cycles | Ranked / pairs layouts |
|---|---:|---:|---:|---:|
| Tables | 1,463 / 102 | 978 / 65 | 1,162 / 78 | 43 / 13 |
| Code | 1,479 / 137 | 1,324 / 111 | 1,355 / 120 | 77 / 19 |
| Additional tables | 1,488 / 100 | 1,058 / 67 | 1,196 / 77 | 42 / 9 |
| Additional code | 1,528 / 125 | 1,428 / 108 | 1,464 / 113 | 97 / 19 |

Estimate verification cost from the [fixed essay timings](#measured-width-costs-and-advancing-replay)
minus 0.972 ms per replaced MTP round: 28.056, 37.069 and 38.853 ms
at 8, 12 and 16 rows. Divide commits per cycle by each group's
[measured HTTP rate](#changing-http-essays-with-the-larger-vocabulary)
to estimate how much time remains for drafting and extra work.
Compare that allowance with the sum of four solo draft costs, using
the median per vocabulary range after the first 16 positions.

| Group | Ranked budget at 8 / 12 rows (ms) | Budget at 16, equal / ranked / pairs (ms) | Four serial drafts at 16, pairs (ms) |
|---|---:|---:|---:|
| Tables | 0.48 / 4.40 | 12.47 / 14.99 / 14.45 | 11.41 |
| Code | 5.92 / 8.55 | 9.26 / 14.30 / 11.47 | 11.72 |
| Additional tables | −2.10 / 1.63 | 9.43 / 12.39 / 11.55 | 11.27 |
| Additional code | 3.47 / 7.58 | 10.46 / 14.49 / 13.41 | 11.68 |

These are cost estimates. Ranked allocation gives the fastest slot
more opportunities, shortening the overlap window substantially.
It also exceeds the graph cache on every group. Both unequal rules
need changes to the four-output span interface, graph keys and
rollback. All rules need independent draft rings, verified hidden
states and predictor catch-up. The capture includes MTP assistance
and forces DFlash2 throughout. It does not measure any of these
multi-slot costs. Check the same allocations on fixed essay
histories before considering a native implementation.

### DFlash2 on the two fixed essays

Capture the eight independent 512-token continuations with the same
six-bit draft and FP16 target KV. All 3,208 prefix IDs matched the
earlier essay fixtures. Verify the 4,088 proposal records against
the reference IDs and reconstruct all 1,824 visited starts. Apply
the same three rules and width costs as above, now setting the
required rate to 230 tok/s. Optimized and ASan/UBSan runs agreed.

| Essay | Rule | Draft budget at 8 / 12 / 16 rows (ms) | Commits / cycles at 16 | Layouts at 16 |
|---|---|---:|---:|---:|
| Printing press | Equal | 1.76 / −0.40 / 1.13 | 1,499 / 163 | 1 |
| Printing press | Ranked | 2.62 / 1.21 / 2.88 | 1,507 / 157 | 82 |
| Printing press | Pairs | — / — / 2.51 | 1,503 / 158 | 18 |
| Lighthouse | Equal | 0.58 / −3.60 / −3.40 | 1,525 / 187 | 1 |
| Lighthouse | Ranked | 1.67 / −2.72 / −2.56 | 1,486 / 178 | 85 |
| Lighthouse | Pairs | — / — / −2.59 | 1,493 / 179 | 18 |

At 16 rows with pairs, four serial drafts cost an estimated 11.73
and 11.74 ms. Even charging only the slowest of four solo drafts
(2.98 and 3.05 ms) gives 227.38 and 199.07 tok/s. On lighthouse
the estimated target time alone exceeds the budget at both wider
widths for every rule tested. The best eight-row allowance there
is 1.67 ms against 3.05 ms for the slowest solo draft.

Keep four-slot MTP for essays. The structured groups may justify
another look if an independent workload needs them. These are
replays of fixed histories, with no live multi-slot draft timing.

### One DFlash2 call on the least confident stream

Keep four anchors and four proposal rows. After the shared MTP
round, consider one DFlash2 call for the slot with the lowest first
probability `p`. Charge the median solo draft time at positions
16–398: 2.853 ms with 98,304 IDs (1,325 samples), 3.490 ms with
the full head (100 samples). At 230 tok/s a call costs 0.656 or
0.803 commits. For selective calls require `1 − p` to exceed that
cost. This is the expected headroom for replacing one prediction
if `p` is calibrated. Also test calling every cycle.

Match all eight 401-ID prefixes between the MTP and six-bit captures.
Use the [measured eight-row costs](#measured-width-costs-and-advancing-replay)
and stop when the first slot reaches 399, clipping that final step.
Ignore confidence readback, KV maintenance and graph changes. The
allocation rule tests all eight subsets of the other three proposals
and gives the remaining rows to the DFlash2 prefix, maximizing the
sum of predicted survival probabilities. The last rule uses hindsight
to switch only when the first DFlash2 choice is correct. Optimized
and sanitized C++ agreed.

| Rule | Selective calls, press / lighthouse | Selective tok/s | Every cycle tok/s |
|---|---:|---:|---:|
| MTP alone | 0 / 0 | 229.67 / 224.85 | — |
| Higher first probability | 37 / 61 | 227.61 / 219.68 | 212.92 / 204.06 |
| Replace first choice | 37 / 65 | 227.61 / 219.65 | 212.57 / 205.83 |
| Reallocate proposal rows | 37 / 63 | 227.94 / 219.69 | 213.49 / 207.34 |
| Hindsight first choice | 37 / 65 | 228.19 / 220.07 | 215.09 / 209.60 |

The selective replacement recovered seven and twelve hits but
displaced three and two. Even with free drafts the selective
allocation projects just 225.42 tok/s on lighthouse. Keep the shared
MTP predictor and skip a live trial.

## Four-stream HTTP with the combined solo forecasts (`bc68b54`)

The [combined build](comparison.md#combined-forecast-and-fallback-checks-at-bc68b54)
keeps the 65,536-ID compact MTP prefix at four slots. Start two
fresh servers with four predictors, up to 16 rows and 1,024 context.
Run three warmups, five changing essay windows and two windows per
structured group on each. Report the arithmetic mean of the overlap
rates. This measures the current level; the changes since `e905d06`
affect solo decoding.

| Workload | Windows | Server 1 | Server 2 | Mean tok/s | Range | Mean first text ms |
|---|---:|---:|---:|---:|---:|---:|
| Changing essays | 10 | 222.096 | 221.477 | 221.786 | 219.208–223.894 | 207.89 |
| Tables | 4 | 282.513 | 282.333 | 282.423 | 281.600–283.426 | 276.31 |
| Code | 4 | 219.310 | 219.046 | 219.178 | 217.796–220.296 | 209.80 |
| Additional tables | 4 | 308.631 | 310.294 | 309.462 | 307.195–313.392 | 279.60 |
| Additional code | 4 | 243.794 | 241.440 | 242.617 | 240.484–246.655 | 211.23 |

All 104 timed streams completed 400 tokens without errors or
cancellations. Essay streams produced 400 events each. Structured
event counts matched the earlier compact controls. Both servers
allocated 23.91 GiB. Essay rates by client averaged 54.49, 55.61,
55.40 and 55.34 tok/s; individual streams ranged from 53.17 to 58.01.
First text by client averaged 166.34, 233.00, 215.97 and 216.23 ms.

Including tails, the 40 essay streams accepted 6,271/9,792 proposals
over 9,689 slot steps at 29.850 ms/step. No window reached 230 tok/s.
At unchanged yield the 8.214 tok/s gap corresponds to roughly
1.066 ms/step, using the ratio of the overlap rates.

### Release the CPU during the middle of verification

The [blocking wait test](#cpu-waiting-during-verification) changed
all synchronizations and lost 0.86 ms/cycle. In `b9f3b63`, change
only dense four-slot verification with two rows per slot. After
submitting the graph, query the stream. If still busy, let the host
sleep for two thirds of the previous readback interval, capped at
18 ms. Skip pauses below 2 ms. Keep the usual result copy and fence.
This tests whether reducing host CPU use frees enough of the shared
power budget to improve throughput without delaying completion.

Compare `bc68b54` (A) with B in A/B/B/A order, ROCm Clang 22
Release on gfx1151. Three CTests passed, along with 300 oracle
tokens at zero top-k KL and maximum error, scheduler, cancellation,
slot reuse, swapped histories and mixed slots. Every 96-cycle run
matched all IDs and counts, 650 commits on printing press and 630
on lighthouse. Omit the first repetition per process. The 16 timed
repetitions had zero storage reads and major faults.

| Essay | A median ms/cycle [range] | B median ms/cycle [range] | Throughput change by pair | User CPU seconds A / B |
|---|---:|---:|---:|---:|
| Printing press | 29.168 [29.098–29.266] | 29.163 [29.127–29.211] | +0.064% / −0.004% | 12.22 / 6.92 |
| Lighthouse | 28.898 [28.848–28.937] | 28.879 [28.827–28.946] | +0.056% / +0.032% | 12.10 / 6.70 |

CPU times cover the whole process, including loading and warmup.
System CPU time averaged 9.46 / 9.38 s and 9.47 / 9.77 s. Mean
cycle time fell by just 9 and 13 µs against the 1,066 µs gap.
Keep the normal fence. The split printing press pairs and small
effect do not justify an HTTP comparison.

### Estimate the value of partially filled verification tiles

The [earlier allocation replay](#redistribute-rows-when-choosing-between-eight-and-twelve)
filled every available row. Instead allow zero, one or two proposals
per stream, keeping all four anchors. Assume the dense paths can
use the next full tile and the routed kernels can skip unused rows.
Test savings of 1.00 and 1.37 ms per skipped row. The latter is an
optimistic one eighth of the [profiled routed kernel time](#can-an-eight-row-verifier-skip-expert-work-on-uncertain-proposals).
Cap the saving above eight rows at one quarter of the measured tile
cost difference after subtracting 0.972 ms for the second round.

Price one millisecond at 0.23 tokens. Rank the first choices and
the two-step probability products, then take the prefix maximizing
expected hits minus this time charge. Check the result against
exhaustive enumeration, up to 81 layouts. Carry the original 3.25
first-round threshold forward unchanged. Also try always taking a
second round. Neither rule can consult that round before paying for it.

Estimate acceptance separately from the [older changing-prompt
captures](../history/22-23-fusion/phase23-494.md#cost-and-observed-survival) using ten
equal-width probability bins and one pseudocount for each outcome.
Use 2,474/3,787 first hits from depth one and 947/1,765 conditional
second hits from depth three. On the separate 3,200 fixed starts,
the mean squared error for first and joint hit predictions fell
from 0.203 to 0.167 on printing press and 0.205 to 0.158 on
lighthouse. Optimized and sanitized C++ agreed throughout.

| Score and allocation | Printing press | Lighthouse |
|---|---:|---:|
| Raw, threshold, 1.00 ms | +1.02% | −0.51% |
| Raw, threshold, 1.37 ms | +1.59% | +0.80% |
| Calibrated, threshold, full tiles only | +1.58% | +1.12% |
| Calibrated, threshold, 1.00 ms | +2.71% | +0.47% |
| Calibrated, threshold, 1.37 ms | +2.66% | +1.66% |
| Calibrated, always two rounds, 1.37 ms | +3.18% | +1.86% |

These are advancing replay estimates at the [twelve-row routing
costs](#cost-of-routing-and-screening-at-four-slots). The last rule
needed 53 and 57 layouts, exceeding the 32-entry graph cache, even
before considering other batch sizes. Adding the separate screening
savings optimistically raised printing press to +4.20% but dropped
lighthouse to +1.10%. With the threshold, those estimates were
+3.56% and +1.93%. Neither accounts for mask handling, selection,
graph capture or changes to predictor state. The changing essay
goal requires +3.70%. Skip a live scheduler change on this evidence.

### Predict the value of another draft round

Use the earlier changing prompts to estimate how the next proposal's
confidence depends on the current one. Split at 0.25, 0.50, 0.75, 0.90,
0.99 and 0.999 to distinguish the high-confidence tail. The first
bin above 0.90 had 523/711 first hits, compared with 847/857 above
0.999. Use the same smoothing and conditional hit counts as above,
plus 450/947 third hits. Count 2,829 first-to-second and 2,828
second-to-third transitions, including proposals that later missed.

For each possible set of four next scores, find the best allocation
at 0.230 tokens/ms. Weight its value by the product of the four
conditional bin frequencies. Launch the next round only when that
average beats the current choice by more than the cost of the round.
The decision sees only scores already computed. Check the allocation
at each visited start against exhaustive enumeration. Both C++ builds
(optimized and ASan/UBSan) agreed.

Use the [measured costs](#cost-of-routing-and-screening-at-four-slots)
for eight rows, twelve with streamed routing, and sixteen with exact
screening. Charge 0.972 ms per extra round, subtracting the rounds
already included in the wider timings. These estimates assume each
width gets its faster dispatch in one build. Fill each tile. Compare
equal spans, moving at most one row between slots, and unrestricted
allocation. One transfer needs only 27 possible layouts: three equal
widths and 12 donor/recipient pairs at each of eight and twelve rows.

| Allowed choices | Printing press | Lighthouse | Distinct layouts used |
|---|---:|---:|---:|
| Equal spans | +2.34% | +0.05% | 3 / 3 |
| One transfer | +3.38% | +1.99% | 27 / 27 |
| Unrestricted, two rounds maximum | +1.56% | +1.39% | 20 / 18 |
| Unrestricted, three rounds maximum | +2.62% | +2.50% | 41 / 36 |

The one-transfer rule needed 166 / 162 second rounds and 53 / 35
third rounds. In a sensitivity check, charge 50 µs per round for
selection and 150 µs per unequal eight-row step for losing packed KV
catch-up. Recompute the choices with these charges. Gains fall to
2.17% and 0.71%. These charges are assumptions. Even without them,
the unrestricted three-round rule requires more than the 32 cached
graphs and falls short of the changing essay goal. Leave drafting
and scheduling unchanged.

### Does an extra hit save a later pass?

Taking an extra token now can move the next anchor past an easy
prediction. To estimate the cost of this shift, compute the number
of ordinary one-draft steps remaining from each position in each
400-position capture. For position `i` this is one plus the remaining
steps from `i+2` on a hit or `i+1` on a miss. For each reachable
first or second hit at starts 0–396, compare the remaining steps
before and after accepting that hit. Check each difference by walking
both continuations forward. Of 1,779 hits on printing press, 1,022
saved a step. On lighthouse, 931 of 1,537 saved a step.

Use only the **other** essay to estimate savings from the two
confidence bins. Count a miss as zero, value a saved step at
`1 + 2474/3787` tokens and include 24 observations at the earlier
calibrated hit rate as a prior per bin pair. Also test a simpler rule:
weight the first hit by that same step value minus the estimated
probability of a hit at the next anchor, using second-round confidence
as a proxy. Keep the ordinary joint estimate for the second hit.

Use the [expected gain from another round](#predict-the-value-of-another-draft-round)
to decide whether to pay for round two. Compare each possible
allocation to keeping one proposal per slot at the same scores.
The choices are the 19 eight-row layouts with at most two proposals
per slot and the equal twelve-row layout. Check every selected layout
by exhaustive enumeration. Optimized and sanitized replays agreed.

| Estimated change from ordinary eight rows | Printing press | Lighthouse |
|---|---:|---:|
| Calibrated hits | +1.56% | +1.39% |
| Discount easy next anchors | +2.67% | +0.99% |
| Saved steps estimated on the other essay | +2.94% | +1.16% |

Even with free selection, neither alternative improved on the earlier
rule on lighthouse. With 50 µs per round and 150 µs per unequal
eight-row catch-up, the last rule projected +2.00% and +1.56%.
It took 169 and 158 second rounds and widened 64 and 42 times.
The estimates depend on the captured histories and the assumed
round costs. Keep one proposal per slot on these workloads.

## Width-eight expert projections at `bc68b54`

Test two independent changes against the same integrated control.
The [width-eight profile](#can-an-eight-row-verifier-skip-expert-work-on-uncertain-proposals)
put Q4_K gate/up at 4.084 ms per cycle and the four routed projections
together at 10.95 ms. Each trial used a new A/B/B/A comparison at
1,024 context, with 96 cycles per repetition on each fixed essay.
Exclude repetition zero in every process. Each build reproduced
the control IDs and 384 counts in all repetitions: 650 commitments
on printing press, 630 on lighthouse. No timed reads or major faults.

Both trials passed `qwen4-kernels`, `qwen4-depth`, `qwen4-q6k-head`
and the solo oracle (300 greedy matches, zero top-k KL and maximum
error). The stalled reader, cancellation, reuse, swapped histories
and mixed MTP checks passed, including seven rejected spans with
AR maximum KL zero.

### Interleave expert groups

At `717b1a5`, visit 16 routed groups before advancing one 32-row
gate/up stripe or four 32-row down stripes. This mixes groups with
different numbers of consumers while preserving the router's order.
On the [five HTTP captures](../history/24-26-accuracy/phase25-519.md#gateup-q4_k-24-layers)
with split groups placed together, slide a window over 80 consecutive
active blocks in grid order. Compare the mean consumers per block to
the layer mean. The RMS difference fell from 0.505 to 0.353 for gate/up
and from 0.791 to 0.393 for down. Only 12 of 471 split experts crossed
a tile boundary. Optimized and sanitized replays checked all 200 layers
and every grid coordinate. This measures the proposed issue order;
hardware can execute blocks in a different order.

| Native ms/cycle | Median A [range] | Median B [range] | Throughput change by pair |
|---|---:|---:|---:|
| Printing press | 29.147 [29.083–29.179] | 29.121 [29.075–29.171] | −0.033%, +0.148% |
| Lighthouse | 28.888 [28.854–28.926] | 28.866 [28.835–28.891] | +0.048%, +0.119% |

The mean savings of 17 and 24 µs fell well below the projected
0.22 ms. Printing press split by pair. Skip HTTP and retain the
original grid.

### Exchange one Q4_K word with a neighboring lane

At `777cc09`, each quad reads pairs starting at words 0, 4, 2 and 6.
One word per lane is already in place. Exchange the other with the
adjacent lane using DPP before selecting the two integer dot inputs.
This keeps native weights, headers and accumulation order. Unlike
the [earlier DPP trial](../history/24-26-accuracy/phase24-503.md#route-replay), it needs one
exchange instead of four per pair. On the adjacent reader, static
`ds_bpermute` fell from 133 to five, `s_waitcnt` from 91 to 61, and
adjacent quad permutations rose from 20 to 52. Both used 114 global
load instructions, 223 VGPRs and zero private bytes.

| Native ms/cycle | Median A [range] | Median B [range] | Throughput change by pair |
|---|---:|---:|---:|
| Printing press | 29.158 [29.120–29.198] | 29.106 [29.077–29.145] | +0.188%, +0.155% |
| Lighthouse | 28.861 [28.837–28.890] | 28.833 [28.804–28.861] | +0.089%, +0.115% |

Mean savings were 50 and 29 µs per cycle. Both native pairs improved
on each essay. Compare the same changing prefixes across HTTP arms
to separate such a small effect from changes in proposal acceptance.

### Paired HTTP prefixes at `777cc09`

Generate 16 distinct groups of four timestamped lighthouse prompts,
spacing groups eight seconds apart. Give each pair its own eight
groups and replay them in the same order on fresh servers. Each
group starts with the client's eight-token greeting. Exclude the
first three groups per server. Identical inputs reduce variation,
though admission order and slot assignment can still differ.
Keep the [independently changing windows](#four-stream-http-with-the-combined-solo-forecasts-bc68b54)
as the acceptance workload.

The first A/B/B/A comparison produced 220.049 / 220.469 / 220.131 /
220.327 tok/s. All 80 timed responses delivered 400 events for
400 tokens. Mean throughput rose from 220.188 to 220.300 tok/s
(+0.051%), with paired changes of +0.191% and −0.089%. The ten
windows per arm ranged from 217.000 to 223.018 and 217.012 to
223.710. Including tails, A accepted 6,244/9,804 proposals and B
6,242/9,812. Mean time per slot step was 29.940 vs 29.936 ms.

Timed storage reads were 237.88 / 0.75 / 172.18 / 0.66 MB. Both
second servers benefited from much warmer files. The 41 µs
difference per slot step between first and second servers is
comparable to the native gain.

Repeat in B/A/A/B order after running all eight groups once on
every server before the same three warmup and five measurement
groups. All 80 timed streams again delivered 400 events and 400
tokens. All four legs had zero timed major faults and at most
304 kB of timed reads. Both builds allocated 23.91 GiB.

| Warm comparison | B1 | A1 | A2 | B2 |
|---|---:|---:|---:|---:|
| Mean tok/s | 222.070 | 221.145 | 221.078 | 221.191 |
| Mean ms per slot step | 29.891 | 29.926 | 29.730 | 29.686 |
| Accepted / drafted | 3,139/4,890 | 3,142/4,881 | 3,104/4,918 | 3,106/4,923 |

Warm mean throughput rose from 221.111 to 221.631 tok/s (+0.235%),
with gains of 0.419% and 0.051%. Medians were 221.907 and 221.949,
ranges 217.809–223.658 and 218.595–225.390. First text averaged
207.69 and 207.42 ms. The 39 µs saving per slot step is consistent
with the native comparison. Check independently changing windows
and solo verification before combining this change.

### Independently changing HTTP prompts at `777cc09`

Repeat A/B/B/A against `bc68b54` with new timestamps at every
request. Use three warmups and five timed essay windows per server,
then two windows per structured group. All 80 timed essay streams
returned 400 tokens in 400 events. The 128 fixed replies matched
byte for byte, including 50,984 text events, both within this run
and against the [shortlist comparison](#changing-http-essays-at-c423c9f).
No cancellations, errors or major faults. All four servers allocated
23.91 GiB. Essay reads including warmups were 125/125/123/105 MB;
the fixed groups read at most 283 kB per server.

| Group | Mean overlap tok/s A / B | Change by pair |
|---|---:|---:|
| Essays | 219.300 / 219.948 | +0.484%, +0.105% |
| Tables | 283.090 / 283.039 | −0.012%, −0.024% |
| Code | 219.865 / 220.368 | +0.068%, +0.390% |
| Additional tables | 308.097 / 309.242 | +0.257%, +0.487% |
| Additional code | 244.685 / 243.771 | +0.949%, −1.679% |

The +0.295% essay mean includes a change in accepted proposals
from 6,167/9,899 to 6,203/9,890. Mean slot steps took 29.861 and
29.845 ms over 9,793 and 9,757 steps, including tails. First text
averaged 207.28 and 207.49 ms. Essay medians fell from 219.58 to
219.44 and ranges were 215.05–222.69 and 212.58–227.32. Attribute
only a small part of the throughput change to the kernel on this
evidence.

Run a solo DFlash2 control in B/A/A/B order at 4,096 context. In
each process warm all four requests once, then repeat the same
four: streaming CSV parser, miles conversion, interval tree and
integer powers. All 32 responses matched the 512 frozen IDs each.
All timed passes matched the corresponding depth, rejection and
cycle counts with zero reads and major faults. Pool by decode time:

| Focused solo control | tok/s A / B | Gain by pair | Mean verification ms A / B per two prompts |
|---|---:|---:|---:|
| Code | 132.134 / 132.186 | +0.023%, +0.057% | 6,873.85 / 6,872.03 |
| Tables | 253.368 / 253.765 | +0.156%, +0.157% | 3,682.29 / 3,676.83 |

The effect is small enough that the solo check primarily rules out
a large regression on these shapes. Keep `777cc09` available for
combined testing.

## Two-bit shortlisting for four dense MTP proposals

Revisit the [3,200 forced starts](#rescore-compact-mtp-candidates-at-width-eight).
Keep the compact Q4_0 winner unless the highest Q6_K score across
the **full** vocabulary belongs to `[65536, 98304)`. This swaps
37 predictions on printing press (26 hits gained, two displaced)
and 42 on lighthouse (39 gained, none displaced). The optimized
and ASan/UBSan replays agreed and reproduced all 1,840 ordinary
per-slot counts. Stop when one cursor reaches 399:

| Essay | Compact commits / cycles | Estimate | Yield gain | Extra time allowed at 29 ms/cycle |
|---|---:|---:|---:|---:|
| Printing press | 1,569 / 234 | 1,570 / 231 | +1.36% | 395 µs |
| Lighthouse | 1,579 / 243 | 1,565 / 238 | +1.20% | 347 µs |

The full draft traversal would cost too much. At `c423c9f`, scan
98,304 rows at two bits per weight plus a scale byte per 32 weights
(56.62 MB). Each slot nominates one ID per 256 rows. Score those
384 candidates and all 276 controls with Q6_K. Also score the
compact subset with Q4_0. Use the Q6_K winner when it lies in the
added range, otherwise the Q4_0 winner. Either ranking can miss
the winner of an exhaustive scan. The target still verifies over
all 248,320 IDs. The optional bank respects the memory cap and
reserve; without it the ordinary compact scan runs.

### Native comparison at `c423c9f`

Compare against `bc68b54` in A/B/B/A order on gfx1151, ROCm Clang
22 Release. Three CTests passed, including independent Q6_K and Q4_0
rescoring checks, both vocabulary cutoffs, controls, ties, scratch
guards and different slot inputs. The 300-token oracle matched at
zero top-k KL and maximum error. Stalled-reader cancellation, reuse,
swapped histories and mixed slots passed.

Each process ran 220 eight-row cycles three times at 1,024 context.
Every greedy prefix matched the frozen walk. Each build repeated
its own counts across all six runs per essay. Discard repetition
zero. The 16 timed repetitions had zero reads and major faults.

| Fixed essay | Commits A / B | Mean ms/cycle A / B | Median tok/s A [range] | Median tok/s B [range] | Mean tok/s change by pair |
|---|---:|---:|---:|---:|---:|
| Printing press | 1,471 / 1,493 | 29.653 / 29.591 | 225.494 [225.445–225.509] | 229.415 [229.064–229.459] | +1.749%, +1.668% |
| Lighthouse | 1,423 / 1,442 | 29.733 / 29.797 | 217.531 [217.385–217.713] | 219.970 [219.951–220.007] | +1.129%, +1.109% |

Mean throughput improved 1.709% and 1.119%. At 220 cycles the
predicted and observed commit totals agreed, though the paths
differed. At the candidate's visited positions it gained three hits
and lost eight relative to the estimate on printing press, gained
seven and lost six on lighthouse. None of the losses came from
the added vocabulary range. Optimized and sanitized C++ replays
agreed. Check changing HTTP prompts and structured responses next.

### Changing HTTP essays at `c423c9f`

Use the [same changing essay and structured groups](#four-stream-http-with-the-combined-solo-forecasts-bc68b54)
in A/B/B/A order. Keep the ordinary client for essays. For the fixed
requests also save each nonempty serialized text delta, in client
order, after timing. All 128 timed fixed responses matched within
and across builds, including the text, 51,200 tokens in 50,984
events, and per-request prompt counts.

| Mean overlap tok/s | A1 | B1 | B2 | A2 | Mean A / B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Essays, all usage-valid windows | 220.32 | 223.32 | 221.87 | 217.98 | 219.15 / 222.60 | +1.57% |
| Tables | 280.78 | 280.62 | 281.85 | 279.74 | 280.26 / 281.23 | +0.35% |
| Code | 220.02 | 221.37 | 224.54 | 218.87 | 219.45 / 222.96 | +1.60% |
| Additional tables | 306.32 | 309.45 | 309.84 | 309.35 | 307.84 / 309.65 | +0.59% |
| Additional code | 246.43 | 238.50 | 237.80 | 241.13 | 243.78 / 238.15 | −2.31% |

All 80 timed essay streams completed 400 tokens without cancellation
or server error. **The stricter event check failed.** B1 repetition
two, client four, had 398 nonempty events. The other 79 streams
had 400 each. The [client](../../bench/concurrent_window.hpp) prorates
reported tokens over nonempty events. The server can buffer text;
the essay log cannot establish why those two events were absent.
Excluding repetition two in all four legs gives 218.975 / 222.444
tok/s (+1.584%, pairs +1.200% and +1.972%). Retain both summaries
as diagnostics.

Across ten essay windows per build, ranges were 215.89–224.92 and
219.46–227.26, medians 219.62 and 221.95. First text averaged 207.37
and 207.68 ms. Including tails, accepted proposals rose from
6,199/9,867 to 6,267/9,761 and mean time per slot step fell from
29.914 to 29.709 ms. Allocation rose from 23.91 to 23.96 GiB.
All legs had zero major faults; essay reads including warmups were
221 / 179 / 165 / 137 MB.

Keep this build isolated. It missed 230 and lost both additional
code pairs. In that group all four legs reached 16 rows, but B
drafted 3,626 tokens versus A's 3,953, accepted 3,070 versus 3,265
and needed 195 more slot steps. The logs do not identify the exact
switch positions.

### How much routed work could early rejection save?

For each of the [five HTTP routing captures](../history/24-26-accuracy/phase25-519.md#gateup-q4_k-24-layers),
remove every possible subset of the four proposal rows while retaining
all four anchors. Recount consumers by expert and form groups of up
to four. Check against an independent row mask over all 12,800
assignments. The unmodified maps have 6,578 distinct layer/expert
pairs across the captures, forming 7,049 groups. Removing one row
often leaves another consumer of the same weights.

Apply the frequency of each four-slot miss mask in the 220-cycle
`c423c9f` runs: 267 rejected proposals on printing press and 318 on
lighthouse. Assume every miss can be detected at the indicated layer
for free. Scale the [10.951 ms of routed projections](#can-an-eight-row-verifier-skip-expert-work-on-uncertain-proposals)
by the fraction of groups eliminated in subsequent layers, or by
the fraction of distinct experts eliminated. The routing captures
come from other requests, so these are estimates of average savings.
Optimized and sanitized replays agreed.

| After layer | Press µs/cycle, groups / experts | Lighthouse µs/cycle, groups / experts |
|---|---:|---:|
| 8 | 845 / 704 | 1,014 / 848 |
| 16 | 621 / 507 | 747 / 613 |
| 24 | 414 / 332 | 499 / 402 |
| 32 | 209 / 165 | 251 / 199 |

At 222.599 tok/s and 29.709 ms per slot step, reaching 230 at the
same yield requires about 956 µs per step. Even the layer-eight
group estimate on lighthouse leaves only 58 µs for detection and
masking before accounting for lost hits.

### Test intermediate scores on the two-bit shortlist

Instrument `c423c9f` to run the final HC mix on a snapshot after
layers 8, 16, 24 and 32. Score the 660 draft candidates per anchor
with Q6_K at each point and after layer 40. Always finish verification,
then commit only the anchor. Three focused CTests, the 300-token
zero-KL oracle and the batch checks passed with instrumentation off.
With it enabled, both 400-position walks matched all 3,200 frozen
anchors and target IDs. Check the bonus following every reachable
hit, the winner reconstructed from both draft rankings, candidate
ranges and the final
layer ranking wherever the target was present (1,520 and 1,484
starts). Advancing replay reproduced all 1,760 commit counts per
build across both essays. Optimized and ASan/UBSan results agreed.

Let `gap` be the highest other intermediate score minus the proposal
score, and `lead` the proposal's advantage over the best alternative
under the Q6_K **draft** scores. Drop the proposal when
`gap − w × lead > t`. At each layer select `w` from 0, 0.25, 0.5, 1
and 2 and `t` from 0 to 12 in steps of 0.25 on printing press.
Price removed groups as above, charge nothing for detection, and
advance until a cursor reaches 399. Apply the selected rule unchanged
to lighthouse. Baselines were 1,564 commits / 230 cycles and
1,557 / 237, priced at 29.591 and 29.797 ms/cycle respectively.

| Layer | w / t | Press modeled gain | Lighthouse drops / hits lost | Lighthouse modeled gain |
|---|---:|---:|---:|---:|
| 8 | 0.25 / 8 | +0.011% | 5 / 2 | −0.083% |
| 16 | 0 / 8.75 | +0.022% | 5 / 4 | −0.169% |
| 24 | 2 / 5 | +0.031% | 8 / 2 | −0.223% |
| 32 | 2 / 9.5 | +0.033% | 15 / 2 | +0.034% |

**Reject early masking.** At layer 32 only 10 µs per cycle remain
on lighthouse, before the extra HC mix, scoring and mask handling.
The diagnostic did not time these operations.

Also regroup the 98,304 draft IDs into buckets by `(id / 16) % 384`
instead of `id / 256`, preserving original-ID ties and all controls.
Among all 1,600 starts the change gained six and lost seven hits on
printing press, and gained 17 and lost 11 on lighthouse. Advancing
yield changed by −0.178% and +0.129%. Keep consecutive buckets.

### A second proposal from the same stream without a second MTP round

Try moving a single weak first proposal's row to another slot.
Instead of [widening the tile](../history/19-21-projections/phase21-470.md#scratch-designs), keep
eight total rows. Within each slot look for the longest match to the
suffix ending in its anchor and proposed ID. Allow matches as short
as the proposed ID alone. Choose the most frequent observed successor,
breaking equal counts by latest occurrence. An independent search
checked every continuation. Only the slot's own verified output is
available to the lookup.

On one essay estimate first-hit rates in five equal bins of Q6_K
draft probability over the 660 candidates. Estimate two-hit rates
also separating one-ID from longer matches, and ambiguous from unique
successors observed once or repeatedly. Add one observation of
each outcome per bin. On the other essay take the largest positive
difference between two-hit and displaced first-hit probability.
Swap essays and repeat, advancing each slot after every decision.

| Selection | Press transfers, hits gained / lost | Press yield change | Lighthouse transfers, hits gained / lost | Lighthouse yield change |
|---|---:|---:|---:|---:|
| Estimated rates | 1, 0 / 0 | 0 | 33, 6 / 13 | −0.62% |
| Perfect knowledge of continuation hits | 37, 37 / 19 | +1.18% | 26, 26 / 9 | +1.11% |
| Also require a known first miss | 26, 26 / 0 | +1.82% | 20, 20 / 0 | +1.54% |

The two hindsight checks use greedy choices at each step. Even with
no charge for selection or extra KV work, the usable policy lost
yield on lighthouse. Both optimized and sanitized replays agreed.
Skip a live implementation.

### Why additional code lost wide passes

Replay each four-request group with synchronous starts at 1,024
context. Use two rows per slot until at least 116 of the last 128
first proposals succeeded, then four rows while that holds. Count
only the first proposal at both widths. Stop when any slot has made
at least 396 commitments after the seed. All seeds and 6,093 / 6,111
committed IDs matched the frozen solo references. Check the rolling
counts independently from every slot's advance.

| Group | Cycles, compact / `c423c9f` | Sixteen-row cycles | Commits per cycle |
|---|---:|---:|---:|
| Tables | 128 / 126 | 77 / 77 | 11.617 / 11.714 |
| Code | 218 / 213 | 0 / 0 | 7.060 / 7.202 |
| Additional tables | 117 / 116 | 83 / 84 | 13.068 / 13.190 |
| Additional code | 177 / 205 | 41 / 7 | 8.689 / 7.663 |

Additional code had 107 first hits after 32 steps on both builds.
The first wide pass came at step 59 and 58 respectively, counting
from zero. The compact build then sustained wide runs of 17 and
18 passes. The shortlist never stayed wide for more than three.
This reproduces the loss under synchronized admission; real HTTP
requests can join at different positions.

At `8fc38e2` keep the compact head until the last 32 first proposals
per slot have **more than 24 total misses**. New slots contribute
zero misses. Never count anchor-only advances. Give the two heads
different draft graph keys while retaining the verification graph.
The compact control had at most 21 misses on additional code and
both table groups. In replay the 32-step rule switches once per
fixed essay and predicts 1,490 and 1,439 commits in 220 cycles.
Halving both the window and threshold led to nine switches on
printing press at the same yield. The optimized and ASan/UBSan
replays agreed, including a direct count of the rolling history.

### Conditional shortlist at `8fc38e2`

The three focused CTests passed, including a double-precision check
of the two-bit WMMA scores for 256 random rows in each of four slots.
The solo oracle matched 300 tokens at zero top-k KL and maximum error.
Stalled reader, cancellation, reuse, swapped histories and mixed slots
passed, including seven rejected spans with zero AR maximum KL.

On the synchronous panels, additional code recovered **all 41 wide
passes**. Its complete advance history and both table histories matched
`bc68b54`. Original code selected the shortlist 144 times in 215 cycles,
down from 218 cycles with compact drafting. All 6,098 commitments
and the 16 seeds matched the references.

Exercise the optional allocations at four predictors and 1,024 context.
At 25,626,959,360 bytes both banks fit. Capping one byte lower dropped
56,623,104 bytes for the shortlist. Capping one byte below the remaining
25,570,336,256 bytes also dropped the wide target screen, leaving
25,329,961,984 bytes. Explicitly releasing both before capture gave
the same allocation and weight totals. All four cases matched the
frozen printing press prefixes in 96 steps. Each fallback matched all
384 compact counts; the full allocation matched the shortlist replay.

Repeat the native comparison against `bc68b54` in A/B/B/A order.
All six repetitions per build and essay matched the 880 predicted
advances and the corresponding greedy prefixes. The 16 timed runs
had zero reads and major faults.

| Fixed essay | Commits A / B | Mean ms/cycle A / B | Median tok/s A [range] | Median tok/s B [range] | Gain by pair |
|---|---:|---:|---:|---:|---:|
| Printing press | 1,471 / 1,490 | 29.661 / 29.638 | 225.43 [225.40–225.45] | 228.46 [228.36–228.78] | +1.424%, +1.317% |
| Lighthouse | 1,423 / 1,439 | 29.740 / 29.813 | 217.47 [217.35–217.69] | 219.41 [219.36–219.42] | +0.892%, +0.860% |

Mean throughput rose 1.371% and 0.876%. The extra hits on lighthouse
covered 73 µs more per cycle. Both essays gave up three commitments
per 220 cycles compared with always using the shortlist.

### Changing HTTP essays at `8fc38e2`

Compare `bc68b54` (A) with the conditional shortlist (B) in A/B/B/A
order. After three warmups per server, all 80 timed essay streams
returned 400 tokens in 400 events. All 128 structured replies matched
the adjacent-load comparison byte for byte (51,200 tokens in 50,984
text events). No cancellations, errors or major faults. The servers
allocated 23.91 and 23.96 GiB. Essay reads including warmups were
106/91/94/80 MB and fixed reads at most 156 kB per server.

| Group | Mean overlap tok/s A / B | Change by pair |
|---|---:|---:|
| Essays | 221.030 / 221.359 | +1.057%, −0.751% |
| Tables | 282.763 / 283.188 | −0.042%, +0.344% |
| Code | 219.859 / 223.602 | +1.553%, +1.852% |
| Additional tables | 308.590 / 308.862 | +0.200%, −0.023% |
| Additional code | 245.097 / 244.353 | +0.461%, −1.070% |

Essay medians were 220.610 and 221.274, ranges 217.983–225.342 and
217.613–225.531. First text averaged 206.94 and 207.27 ms. A accepted
6,257/9,806, B 6,246/9,819. The fixed essays' acceptance gain did
not carry over to independently changing requests. Mean time per slot
step fell from 29.844 to 29.794 ms over 9,703 and 9,714 steps.

Additional code depended on which request started first. Its four
prompt lengths are distinct. Identify the first request by the only
first-text time below 150 ms. Across the eight windows here and four
compact controls from the adjacent-load comparison, each starting
length gave identical accepted counts, draft counts and peak rows
for each prompt on both builds. Starts of 54/56/58/59 tokens took
770/798/803/748 slot steps. B2 drew the two longest schedules, A2
the longest and shortest. This explains the count difference without
the consistent loss of wide passes seen with the unconditional head.
Keep the conditional version isolated: the essay pairs split and the
mean gain was only 0.149%.

### Use earlier target and draft score differences

The [calibration test](#adjust-mtp-scores-from-previous-prediction-errors)
used only the winning target ID. The intermediate-score capture also
contains the final Q6_K target scores of all 660 draft candidates at
the anchor. For each visited anchor store the target score minus the
Q6_K draft score per ID. To compare a challenger within six logits
of the draft winner, average the difference of their stored errors
over previous steps in the **same request** where both were present.
Add a fraction of that average to the challenger's lead, retaining
the original comparison if there are no such observations. Correct
the two draft rankings separately. Never read a skipped anchor.

Try histories of 1, 4 and 16 steps and multipliers ±1/16, ±1/8,
±1/4, 1/2 and 1 on printing press. The highest advancing yield with
the unconditional shortlist used 16 and 1/4: +0.361% on printing
press, +0.283% on lighthouse. Hold those settings fixed with
`8fc38e2`, recording history only on shortlist steps. Both optimized
and sanitized C++ checks repeated every baseline advance through
220 cycles, then continued until the first cursor reached 399.

| Essay | Changes, hits gained / lost | Commits / cycles before → after | Gross yield gain | Time available per cycle |
|---|---:|---:|---:|---:|
| Printing press | 21, 6 / 6 | 1,561 / 230 → 1,558 / 229 | +0.244% | 72 µs |
| Lighthouse | 23, 4 / 2 | 1,561 / 238 → 1,571 / 239 | +0.220% | 65 µs |

Continuing each slot to 399 saved only two slot steps on each
essay (943 → 941 and 974 → 972). The production screen would need
extra Q6_K scoring of draft candidates, history updates and both
rerankings. Defer live testing given the small number of recoveries.

## Why the later lighthouse cycles take longer

At `bc68b54` the first 96 eight-row lighthouse cycles took about
28.9 ms each, versus 29.7 ms across 220. The [hardware trace](#can-an-eight-row-verifier-skip-expert-work-on-uncertain-proposals)
covered only 12 positions per repetition. Measure the longer interval
in a separate build with `wall_clock64()` markers in the captured
graphs. Record group counts and weight types at each layer. Use 93
markers per cycle for the sparse pass and 433 for the detailed pass.
Neither instrumented build is a throughput result.

Three CTests, the 300-token zero-KL oracle, stalled reader, cancellation,
reuse, swapped histories and mixed slots passed. All nine repetitions
matched 880 frozen slot advances and 1,423 committed IDs. Both captures
contained 660 records; all 26,400 layer counts and type pairs agreed
between captures and repeated across runs. Drop repetition zero. No
timed storage reads or major faults. Optimized and sanitized analyses
agreed.

The reported clock rate of 99,810 kHz gave intervals 59–60.4 µs longer
per cycle than host timing. Both detailed runs exceeded the initial
60 µs tolerance. Dividing the first timed sparse pass's ticks by host
time gave 100,006.81 kHz. Use 100 MHz for attribution; the remaining
three passes then agreed within 2.1 µs per cycle. The device interval
includes gaps between calls and the final asynchronous commit. Host
means were 29.701 ms uninstrumented, 29.964 sparse and 30.644 detailed.
Consecutive markers cost about 2.14 µs each, predicting 0.20 and
0.93 ms overhead versus observed 0.26 and 0.94 ms.

| Sparse timing | Cycles 1–96 | Cycles 97–220 | Change |
|---|---:|---:|---:|
| Expert groups per cycle | 1,348.79 | 1,459.94 | +111.15 |
| Routed projections | 13.216 ms | 14.360 ms | +1.143 ms |
| Other trunk work | 13.046 ms | 13.191 ms | +0.145 ms |
| Target screening and selection | 1.306 ms | 1.457 ms | +0.150 ms |
| Draft | 1.155 ms | 1.183 ms | +0.028 ms |
| Full cycle | 29.140 ms | 30.601 ms | +1.461 ms |

Routed work accounts for 78% of the increase. In the detailed capture
attention grew by 154 µs, explaining the change in other trunk work.
GDN input, recurrence and output together changed by −5 µs. Between
commit and next draft the gap stayed near 2.2 µs.

Price each group at 4,096 native blocks per matrix, including both
gate and up. This counts duplicate groups even when weights hit cache.
Over 220 positions, average the two timed observations per position
before fitting routed duration to logical MB. The sparse fit gave
4.890 µs/MB (Pearson r = 0.970), predicting 1.128 ms from the extra
230.76 MB. The detailed fit gave 4.903 µs/MB (r = 0.970).

| Detailed projection | Logical MB/cycle | ms/cycle | Logical GB/s | Late minus early |
|---|---:|---:|---:|---:|
| Q4_K gate/up | 1,024.38 | 4.996 | 205.0 | +411 µs |
| Q5_K gate/up | 782.98 | 3.748 | 208.9 | +319 µs |
| Q5_K down | 430.28 | 2.034 | 211.5 | +154 µs |
| Q6_K down | 700.67 | 3.153 | 222.2 | +262 µs |

These rates count logical loads and include instrumentation. Measure
the cost of repeated groups before assuming that sharing their loads
can recover the corresponding fraction of the 13.86 ms routed time.

### How much do second expert groups cost?

Replay the [five HTTP captures](../history/24-26-accuracy/phase25-519.md#split-experts-at-eight-rows)
with the `bc68b54` projections. The 471 second groups among 7,049
repeat an average of 199.87 MB of logical weights per cycle. Reading
that volume at 220 GB/s takes 0.91 ms. Test whether the adjacent
groups already reuse most of it. Keep inputs, layer weights and the
upper-bound grid fixed. Time gate/up and down separately over all 40
layers with HIP events, rotating and reversing order over ten rounds.

Three CTests passed; all 300 oracle IDs matched at zero KL and maximum
error. Check all legal maps before timing: every gate/up code and
scale bit matched the recorded down input. Every down value was finite
and matched the adjacent map. For experts used five or six times the
balanced map replaces 4+1 or 4+2 consumers with 3+2 or 3+3.

| Group map | Gate/up ms | Down ms | Total ms | Change from adjacent |
|---|---:|---:|---:|---:|
| Adjacent, as deployed | 7.765 | 5.031 | 12.796 | — |
| Separated as in the old captures | 7.909 | 5.065 | 12.974 | +178 µs |
| Balanced | 7.780 | 5.038 | 12.818 | +22 µs |
| Different expert for every second group (invalid) | 8.223 | 5.336 | 13.560 | +764 µs |
| Omit every second group (invalid) | 7.691 | 4.995 | 12.687 | −109 µs |

All five captures and all ten round means gave the same direction
for each comparison. The last two controls deliberately produce
incorrect results in private buffers. Removing reuse while retaining
the arithmetic cost 764 µs. Skipping even the arithmetic saved just
109 µs. This is consistent with substantial cache reuse. Keep the
current grouping and skip a wider shared reader. The operator replay
omits map construction and has different cache conditions from decode.

## Use the wider shortlist for all three draft rounds

Extend the [two-bit shortlist](#two-bit-shortlisting-for-four-dense-mtp-proposals)
to rounds two and three in a diagnostic build of `c423c9f`. Verify
four rows per slot, commit only the anchor and repeat at 400 positions
per slot. For the chosen ID compute its softmax probability using the
660 Q6_K scores, even when the Q4_0 ranking chose the ID. Check the
bucket and control IDs, finite scores and all reachable target IDs.
The first proposed ID, its probability (within 1e−6), and both initial
target IDs agreed with the earlier eight-row captures at all 3,200
starts. Advancing with just one proposal reproduced all 1,760 counts
from the 220-cycle shortlist runs. Three CTests, 300 oracle tokens
with zero top-k KL and maximum error, cancellation, reuse, swapped
histories and mixed slots passed. Exclude all diagnostic timings.

| Fixed essay, 1,600 starts each | At least one hit, compact → shortlist | At least two | All three |
|---|---:|---:|---:|
| Printing press | 1,128 → 1,150 | 666 → 691 | 382 → 397 |
| Lighthouse | 1,003 → 1,034 | 548 → 584 | 282 → 306 |

Repeat the [next-round decision](#predict-the-value-of-another-draft-round)
with the historical HTTP confidence bins. First assume the separately
measured routing and screening savings add: 35.70 / 35.06 ms at
twelve rows. With 50 µs per round for selection, equal widths gave
estimated gains over the compact eight-row walk of 3.21% on printing
press and 2.62% on lighthouse. Allowing one transfer with a further
150 µs charge for unequal eight-row spans gave 3.38% and 2.38%.

Also try leaving the layout fixed and skipping only the routed
projections of low-value suffix rows. Removing one proposal from the
five eight-row maps saved an average of 456.5 of 6,578 distinct expert
reads, counting each expert once per layer and capture. Credit 0.962 ms
per skipped row in proportion to the 13.861 ms routed measurement,
capped at a quarter of the extra verification time at wider widths.
This extrapolates eight-row reuse to wider tiles. Ignore mask handling
cost. With three rounds available and the same selection charge,
estimated gains became **4.39% / 2.18%**. On lighthouse the rule skipped
165 rows, losing 15 hits. Fitting the confidence bins on the other
essay gave 3.24% / 2.12%. Optimized and ASan/UBSan replays agreed and
checked selected layouts against exhaustive search. Skip masking:
even with this credit it misses the required 3.70% on lighthouse.

### Measure the combined width costs at `6f58c51`

Combine the shortlist on all three rounds with twelve-row expert
routing from `5383abf` and exact wider target screening from `b775123`.
Compare with `bc68b54` in A/B/B/A order on gfx1151, ROCm Clang 22
Release. Use the same native driver for both libraries, 1,024 context,
four slots and 96 cycles per width. After a full warmup at each width,
keep two repetitions per process. All three focused CTests, the
300-token oracle (zero top-k KL and maximum error), cancellation, reuse,
swapped histories and mixed slots passed. Every repetition matched the
frozen greedy prefixes and repeated its build's counts. All 48 timed
repetitions had zero storage reads and major faults.

| Essay | Rows | Commits A / B | Mean ms/cycle A / B | Pooled tok/s A / B | Throughput change by pair |
|---|---:|---:|---:|---:|---:|
| Printing press | 8 | 650 / 663 | 29.153 / 29.079 | 232.25 / 237.50 | +2.11%, +2.42% |
| | 12 | 801 / 811 | 39.020 / 35.513 | 213.83 / 237.88 | +11.00%, +11.49% |
| | 16 | 870 / 890 | 41.706 / 41.294 | 217.30 / 224.51 | +3.10%, +3.54% |
| Lighthouse | 8 | 630 / 642 | 28.865 / 28.980 | 227.35 / 230.77 | +1.46%, +1.54% |
| | 12 | 725 / 757 | 38.706 / 35.597 | 195.12 / 221.52 | +13.61%, +13.45% |
| | 16 | 769 / 812 | 41.299 / 41.099 | 193.96 / 205.80 | +6.01%, +6.21% |

The twelve-row trial's median ms/cycle [range] was 35.515
[35.473–35.549] on printing press and 35.600 [35.536–35.651] on
lighthouse. The latter took 0.53 ms more than estimated by adding the
separate savings. Twelve rows barely beat the trial's eight on printing
press and lost 4.0% on lighthouse. The 230.77 tok/s result covers only
the first 96 native cycles. The [longer run](#native-comparison-at-c423c9f)
of the same eight-row policy reached 219.97 tok/s over 220 cycles.

Eight-row counts matched both advancing replays exactly. At the trial's
actual starts, the forced histories disagreed on 12/384 counts on each
essay at twelve rows and 25/384 and 24/384 at sixteen. Advancing on
the forced histories instead predicted 816 and 763 commits at twelve,
894 and 802 at sixteen. [Speculative predictor keys](#measured-width-costs-and-advancing-replay)
can differ from keys formed after each verified token.

### Reprice automatic widening

Use the paired means above for the corresponding build and essay.
Compare the shortlist walks through position 399 with compact eight-row
walks. As before charge 0.972 ms per discarded round, 50 µs per round
observed for selection and 150 µs extra on unequal eight-row layouts
for KV catch-up. The latter two are assumptions. Fit confidence either
on earlier HTTP captures or on the opposite essay. Optimized and
ASan/UBSan builds agreed.

| Decision | Printing press | Lighthouse |
|---|---:|---:|
| HTTP bins, equal widths | +2.64% | +0.51% |
| HTTP bins, one transfer | +3.09% | +1.68% |
| Other essay, equal widths | +4.24% | +1.24% |
| Other essay, one transfer | +4.27% | +1.79% |

The last rule used 27 layouts on both walks. On lighthouse it took
205 cycles for 1,546 commits and would still need to save 0.61 ms
per cycle to cover the relative gap to 230. Even removing both
assumed charges and recomputing decisions gave at most +2.19% on
lighthouse across these rules.

Test whether including the value of round three in the **first**
decision helps. Group probabilities at 0.50, 0.90 and 0.99. Estimate
prefix survival and next-bin frequencies on the other essay, smoothing
each score sequence with eight observations from the per-round model.
Keep equal widths. Either commit to the width after round one or
recursively price the best stop or continue decision over all 256
next-bin combinations at each of rounds one and two. Only use scores
already computed on the test essay. Check the limiting cases of free
and prohibitively expensive widening.

Deciding once gave +3.39% / +0.03%; reconsidering gave +3.86% / +0.58%.
As a sensitivity check, start the four cursors at offsets 0, 1, 2 and
3 in all 24 orders, matching starts within each comparison. Recursive
gains ranged from +1.94% to +3.62% on printing press and −0.54% to
+1.05% on lighthouse. These reuse the same histories. Keep `6f58c51`
isolated. The width comparison gives no reason to change the scheduler
or to repeat HTTP with the [unconditional shortlist](#changing-http-essays-at-c423c9f).

## Stagger gate and up weight addresses

All 40 pairs of expert matrices in the resident bank have matching
low 21 virtual address bits. Test whether changing the relative
addresses improves the [paired reads](#how-much-do-second-expert-groups-cost)
without changing any instructions. Replay the five HTTP captures on
`bc68b54`, keeping the original gates, inputs, adjacent groups and
grid. Copy four layers of up weights at a time into the same 712 MiB
scratch buffer. Control for the relocation by matching the original
low bits, then set the up address relative to the gate modulo 2 MiB.
Zero reproduces the relocation control. These are virtual addresses;
the experiment cannot identify the physical memory channel mapping.

Three CTests passed and 300 oracle tokens matched with zero top-k KL
and maximum error. Poison outputs and check the 1,600 layer cases
(40 layers × five captures × eight placements) before timing. Every
quantized byte and finite scale bit matched. Rotate and reverse mode
order over eight passes, warming each four-layer group before the
five timed captures. Sum the ten HIP event intervals per capture,
excluding copies. Optimized and sanitized C++ checks agreed on all
3,200 intervals and their order.

| Up placement | Mean ms | Pass median ms [range] | Change vs resident |
|---|---:|---:|---:|
| Resident | 7.777 | 7.778 [7.760–7.793] | — |
| Relocated, original low bits | 7.775 | 7.771 [7.764–7.797] | −2 µs |
| Gate + 0 B | 7.770 | 7.767 [7.760–7.798] | −8 µs |
| Gate + 128 B | 7.719 | 7.717 [7.713–7.740] | −58 µs |
| Gate + 512 B | 7.726 | 7.724 [7.713–7.744] | −51 µs |
| Gate + 2 KiB | 7.708 | 7.703 [7.697–7.746] | −69 µs |
| Gate + 8 KiB | 7.772 | 7.768 [7.760–7.797] | −5 µs |
| Gate + 32 KiB | 7.769 | 7.768 [7.761–7.786] | −8 µs |

The 2 KiB displacement beat both controls in all 40 capture/pass
pairs. Choosing offsets after seeing the results (2 KiB on Q4_K and
128 B on Q5_K) would save 46 + 44 = 90 µs in this replay. Both are
below the 250 µs threshold for changing weight placement. Keep the
contiguous upload. No end-to-end timing was run for this diagnostic.
