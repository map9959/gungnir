# Expert bandwidth and predictor state costs

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## Reduce three or four expert consumers together

The two 32-row routed down kernels took 4.01 ms per eight-row cycle
in the four-slot trace. A 2% reduction would save 0.08 ms per cycle.
For three and four consumers, apply the [gate/up reduction](../../history/24-26-accuracy/phase25-519.md)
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
[earlier reader measurements](../../history/22-23-fusion/phase22-476.md). Defer changes
that leave the dense payload unchanged.

### Could lossless code compression remove enough reads?

Price a compact representation that preserves every quantized code,
scale and minimum. Sample 64 consecutive groups of 256 codes from
each quarter of each trunk matrix (MT19937 seed 43802), including
410 dense Q8_0 and 120 routed matrices. The optimized and sanitized
C++ scans agreed on 34,734,080 codes. Weight the results by matrix
size and, for routed weights, the [mean groups per layer](../../history/19-21-projections/phase21-461.md#route-census)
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
alignment. The [changing essay gap](verification-width.md#combined-four-slot-http-check-at-746376c)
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
prefixes](../../history/24-26-accuracy/phase24-506.md#mixed-tail-and-width-costs). Ask for a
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

The [earlier trial](../../history/09-10-baselines/phase9-norm.md) diverged on the printing press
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
1.18 ms/cycle gap. The [earlier overlap test](../../history/19-21-projections/phase21-470.md)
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

---

[Previous: Verification waits and recurrent state reservations](span-reservation.md) · [All chapters](../concurrency.md) · [Next: Projection fusion and short-context attention](short-context.md)
