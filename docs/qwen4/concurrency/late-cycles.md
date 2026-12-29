# Late-cycle costs, adaptive width and weight placement

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## Why the later lighthouse cycles take longer

At `bc68b54` the first 96 eight-row lighthouse cycles took about
28.9 ms each, versus 29.7 ms across 220. The [hardware trace](span-reservation.md#can-an-eight-row-verifier-skip-expert-work-on-uncertain-proposals)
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

Replay the [five HTTP captures](../../history/24-26-accuracy/phase25-519.md#split-experts-at-eight-rows)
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

Extend the [two-bit shortlist](shortlist.md#two-bit-shortlisting-for-four-dense-mtp-proposals)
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

Repeat the [next-round decision](overlap.md#predict-the-value-of-another-draft-round)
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
the first 96 native cycles. The [longer run](shortlist.md#native-comparison-at-c423c9f)
of the same eight-row policy reached 219.97 tok/s over 220 cycles.

Eight-row counts matched both advancing replays exactly. At the trial's
actual starts, the forced histories disagreed on 12/384 counts on each
essay at twelve rows and 25/384 and 24/384 at sixteen. Advancing on
the forced histories instead predicted 816 and 763 commits at twelve,
894 and 802 at sixteen. [Speculative predictor keys](verification-width.md#measured-width-costs-and-advancing-replay)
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
or to repeat HTTP with the [unconditional shortlist](shortlist.md#changing-http-essays-at-c423c9f).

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

---

[Previous: Coding regressions and conditional shortlisting](conditional-shortlist.md) · [All chapters](../concurrency.md)
