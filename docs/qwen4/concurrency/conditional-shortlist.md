# Coding regressions and conditional shortlisting

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## Why additional code lost wide passes

The [unconditional shortlist](shortlist.md#changing-http-essays-at-c423c9f)
increased essay throughput but slowed the additional coding prompts.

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

## Conditional shortlist at `8fc38e2`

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

## Changing HTTP essays at `8fc38e2`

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

## Use earlier target and draft score differences

The [calibration test](proposal-reuse.md#adjust-mtp-scores-from-previous-prediction-errors)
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

---

[Previous: Two-bit shortlisting and early rejection](shortlist.md) · [All chapters](../concurrency.md) · [Next: Late-cycle costs, adaptive width and weight placement](late-cycles.md)
