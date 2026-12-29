# Proposal reuse, reranking and paired recurrence

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## Reusing predictions after an MTP miss

The [earlier lighthouse replay](../../history/24-26-accuracy/phase24-506.md#replay-with-changing-cycle-starts)
considered the target prediction made on a rejected draft row.
Check a second possibility on the [two fixed essay histories](expert-traffic.md#rescore-compact-mtp-candidates-at-width-eight):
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
on the [two fixed histories](expert-traffic.md#rescore-compact-mtp-candidates-at-width-eight)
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

The [four-stream HTTP comparison](span-reservation.md#integrated-span-reservation-bef330f)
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

The [earlier row transfer](../../history/22-23-fusion/phase23-494.md) paid for a second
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

The [correction dictionary](../../history/22-23-fusion/phase23-494.md#proposal-replay) replaced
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

---

[Previous: Projection fusion and short-context attention](short-context.md) · [All chapters](../concurrency.md) · [Next: Vocabulary coverage and verification width](verification-width.md)
