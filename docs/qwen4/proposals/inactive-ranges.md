# Inactive MTP ranges and fallback with wider forecasts

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Inactive ID ranges after the switch

The [full-vocabulary fallback trial](full-vocabulary.md#full-vocabulary-for-sequential-mtp-after-frequent-exclusions)
identified six requests that switched from DFlash2 to sequential MTP.

On the two Chinese requests, the first 90 and 97 outputs through
the handoff bonus contained 44 and 39 IDs in `[98304,147456)`
and none in `[147456,245760)`. Arabic and Hindi had 60 and 83
in the latter range and none in the former. The unused ranges
stayed empty through all 512 outputs. Japanese and Korean used
both ranges before switching.

Try skipping the unused range in sequential MTP when the other
has at least 32 observations. Save 81.79 or 40.89 MB per step
(0.37 or 0.19 ms at 220 GB/s). Restore full scoring on the first
verified ID in the omitted range. Check graph reuse, stale scores
and the effect of removing probability mass on predictor depth.

## Native comparison of inactive MTP ranges

`9d1551b` includes the verified bonus in the handoff history. Changing
the omitted range invalidates the cached draft graphs. Mask skipped
logits before computing the winner and probability. A GPU test
starts with stale positive logits and checks both ranges, full
scoring, the winner, probability and output guard. Target verification
still uses the whole vocabulary.

All 43 CTests, the 300-token oracle, 47 exact sweep rows, both prefix
replays, six multi-prefill bounds, scheduler checks and three width-eight
repetitions passed. Compare against `6a1f48e` after a full untimed leg
per build. Each timed leg matched 4,096 IDs and eight saved texts,
with zero major faults and zero input blocks.

| Native decode | Full fallback tok/s | Skip inactive range tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Moon | 87.12 | 90.22 | 205 / 198 |
| Paper | 77.72 | 78.67 | 79 / 80 |
| Printing | 82.06 | 84.62 | 190 / 186 |
| Housing | 92.62 | 94.35 | 99 / 104 |
| Four eligible | 84.52 | 86.56 | 573 / 569 |
| All six handoffs | 80.55 | 81.79 | 572 / 589 |

All four eligible requests improved twice (+2.42% pooled). Moon and
Housing each saved one pass. Snow and Hanok used both ranges, and
neither control changed pass count. Across all six handoffs, passes
fell from 1,744 to 1,742 and proposals rose from 2,836 to 2,841.
Draft time fell 530 ms and verification fell 48 ms on average.

The combined candidate `30d5b7a` retains `9575a1a`'s compact-only
recent-ID upload and third-step confidence rule. Optimized and
sanitized CPU tests agreed on the saved histories and 50,000
randomized histories, including reopening a range on a verified hit.

## Combined native comparison of inactive MTP ranges

Warm `9575a1a` (A) and `30d5b7a` (B) on all eight requests, then
run B/A/A/B. Both passed the GPU checks above and 104 prefill seeds.
Every leg matched all 4,096 saved IDs and eight decoded texts. The
B warmup incurred 16 input blocks. Timed legs incurred no input
blocks or major faults. Both builds repeated the same handoff
positions, including 83 advances for Hanok with six-bit drafting.

| Native decode | A tok/s | B tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Four eligible | 84.651 | 86.795 | 598 / 595 |
| Two using both ranges | 73.847 | 73.984 | 30 / 22 |
| All six handoffs | 80.715 | 82.059 | 627 / 617 |
| Two controls without full fallback | 111.868 | 112.092 | 19 / 17 |

All four eligible requests improved twice (+2.53% pooled). Moon and
Housing saved one pass each. The four used 1,108→1,106 passes and
1,886→1,891 proposals. Drafting saved 535 ms and verification 58 ms
on average. The other four requests kept their counts and gained
about 0.2%, so some of the timing difference extends beyond the
filter. Require a warmed reverse-order HTTP comparison on the full
panel before integrating.

## Warmed HTTP comparison of inactive MTP ranges

Warm `6a1f48e` (A) and `9d1551b` (B) on all 56 prompts before
A/B/B/A. Each of the 112 warmup and 224 timed responses reproduced
the frozen output. All timed requests had zero major faults. Only
request 6 in B1 read from storage (53,248 bytes during decode).

| HTTP decode | Full fallback tok/s | Skip inactive range tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Four eligible | 84.469 | 86.534 | 582 / 573 |
| All six handoffs | 80.522 | 81.788 | 594 / 586 |
| Other 46 original prompts | 114.892 | 114.948 | 93 / 105 |
| Original 50 | 111.674 | 112.005 | 675 / 678 |
| All 56 | 116.446 | 116.768 | 671 / 682 |

All four eligible prompts improved twice. They accounted for 85%
of the time saved on the original 50. Each leg switched at the same
output positions on the six handoffs. Moon and Housing saved one pass
each, as in native generation. Mean draft time on the four fell 543 ms.
Excluding request 6 leaves a 0.31% improvement on the other 49.

The two timed B legs reached **112.0057 and 112.0048 tok/s** on the
original 50. Summing `511 / decode_tps` per prompt puts them just
11.6 and 9.8 ms under the 228.125 s budget. The untimed first panel
on B reached 111.894 tok/s. This is a warmed, isolated comparison
between Gungnir builds. Confirm the integrated build against Loom
before claiming repeatable performance at 112.

## Inactive MTP ranges with six-bit drafting over HTTP

Compare `9575a1a` (A) and `30d5b7a` (B) in B/A/A/B order after
one full warmup on each build. All 336 replies matched the saved
text. Both servers allocated 24.88 GiB. As in the native comparison,
all six full-vocabulary handoffs occurred after 48 blocks at the same
positions. The four eligible requests took 1,108→1,106 passes with
1,886→1,891 proposals. All four improved in both pairs, saving
540 ms of drafting and 41 ms of verification on average.

| HTTP decode | A tok/s | B tok/s | Saved ms by pair |
|---|---:|---:|---:|
| Moon | 87.275 | 90.379 | 211 / 191 |
| Paper | 77.787 | 78.738 | 82 / 77 |
| Printing | 82.038 | 84.701 | 195 / 196 |
| Housing | 92.688 | 94.501 | 105 / 106 |
| Four eligible | 84.581 | 86.668 | 594 / 570 |
| All six handoffs | 80.666 | 81.946 | 604 / 583 |
| Original 50 | 113.113 | 113.463 | 740 / 652 |
| All 56 | 117.889 | 118.247 | 809 / 660 |

No major faults occurred. The timed legs read 48, 300, 112 and
40 KiB in decode and zero in prefill. The only reads were on
requests 6 and 10, which also varied in handoff position. Excluding
both from all four legs leaves 113.495→113.857 tok/s (+0.319%),
saving 655 and 719 ms. The four eligible requests had no timed reads.

The original 50 reached 113.4682 and 113.4579 tok/s on B. Both
controls also exceeded 112. This supports keeping the range filter
with full fallback for integrated testing. The control here already
includes full fallback, so the gains on Moon and Printing do not
establish the net effect against `88933ff`. Verify that
comparison separately before adoption.

## Net effect of full fallback with wider forecasts

Compare `be6b126` (A) with `e905d06` (B). Both include the same
bounded numeric forecasts. B adds full-vocabulary MTP after frequent
compact exclusions and skips an inactive range where eligible.
Both passed all 43 CTests, the oracle, sweeps, cancellation, reuse
and nine context runs. At 25.34 GiB, B matched A on all 200 frozen
replies, stops, usage and per-request pass, proposal and acceptance
counts. B read 241,664 bytes in that run. Use it for correctness only.

Run two warmups, then B/A/A/B on the six handoffs and two controls.
All six legs reproduced 4,096 IDs each. The first A warmup incurred
three major faults and switched the Rust control after 48 blocks.
Every timed leg kept Rust on DFlash2 for 140 passes and had zero
reads and major faults. Both timed legs of each build repeated all
pass and proposal counts. B switched after 48 blocks at positions
89, 86, 80, 96, 83 and 110 on the six handoffs.

| Native decode | A tok/s | B tok/s | Saved ms by pair |
|---|---:|---:|---:|
| Moon | 87.830 | 90.469 | 146 / 193 |
| Snow | 73.713 | 73.871 | 52 / −23 |
| Paper | 70.128 | 78.889 | 810 / 808 |
| Printing | 82.377 | 84.820 | 207 / 150 |
| Hanok | 70.157 | 73.682 | 350 / 347 |
| Housing | 92.502 | 94.629 | 126 / 122 |
| All six handoffs | 78.519 | 81.972 | 1,693 / 1,597 |
| Two controls | 112.009 | 111.826 | −35 / 5 |

The six handoffs gained 4.40% despite taking 1,741 versus 1,696
passes. Mean drafting and verification time fell by 1,354 and
167 ms. Paper and Hanok accounted for most of the improvement.
Moon and Printing together saved 354 and 343 ms: 458 ms less
drafting outweighed 148 ms more verification on average. Confirm
the net result on the complete HTTP panel.

## HTTP confirmation of full fallback with wider forecasts

Compare `be6b126` (A) and `e905d06` (B) over HTTP at 4,096 context.
Warm both with 56 requests each, then run B1/A1/A2/B2. All 336
responses reproduced the frozen content deltas. Every leg had
3,489 input and 28,672 output tokens, with 511 decode commitments
per request. The six handoffs repeated the native block, advance
and pass counts in both pairs.

| HTTP decode | A tok/s | B tok/s | Saved ms by pair |
|---|---:|---:|---:|
| Moon | 88.224 | 90.368 | 141 / 134 |
| Snow | 73.792 | 74.195 | 38 / 37 |
| Paper | 69.978 | 78.847 | 815 / 827 |
| Printing | 82.696 | 84.696 | 143 / 149 |
| Hanok | 70.096 | 73.565 | 346 / 342 |
| Housing | 92.384 | 94.577 | 128 / 128 |
| Six handoffs | 78.575 | 81.967 | 1,612 / 1,617 |
| Other 44 | 120.301 | 120.330 | −100 / 192 |
| Original 50 | 113.094 | 113.931 | 1,512 / 1,809 |
| All 56 | 118.364 | 119.179 | 1,496 / 1,809 |

The six gained 4.32%. Drafting saved 1,353 ms per leg and
verification saved 139 ms despite 45 extra passes. Moon and
Printing together gained 2.43%. Original code and tables had
unchanged pass counts (786 and 444) and split by pair: 135.520
versus 135.430 and 204.993 versus 204.568 tok/s.

The strict zero-read check failed. Across prefill and decode the
timed legs read 344/132/268/0 KiB in execution order with zero
major faults. Moon and Paper each read 4 KiB in A2. Exclude all
16 original requests with any reads in any leg: the remaining
34 gained 0.45%, saving 679/658 ms. The four remaining handoffs
saved 655/656 ms. The other 30 were flat (+0.01%). Thus the
fallback gain persists without the affected requests. Do not
attribute the small code or table differences to this change.

The original 50 reached 113.886 and 113.977 tok/s on B versus
113.123 and 113.065 on A. Carry B forward for the combined test
against Loom. These HTTP legs compare two Gungnir builds.

---

[Previous: Full-vocabulary fallback and timing sensitivity](full-vocabulary.md) · [All chapters](../proposals.md) · [Next: DFlash2 vocabulary coverage and final verification depth](draft-coverage.md)
