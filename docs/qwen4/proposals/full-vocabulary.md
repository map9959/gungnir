# Full-vocabulary fallback and timing sensitivity

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Full vocabulary for sequential MTP after frequent exclusions

At `0738177`, the five non-Latin prose requests spent 5.21 s in
drafting over 1,381 passes. In the [forced handoff](switching.md#measured-cost-of-switching-predictors-after-48-blocks),
66 of the first 89 committed IDs on the Moon question were outside
the compact vocabulary. Try switching to sequential MTP after 48
blocks if at least half of commits were excluded. Use the existing
three-bit target filter for proposal ranking and confidence only.
Its 206.60 MB scan costs at least 0.94 ms per step at 220 GB/s,
about 0.59 ms more than the compact head. This avoids the extra
200.5 MiB of [Q4_0 expansion](../../history/22-23-fusion/phase23-497.md).

Against `729399f`, 43 CTests and 300 oracle tokens passed with zero
top-k KL and maximum error. All four native legs reproduced 4,096
IDs and the eight saved texts. The six affected requests switched
at exactly 48 blocks in both candidate legs. The Rust parser and
radio dialogue controls held at 140 and 271 verification passes.

| Verification passes | Control | Full vocabulary |
|---|---:|---:|
| Moon (Chinese) | 257 | 265 |
| Snow (Japanese) | 292 | 315 |
| Paper (Arabic) | 319 | 309 |
| Printing (Chinese) | 272 | 282 |
| Hanok (Korean) | 316 | 321 |
| Housing (Hindi) | 241 | 252 |
| Total | 1,697 | 1,744 |

**Exclude timing.** B1 incurred 61,600 input blocks (31.54 MB)
on these requests. The other legs incurred none, with zero major
faults throughout. Repeat the entire comparison after one warmup
per build. The extra passes could outweigh the cheaper drafting.

### Warmed full-vocabulary MTP (`6a1f48e`)

Recheck the same two builds, including 43 CTests, both prefix
replays, six prefill bounds, oracle and continuation checks,
scheduler and three width-eight repetitions. All passed. After a
full untimed set for each build, all four timed legs reproduced
4,096 IDs and eight texts apiece with zero major faults and zero
input blocks. The six affected requests again switched after 48
blocks and reproduced the pass counts above.

| Native decode | Control tok/s | Full tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Moon | 86.65 | 86.98 | 21 / 23 |
| Snow | 73.01 | 73.82 | 66 / 88 |
| Paper | 69.01 | 77.44 | 802 / 810 |
| Printing | 81.81 | 81.77 | −6 / 0.4 |
| Hanok | 68.90 | 73.02 | 414 / 424 |
| Housing | 91.03 | 92.35 | 77 / 83 |
| All six | 77.47 | 80.31 | 1,374 / 1,428 |

Pooled throughput rose 3.67%. Draft time fell by 1,186 ms and
verification by 87 ms on average despite 47 extra passes. Paper
and Hanok accounted for 87% of the saving. The other four together
improved 0.72%. Confirm over HTTP and compare with newer draft
policies before integration. The three-bit proposal scores change
MTP ranking and confidence; target verification stays unchanged.

### Warmed HTTP comparison of full-vocabulary fallback

Compare `729399f` with `6a1f48e` in ABBA order after an untimed
56-request panel per build. Each of the 224 timed responses matched
the frozen text deltas, prompt lengths and 511 decode tokens. The
same six requests switched after 48 blocks in each candidate leg.
None of the six incurred storage reads or major faults.

| Decode tok/s | Control | Full fallback | Change | Saved ms per pair |
|---|---:|---:|---:|---:|
| Six handoffs | 77.419 | 80.314 | +3.74% | 1,439 / 1,416 |
| Paper and Hanok | 68.930 | 75.159 | +9.04% | 1,231 / 1,227 |
| Other four handoffs | 82.499 | 83.165 | +0.81% | 208 / 189 |
| Original code | 131.378 | 131.449 | +0.05% | 17 / 4 |
| Original tables | 192.812 | 192.844 | +0.02% | 4 / 1 |
| Original 50 | 110.551 | 111.282 | +0.66% | 1,604 / 1,431 |
| All 56 | 115.333 | 116.042 | +0.62% | 1,604 / 1,430 |

The six switched requests accounted for 94% of the saving on the
original 50. Five improved twice; printing was flat (−0.002%).
Paper and Hanok accounted for 86% of the six-request saving. The
six took 1,744 rather than 1,697 passes, saving 1,183 ms of draft
time and 116 ms of verification on average.

The priority queue and recipe-card plan switched one and five
blocks earlier in A1 than in the other legs. Omitting both leaves
a 0.68% gain on 48 prompts. The only reads were 598,016 bytes in
A1 on requests 11, 16 and 19. Omitting all three leaves a 0.68%
gain on 47 prompts. All legs had zero major faults.

`5edcbac` combines this change with `93561b5` for testing. Only
the compact head receives the recent-ID upload. The full head
already scores those IDs. Keep the 0.4 sequential confidence
threshold and check the interaction with six-bit drafting before
integration. The isolated improvements cannot be added together.

### Full fallback with six-bit drafting

Warm both builds on the same native requests before each A/B/B/A
comparison. All timed legs had zero major faults or input blocks.
Both builds in each comparison matched the frozen IDs and texts.

* `93561b5` vs `5edcbac`, eight requests. The six handoffs improved
  78.669→80.736 tok/s, saving 987/1,009 ms despite 1,696→1,743
  passes. Paper and Hanok saved 722/724 and 341/343 ms. Moon and
  Printing lost 70/67 and 46/51 ms.
* `5edcbac` vs `9575a1a`, 27 requests. Requiring 0.9 joint confidence
  for the third compact proposal saved 788/778 ms (+0.53%). Among
  21 compact requests, 18 improved twice (+0.72% pooled). All six
  full handoffs preserved their proposal and pass counts (−0.007%).

Each build below reproduced all 200 frozen natural answers, stops
and usage (87,513 inputs and 8,282 outputs). The third adds inactive
range filtering to the second.

| Build | Passes | Proposals | Accepted | Passes on 138 matching answers |
|---|---:|---:|---:|---:|
| `5edcbac` | 2,448 | 8,168 | 5,707 | 514 |
| `9575a1a` | 2,461 | 8,074 | 5,691 | 514 |
| `30d5b7a` | 2,461 | 8,074 | 5,691 | 514 |

The compact confidence change needed 13 additional passes across
eight natural answers, all in requests 182–199. Those eight used
640→653 passes and 1,338→1,302 proposals. Another nine kept all
659 passes and used 1,371→1,313 proposals. The remaining 183 kept
their counts. The inactive ranges left each request's counts unchanged.
These single runs check correctness. In a warmed completion comparison,
track both affected groups, the full 200 and the 138 identical answers.
None of the 17 changed requests is among the 138.

### Completion with the compact third-step confidence check

Compare `5edcbac` (A) and `9575a1a` (B) in A/B/B/A order after one
untimed 200-request panel per build. All 1,200 replies reproduced
the frozen text, stop and usage. Each server allocated 25.33 GiB.
All four timed legs reproduced the per-request counts above. Only
request 47 in the A warmup differed from its previous counts.

| Natural answers | A seconds | B seconds | Saved ms by pair |
|---|---:|---:|---:|
| Eight with extra passes | 14.565 | 14.636 | −70 / −72 |
| Nine with fewer proposals at the same pass count | 14.949 | 14.770 | 178 / 179 |
| Other 183 | 66.948 | 66.990 | −60 / −24 |
| All 200 | 96.461 | 96.396 | 48 / 83 |
| 138 identical across engines | 46.347 | 46.454 | −121 / −94 |

On the eight, saving 68 ms in drafting cost 139 ms in verification.
On the nine, drafting and verification saved 85 and 92 ms respectively.
All nine finished sooner in both pairs. Together the 17 saved 108 ms
on average. None incurred storage reads. No major faults occurred.
Timed reads totaled 176/0/144/0 KiB, all on requests 1–10. Excluding
those requests leaves a 78 ms mean saving on 190 answers and a 95 ms
loss on the 129 remaining identical answers.

The 138 kept the same per-request pass, proposal and acceptance counts.
Requests 5, 12 and 29 account for 70 ms of their 108 ms mean slowdown.
Each had one B verification time 28–60 ms above its other three
measurements. Retain all timings. The small full-panel gain (0.068%)
coexists with a 0.232% loss on the shared answers. Recheck completion
against Loom on the integrated build before claiming the earlier
latency advantage still holds.

### Warmed HTTP fallback with six-bit drafting

Compare `93561b5` (A) with `5edcbac` (B) on the full 56 after
one untimed panel per build. All 336 replies matched the saved
text deltas. All requests had zero storage reads and major faults
in prefill and decode. Both servers allocated 24.88 GiB. The six
handoffs occurred at 48 blocks in both B legs. The original 50
measured 112.297 / 112.709 / 112.739 / 112.278 tok/s in A/B/B/A
order. The untimed panels reached 112.319 / 112.756.

| HTTP decode | A tok/s | B tok/s | Saved ms by pair |
|---|---:|---:|---:|
| Paper and Hanok | 70.039 | 75.580 | 1,069 / 1,070 |
| Other four handoffs | 83.658 | 83.486 | −64 / −37 |
| All six handoffs | 78.566 | 80.673 | 1,005 / 1,034 |
| Original 44 without these handoffs | 119.268 | 119.181 | −174 / −103 |
| Original code | 135.456 | 135.377 | −15 / −7 |
| Original tables | 196.208 | 196.152 | −6 / −1 |
| Original 50 | 112.287 | 112.724 | 831 / 931 |
| All 56 | 117.111 | 117.534 | 820 / 938 |

The six switched requests used 1,696→1,743 passes and 3,339→2,837
proposals. Drafting saved 803 ms and verification 86 ms on average.
Snow and Housing improved twice. Moon lost 62/56 ms and Printing
41/49 ms. Without Paper and Hanok, the remaining 48 slowed by
0.089%. The gain on 50 (+0.389%) depends on the workload mix.
Among the other 44, requests 6 and 10 varied in block count.
Excluding those two leaves a 0.416% gain on 48.

With compact confidence enabled, check whether skipping inactive
ranges recovers the losses on Moon and Printing. Compare `be6b126`
with `e905d06` to measure the full handoff and range filtering
together. Both include wider verification. The integrated result
against Loom still needs a matched comparison.

### Interrupted compact-confidence warmup

The first `5edcbac` warmup before comparing with `9575a1a` read
37.65 MB in prefill and 755.84 MB in decode. Four major decode
faults occurred on requests 13 and 14. All 56 replies matched the
saved text. The run stopped before warming the second build.
Exclude it from timing and repeat with two complete untimed panels
per build. Require zero storage reads and major faults across both
prefill and decode in every timed leg.

The interruption matters for which predictor runs. Compared with
the zero-read warmup of **the same build** above, eight replies
used fewer DFlash2 blocks. The full 56 took 10,639 instead of 10,605
passes. Priority queue alone took 189 instead of 173, with DFlash2
covering 169 instead of 510 positions. This is consistent with the
elapsed-time fallback, but the runs do not isolate the cause.

As a separate check, compare the two `93561b5` legs of
[the matched six-bit run](../comparison/draft-precision.md#fixed-work-with-six-bit-drafting-at-93561b5)
with both warmed `93561b5` legs above. Only requests 6, 10, 16
and 36 varied in passes or proposals. Priority queue kept 173 passes
and 503 proposals in all four, including the matched leg with
20.95 MB of decode reads on that reply. Keep the existing fallback
rule. Read volume alone does not predict a change of strategy.

---

[Previous: Sequential MTP and third-step confidence](confidence.md) · [All chapters](../proposals.md) · [Next: Inactive MTP ranges and fallback with wider forecasts](inactive-ranges.md)
