# Phase 31: DFlash2 investigation (GUNG-541)

Start at `931a686`. [Phase 30](phase30.md) identified different
constraints: C++ needs about 1.47 ms less per block at 138 blocks,
while scheduling would need about 139 passes at its current mixed
cost per pass. That second budget tightens as passes get more expensive.
Keep the original Q6_K target and exact greedy verification throughout.

## Prediction quality (GUNG-542)

[Conditional survival and bounds](phase31-542.md) separate the
assisted block predictor from MTP fallback. On scheduling, the live
hybrid took 183 passes; assisted drafting throughout with the same
trimming took 159. Full seven-mask walks took 140 at the cost of
445 extra proposals. Knowing the best boundaries in advance still
needs 135 passes with these picks. The largest early loss at full
depth was mask two: 35 misses, 30 with the answer on the shortlist.
First-position assistance already raised mask-one survival from
109/144 to 118/140 on the independent full walks.

### Can an alternative fit within the existing row count?

The two-path diagnostic in GUNG-542 reaches 129 scheduling passes
by verifying a full second path from the runner-up on mask one.
It assumes the second path fits in one traversal. Test a less expensive
variant in CPU replay: on trimmed assisted blocks of depth ≥2, replace
the last proposal with a single alternative at an earlier position.
Pick the earliest minimum gap between the top two adjusted scores.
The alternate can earn one hit at that position, with no descendants.
Follow the resulting starts, including any lost last hit. No labels
are used to select the fork.

| Rule | C++ passes | Scheduling passes |
|---|---:|---:|
| Original | 138 | 159 |
| Always fork mask one | 155 | 183 |
| Smallest gap | 156 | 173 |
| Smallest gap ≤0.25 | 138 | 160 |
| Smallest gap ≤0.50 | 138 | 160 |
| Smallest gap ≤1.00 | 143 | 162 |

The unrestricted minimum-gap fork recovered 22 scheduling hits but
lost 54 at the dropped last position. Instead **add** one runner-up
only to one- or two-proposal blocks (leaving space for the bonus).
Minimum gap gave 133/574 and 154/574 passes/proposals versus
138/552 and 159/522. At the Phase 28 width costs plus 0.47 ms/block
the scheduling saving is just 18 ms before branch bookkeeping. These
are simulations; branch-aware verification and rollback are absent.
Prioritize improving masks two and three over a tree implementation.

## How much vocabulary is needed? (GUNG-543)

Use the [Phase 28](phase28.md) 511 anchors for each request with the
equal-weight first-position MTP score. At every start, follow the
full selector until its first error or the end of the seven masks.
Count how many successful picks would be unavailable under a prefix.
Starts overlap, so one output position can contribute several hits.
The first numeric column instead counts each output position once.

| Request | Output IDs ≥65,536 of 511 | Hits lost at 32K | At 64K | At 128K | Full hits |
|---|---:|---:|---:|---:|---:|
| C++ | 12 | 63 | 36 | 0 | 1,684 |
| Scheduling | 12 | 53 | 35 | 20 | 1,436 |
| Fiction | 19 | 43 | 23 | 1 | 618 |
| French | 87 | 164 | 126 | 90 | 796 |
| Chinese | 370 | 366 | 356 | 32 | 655 |
| JSON | 8 | 42 | 4 | 0 | 1,356 |
| CSV | 13 | 35 | 25 | 0 | 1,472 |
| Tournament | 4 | 66 | 3 | 2 | 1,504 |
| Calendar | 6 | 40 | 15 | 0 | 1,952 |
| Book exchange | 6 | 42 | 13 | 7 | 1,155 |

These are exclusions on the old path. New candidates can alter both
the ranking and verification depth. Restoring every ID in the last
64 committed outputs would cover 20 of 36 excluded C++ hits at 64K,
but none of 35 on scheduling. Even all past outputs cover only eight
of those 35. Avoid a universal vocabulary cutoff.

## Draft projection probes

Use the same seven quantized mask rows on gfx1151. Test full Q6_K,
direct Q6_K prefixes, and the existing solo three-bit screen bank as
a draft ranking probe. For the latter, take the top 16 per 2,048-row
partition per mask, gather Q6_K scores for the retained IDs, then
merge to 16 per mask before MTP assistance. This deliberately simple
gather includes duplicate work between masks. It makes no claim about
the cost of an optimized compact head. The target screen and verification
are unchanged. Disable timed fallback in the scratch build to separate
proposal performance from the change in controller decisions.

The 64K prefix and three-bit probes matched 300 frozen tokens with
zero top-k KL and max error. Both targeted CTests passed. One locked
screen in the order below, 4,096 context, 512 outputs, reset per
request. Every arm matched all 1,024 Phase 26 output IDs. Draft time
is the host interval before verification, including deferred work;
the GPU projection alone is smaller.

| Draft head | C++ passes | Draft ms/pass | C++ tok/s | Scheduling passes | Draft ms/pass | Scheduling tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Full | 138 | 5.211 | 132.65 | 159 | 5.140 | 120.33 |
| 32,768 | 150 | 3.462 | 131.51 | 161 | 3.441 | 127.33 |
| 65,536 | 141 | 3.762 | 136.90 | 160 | 3.707 | 125.94 |
| 131,072 | 138 | 4.276 | 137.27 | 159 | 4.220 | 123.08 |
| Three-bit + Q6_K | 138 | 4.372 | 136.03 | 159 | 4.308 | 123.80 |

In a separate untimed audit, recompute the full head on the identical
mask input at each candidate's own starts. Compare unary winners
and intersection of top-16 sets **before** predecessor and MTP
adjustments. The three-bit probe retained all 966 C++ and 1,113
scheduling winners, but only 14,700/15,456 and 16,998/17,808 top-16
entries. C++ verified 553 proposals versus 552 despite equal pass
counts. The 64K probe retained 98.78% / 98.57% of winners, the 128K
probe 100% / 99.46%. For 32K on C++ an extra 12 passes outweighed
1.75 ms saved per draft. A cheaper head can lose even at high recall.

### Restore timed fallback

Fresh engines, order full / 64K / 128K / three-bit / three-bit /
128K / 64K / full. Same native protocol, all 5,120 IDs matched
each leg. Rates in tok/s; changes use total decode seconds for
equal token counts.

| Draft head | C++ | Scheduling | Focus pair | Six originals | All ten |
|---|---:|---:|---:|---:|---:|
| Full | 132.79 / 132.59 | 123.66 / 123.74 | — | — | — |
| 64K | 137.25 / 136.93 | 124.54 / 123.69 | +1.75% | +0.16% | +0.67% |
| 128K | 137.77 / 138.30 | 124.36 / 124.38 | +2.19% | +0.58% | +0.76% |
| Three-bit + Q6_K | 136.12 / 136.23 | 123.83 / 123.67 | +1.27% | +0.37% | +0.63% |

All arms kept DFlash2 active throughout C++ but exited scheduling
at block three. The 128K C++ result improved 4.03% over full.
The four additions took 17.007 and 16.458 seconds on full versus
16.562 and 16.539 on 128K. The first full leg was slow on all four;
the apparent gain there reversed in the second comparison. On CSV,
128K kept the predictor active 29–30 blocks versus 7–12 on full.
On JSON, 43 versus 37 blocks cost throughput in both pairs. Retain
128K as a comparison for further development. These rates do not
qualify a global cutoff or a lead over Loom.

The C++ GPU trace matched 512 IDs and all 138 blocks. Mean device
ms/block: three-bit projection 0.9345, local top-16 0.1015, index
validation 0.0012, Q6_K gather 0.1020, scatter 0.0023 and final merge
0.0144. Together 1.156 versus 2.015 for projection plus selection
in Phase 30. This covers about 58% of the 1.47 ms C++ budget at
unchanged pass count. The mask network remains worth profiling.

## Switching on the GPU (GUNG-544)

Test [Rescue](phase31-544.md) only after failing the first three-block
check: let the trial reach eight, then charge the last eight blocks
against 9 ms per committed token. Stay disables timed fallback.
Single native runs with identical outputs, scheduling then Chinese:

| Head and policy | Scheduling blocks / passes | tok/s | Chinese blocks / passes | tok/s |
|---|---:|---:|---:|---:|
| Full, Phase 29 | 3 / 183 | 123.83 | 3 / 438 | 63.10 |
| Full, Rescue | 35 / 174 | 124.45 | 8 / 435 | 64.11 |
| Three-bit, Rescue | 35 / 174 | 125.90 | 8 / 435 | 64.21 |
| Full, Stay | 159 / 159 | 119.87 | 272 / 272 | 74.88 |
| Three-bit, Stay | 159 / 159 | 125.69 | 272 / 272 | 78.31 |
| 128K, Stay | 159 / 159 | 124.47 | 272 / 272 | 76.32 |
| 64K, Stay | 160 / 160 | 125.62 | 382 / 383 | 55.63 |

The existing depth test failed as expected when Rescue changed its
three-block exit. Both targeted tests passed with the original policy.
A separate Rescue test checked exit at eight, recovery and a later
slowdown (correcting the test expectation to four slow blocks:
192 ms exceeds 9 × 20 commits). Full Rescue matched the 300-token
oracle with zero top-k KL and max error. The scheduling CPU model
predicted the 35-block exit but overestimated savings: about 21 ms
observed versus 155 ms modeled. A longer trial alone misses the
larger Chinese opportunity.

### Check on additional Chinese requests

Native ABBA: A = assisted full head with Phase 29 fallback,
B = three-bit with Q6_K rescoring and Stay. Same engine configuration
as above. All four runs matched all 2,048 output IDs against the
first A run; the original also matched the prior fixture. The other
three prompts were new. This measures both changes together.

| Request | A tok/s | B tok/s | Passes A → B | Pooled change |
|---|---:|---:|---:|---:|
| Original | 63.29 / 63.21 | 77.38 / 77.33 | 438 → 272 | +22.30% |
| Tides explainer | 79.77 / 82.87 | 84.73 / 86.32 | 295 → 242 | +5.20% |
| Library system | 74.93 / 77.10 | 95.51 / 96.32 | 331 → 215 | +26.20% |
| Clockmaker story | 58.30 / 59.58 | 65.96 / 66.12 | 505 → 328 | +12.06% |

Throughput improved 16.04% pooled, 13.87% on the three new prompts.
A exited at three throughout. Ordinary IDs outside the MTP prefix
occurred 27 / 2 / 27 / 25 times in the first 32 outputs. A high
count signals coverage risk but would miss the tides case. A fixed
9 ms/token cutoff expects 111 tok/s even where MTP manages only
58–83. Test a comparison against predicted local MTP cost using
observed coverage and accepted prefixes. Check unseen multilingual
prompts and the original panel before changing defaults.

These are scratch probes. Keep the [six priorities](../../PLAN.md) and
advance the full-vocabulary compact draft and relative switching
tests together. No production inference changes or new HTTP comparison.
