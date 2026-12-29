# Phase 27: adaptive deep speculation (GUNG-530)

**Decision:** Keep adaptive verification as an explicit DFlash2 option.
It improved throughput 8.40% against the previous hybrid on the
six-prompt panel but tied sequential MTP and used 0.573 GiB more.
For general solo workloads, prefer the simpler sequential MTP option.
No change to the default drafter, C4 or numerical thresholds.

Start at `6d5cfa4`, original Qwen4-35B-A3B-UD-Q4_K_XL, gfx1151,
FP16 KV, 65,536 MTP draft rows plus controls. [Phase 26](../24-26-accuracy/phase26.md)
found the largest gaps on C++ and museum scheduling. The same-device
Loom comparison gained 10.63% and 20.84% switching from depth-three
MTP to automatic drafting with a seven-token cap. That comparison
changes both draft model and maximum depth.

| Ticket | Investigation |
|---|---|
| [GUNG-531](phase27-531.md) | Gated four-step tail: C++ −1.85%, scheduling +2.50%, combined +0.32%. Keep sequential MTP unchanged. |
| [GUNG-532](phase27-532.md) | Group historical value reads and cache the top-16 input scores. Paired 128-output C++ and scheduling improved 0.96% and 1.05%. |
| GUNG-533 | Spend target rows according to selector confidence. Compare the combined engine on varied prompts. |

## Verification budget

The [existing hybrid](../09-10-baselines/phase9-hybrid-int.md) computes all seven mask
rows. At the first mismatch every later proposal is discarded. The
selector already scores 16 candidates conditional on the previous
winner. Estimate the winning probability by normalizing those scores
and multiply along the proposed path. This omits the rest of the
vocabulary and is a heuristic. Only the original target can accept a
token. Retain the first proposal and test truncating the prefix when
the running product falls below 0.35. Respect the requested depth,
output and context limits, and fill both histories only for commits.

Compare with fixed-depth hybrid and the stronger [sequential MTP
option](../24-26-accuracy/phase26.md#confidence-on-varied-short-prompts). The DFlash2
path pays for a second target-head read, tap capture and warming both
predictors. An improvement over fixed hybrid alone cannot justify
changing the MTP default.

### Initial screen

The selector test checks unchanged IDs and compares the conditional
probabilities against a CPU softmax over all 16 candidates. It and
`qwen4-depth` passed, as did 300/300 frozen essay tokens with zero
prompt-final top-k KL and maximum error. One warmup and one measured
256-output generation per prompt, same library and Q8_0 DFlash2 model:

| Prompt | Depth | Cycles | Accepted / verified | tok/s |
|---|---|---:|---:|---:|
| C++ | Fixed 7 | 71 | 184 / 487 | 111.70 |
| C++ | Joint 0.35 | 75 | 180 / 309 | 118.03 |
| Scheduling | Fixed 7 | 66 | 189 / 455 | 119.11 |
| Scheduling | Joint 0.35 | 72 | 183 / 267 | 125.40 |

For C++, the timed verification intervals averaged 20.86 ms for
three proposals, 24.72 for four, 26.68 for five, 28.14 for six and
27.17 for seven. The scheduling probe showed the same jump after
three. Check whether restricting full blocks to depths 1/2/3/7 and
using the existing exact narrow target screen compensates for the
additional passes. These probes do not establish a paired win.

### Full-block replay

Disable the switch to MTP in a scratch run and record selector
probabilities before target verification. All 3,072 greedy IDs matched
the Phase 26 no-confidence panel. For each observed anchor, truncate
the matching prefix at the proposed limit. Count the anchor itself.
This does not replay subsequent anchors after a shortened hit.

| Prompt | Blocks | Seven hits | Commits capped at 3 | Joint .15 | Joint .35 | Each .65 |
|---|---:|---:|---:|---:|---:|---:|
| C++ | 134 | 18 | 382 | 508 | 470 | 453 |
| Scheduling | 144 | 11 | 394 | 501 | 455 | 429 |
| Fiction | 259 | 1 | 487 | 504 | 479 | 462 |
| French | 223 | 1 | 482 | 503 | 482 | 455 |
| Chinese | 281 | 3 | 491 | 504 | 488 | 475 |
| JSON | 200 | 23 | 396 | 507 | 500 | 493 |

Full verification commits 511 per prompt after the initial token.
“Each” stops at the first subsequent conditional probability below
0.65. Joint .35 verifies 4.07 proposals per C++ block and 3.22 per
scheduling block, versus 5.43 and 4.56 at .15. On full blocks, among
all positions with joint score below .2 only 1.58% survived; at
.2–.4, 14.69% survived. Count positions after the first miss as
unreachable. A successful proposal late in the block requires all
previous proposals to match too.

Summing joint probabilities for positions 4–7 estimates additional
commits beyond depth three. Grouped by this sum, the observed extra
accepts per block were 0.033 below 0.5 (844 blocks), 0.307 at 0.5–1
(176), 0.724 at 1–1.5 (76) and 1.059 at 1.5–2 (51). With a 6–7 ms
increment and 120 tok/s baseline, a full block needs about 0.8
additional tokens. Test a 1.5 cutoff to account for overconfidence.

### Six-prompt screen

One reset per prompt, 4,096 context, 512 outputs, request statistics on.
All three runs matched the 3,072 reference IDs. “Restricted” shortens
a four-proposal choice to three and rounds five or six up to seven
when seven are available. It also enables the exact narrow screen
at one to four target rows. The other arms retain dense scoring.
All three retain the original switch to MTP. Rates are tok/s.

| Request | Fixed hybrid | Joint .35 | Restricted |
|---|---:|---:|---:|
| C++ | 115.80 | 124.44 | 122.98 |
| Scheduling | 107.21 | 110.45 | 117.66 |
| Fiction | 84.24 | 87.11 | 89.16 |
| French | 86.67 | 87.03 | 89.79 |
| Chinese | 60.86 | 61.47 | 61.80 |
| JSON | 97.34 | 102.74 | 106.15 |

The restricted policy took 193 scheduling cycles versus 144 fixed.
For the full-depth diagnostic the first 20 blocks committed 3.80 tokens
per pass versus 2.95 over blocks 121–140. The shorter 256-output result
overstates sustained performance. These single runs mix graph capture
and execution and do not isolate the effect of the narrow screen.

With one identical warmup, restricted verification reached 126.42
and 121.92 tok/s respectively. C++ used DFlash2 the entire time.
Scheduling switched permanently to MTP after four blocks, with four
accepts from 15 verified proposals. Only one block had access to all
seven positions. A threshold based on total accepts per cycle can
penalize a policy for withholding proposals.

### Estimated benefit of the last four positions

For proposals two and three, keep a joint score of at least .32.
Take all seven only if available and the summed joint scores at
positions four through seven reach 1.5. Retain the narrow exact
target screen and use sequential .4 MTP after the original fallback.
Do not feed seven-row observations into the three-step MTP policy.
The confidence calculation reuses the normalized mask buffer after
its last read and copies seven floats before the existing sync.

Compare with a more permissive policy: lower 1.5 to 1.1 and allow
up to 12 probation cycles, still stopping early for sustained low
acceptance. Same one-pass protocol as above; all 3,072 IDs matched
in each arm. Neither includes the GUNG-532 changes.

| Prompt | 1.5 tok/s | Extended tok/s | Cycles | Verified proposals |
|---|---:|---:|---:|---:|
| C++ | 125.74 | 126.50 | 144 → 140 | 566 → 622 |
| Scheduling | 121.96 | 114.58 | 185 → 162 | 500 → 574 |
| Fiction | 91.94 | 92.62 | 257 → 258 | 509 → 510 |
| French | 90.50 | 90.20 | 261 → 265 | 553 → 559 |
| Chinese | 63.04 | 62.88 | 439 → 436 | 291 → 292 |
| JSON | 106.67 | 107.80 | 217 → 217 | 486 → 490 |

Reject the extended policy. Scheduling saved 23 passes but paid for
74 more verified proposals and more expensive block prediction.
Revisit if the cost of a seven-row proposal falls substantially.

## Combined qualification

Use `GUNGNIR_ADAPTIVE_DFLASH2=1` at engine creation with `--mode m4
--dflash2 "$DRAFT" --depth 7 --draft-vocab 65536`, the Q8_0 drafter,
original Q6_K target head, one stream and the default probability floor.
This combines GUNG-532 with the 1.5 tail threshold, sequential MTP
fallback and the optional narrow target screen. The existing cap and
reserve checks apply. The screen can be disabled independently with
`GUNGNIR_EXPERIMENTAL_TARGET_SCREEN=0`. Prompts of 8,192 tokens or more
skip block drafting as before.

Release on gfx1151. Rebuilt `dflash2-kernels` and `qwen4-depth` passed,
including the conditional scores, ID ties, partial partitions, invalid
confidence, limit and tail boundaries. The CPU depth test also passed
with address and undefined-behavior sanitizers. The separate expanded
rollback test covered all eight commit lengths. The combined engine
matched 300 essay, 128 code, 128 reasoning, 128 JSON and 32 long
oracle tokens, with zero prompt-final top-k KL and max error. The
long oracle required `--ctx 17408`; the default 8,448 rejected its
prompt before evaluation. Native 512-output replays matched all 3,072
Phase 26 IDs. No independent numerical parity claim.

Run the [Phase 26 client](../24-26-accuracy/phase26.md#additional-http-comparison) with
fresh servers, 4,096 context, temperature zero, thinking disabled,
one essay warmup per leg. A = Phase 26 depth-seven hybrid, B = combined
adaptive hybrid, M = depth-three MTP with `GUNGNIR_BUDGET_DRAFT=2`.
Order A1 B1 M1 M2 B2 A2 under the benchmark lock. All 36 requests
reported 512 tokens on the first try. Rates in tok/s; relative changes
compare two-leg means.

| Prompt | A1 / A2 | B1 / B2 | M1 / M2 | B vs A | B vs M |
|---|---:|---:|---:|---:|---:|
| C++ | 115.71 / 115.66 | 131.44 / 129.52 | 129.97 / 129.95 | +12.79% | +0.40% |
| Scheduling | 106.76 / 106.28 | 123.08 / 122.25 | 124.76 / 124.80 | +15.16% | −1.69% |
| Fiction | 86.73 / 86.66 | 94.42 / 94.47 | 93.25 / 94.27 | +8.94% | +0.73% |
| French | 88.05 / 87.97 | 92.38 / 92.35 | 92.32 / 93.21 | +4.95% | −0.43% |
| Chinese | 61.26 / 61.24 | 63.72 / 63.71 | 62.57 / 63.26 | +4.02% | +1.27% |
| JSON | 98.64 / 98.57 | 108.18 / 108.11 | 109.40 / 109.92 | +9.67% | −1.38% |

Summed decode times in execution order were 34.4199, 31.7257,
31.8809, 31.6562, 31.8151 and 34.4592 seconds. Equal token totals
give B **+8.40% vs A and −0.006% vs M**. Peak sampled device-wide
VRAM plus GTT was 25.791 / 25.985 / 25.412 GiB for A / B / M.
The C++ advantage over M changed sign between pairs. The scheduling
loss persisted in both. Both configurations still trail the earlier
[Loom automatic results](../24-26-accuracy/phase26.md#phase-25-engine-client-0e82fb1)
of 139.99 and 163.33 tok/s respectively. Those are historical controls
on the same device, not additional legs in this comparison.

## First rejection in each full-depth block

Replay the full-block diagnostic on C++ and scheduling, without early
MTP fallback. Capture the 16 unary candidates at the first mismatch
and locate the verified target winner. Ignore later positions because
they condition on a rejected prefix. All 1,024 emitted IDs matched.

| Prompt | Rejections | Absent | Rank 1 | Ranks 2–3 | Ranks 4–16 |
|---|---:|---:|---:|---:|---:|
| C++ | 115 | 29 | 8 | 42 | 36 |
| Scheduling | 132 | 29 | 9 | 56 | 38 |

The correct target was already on the shortlist at 189/247 first
rejections (76.5%). Even at the first proposal, only 5/64 misses
were omissions. Just 17/247 misses had the target ranked first before
the predecessor adjustment. Test alternative ranking on **both**
accepted and rejected positions before considering a larger shortlist.
These counts do not show how many existing hits a new rule would lose.
