# Numeric extensions, repeated fragments and final blocks

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Extend neural drafts after three matching predictions

If an initial numeric forecast fails, retain all seven neural choices.
At `6082761` on `d37eb89`, require joint confidence ≥0.9 before
trying a numeric forecast after the first four choices. Its first
three IDs must agree with the remaining neural choices. Use the
same overlap test to append another four IDs when the budget permits.
The draft model still evaluates only seven positions and incurs its
full cost. The target checks every appended ID.

Replay the Q8 captures with the same 36/42 ms assumptions for 12/16
rows. On the advancing path, the change extended 34 blocks, 19 to
16 rows. All 34 matched through their final proposal. The five original
tables took 446→433 passes (169 ms estimated saving), all eight
623→604 (269 ms); no code block changed. In comparison, removing
the confidence requirement extended 39 blocks with five misses and
saved an estimated 104/204 ms. Moving the first forecast to offsets
five, six or seven at 0.9 reduced the original saving to 100, 84 or
67 ms. These are exploratory choices on the same histories.

Check all starts where the original predictor declined, including
those skipped in advancing replay. Of 192 extensions at full budget,
191 matched the entire reference prefix. Optimized and sanitized
implementations agreed with an independent reconstruction on 91,319
decisions including 50,000 randomized cases. The six-bit drafter can
change starts, confidence and acceptance. Require live comparison
against the wider baseline before adoption.

Using the measured 38.05/40.99 ms costs on the Q8 histories changes
the estimated saving to 190/289 ms on five/eight tables. Adding 2 ms
to every wide pass leaves 162/249 ms. The wrapped additive rule
alone saves an estimated 40 ms, all on Fibonacci. Combining it with
the neural extensions saves 237/337 ms, with 431/602 passes and
22/32 neural extensions. Both optimized and sanitized replay agreed.
Test each change separately on the six-bit drafter.

On the GPU, `6082761` passed the same 43 CTests, oracle, exact sweeps,
prefix, bounds, scheduler and width-eight checks. The cached runs
included cancellations at outputs 110 and 233, followed by exact
reuse. All nine context tests matched at caps of 8, 12 and 16 rows.
At 16 rows the 512-token sensor continuation took 43 passes against
46 on `aa585c1`. The padded 664-token continuation took 68 against
73, crossing into sparse attention and filling all 2,304 positions.
The first native A/B/B/A comparison against `d37eb89` failed the
storage check. All legs reproduced 8,192 IDs. The five original tables
took 444→431 passes, all eight 621→602, with the same counts in
both pairs. No code prompt widened. However, B1 read 256 input blocks
(128 KiB) during the Python priority queue. It used 122 DFlash2
blocks and 189 passes there, versus 172 blocks and 173 passes in B2,
both A legs and both warmups. The request took 345 ms longer in
the first pair and differed by less than 1 ms in the second. The
elapsed-time fallback can change the handoff point. This run does
not isolate the cause. Exclude the timing and repeat the full panel
in reverse order with another warmup and per-request count checks.

## Six-bit replay of numeric extensions

Capture all 511 possible draft starts for each of the 16 fixed code
and table requests at `ee9a762`. The diagnostic keeps DFlash2 active
throughout, including on the interval tree, and saves verified hidden
states for replay. All 8,192 greedy IDs matched. Check the 8,176
proposal records against the compact vocabulary selection, chosen
depth, accepted prefix and the 1,855 starts visited during generation.
Optimized and sanitized runs agreed.

Charge the measured narrow medians from this capture and 38.05/40.99
ms for 12/16 rows. The last column adds 2 ms to every wide pass
in both arms. Savings are estimates relative to bounded forecasts.

| Policy | Passes, five / eight tables | Saved ms | Saved ms at higher cost |
|---|---:|---:|---:|
| Bounded forecasts | 444 / 621 | — | — |
| Neural extension | 431 / 602 | 205 / 305 | 177 / 265 |
| Wrapped sums | 442 / 619 | 40 / 40 | 36 / 36 |
| Both | 429 / 600 | 252 / 352 | 224 / 312 |

The neural-only replay extended 25 blocks on the original five
tables and 35 on all eight. It reproduced the live pass totals
and the 15/25 and 23/66 counts at 12/16 rows. There were zero
wide misses on the first five and one on all eight, as in the
control. Only Fibonacci benefited from wrapped sums. No code
request widened. The replay does not resolve the storage issue
in the native comparison.

## Focused table confirmation of neural extensions

Repeat `d37eb89` (A) against `6082761` (B) on the eight affected
table prompts using the [focused test tiers](../../PLAN.md#experiment-test-tiers).
The previous 16-request trial remains excluded. This retry omits
the eight coding requests, including the unstable priority queue.
The native order was B/A/A/B after two full warmups per build. Each
leg matched all 4,096 frozen IDs and its build's per-request pass,
block, width and rejection counts. The timed legs recorded zero
reads and major faults.

| Decode tok/s | A | B | Change | Saved ms by pair |
|---|---:|---:|---:|---:|
| Native, original five | 205.721 | 209.550 | +1.86% | 232.2 / 221.6 |
| Native, all eight | 225.901 | 230.165 | +1.89% | 345.2 / 325.3 |
| HTTP, original five | 205.686 | 209.406 | +1.81% | 227.8 / 213.5 |
| HTTP, all eight | 225.843 | 230.054 | +1.86% | 336.0 / 326.6 |

HTTP used A/B/B/A after a full warmup per build, 4,096 context and
24.88 GiB allocated per process. All 48 replies matched the frozen
texts and 512-token lengths. Timed requests had zero reads and major
faults. The original five gained in both pairs on every request.
All eight took 621→602 passes, accepting 3,467/3,928→3,486/3,937.
Verification saved 344 and 339 ms while drafting cost 10 and 13 ms
more. The 23 twelve-row passes stayed constant; sixteen-row passes
rose from 46 to 66 with one partial rejection in each build.

Carry `6082761` into integrated qualification. These are paired
Gungnir measurements on tables, separate from the fixed-work Loom
comparison and the changing four-stream target.

## Extend a repeated fragment after a confident neural draft

Can wider verification help code when the numeric predictor declines?
Search earlier output from the same request for a suffix ending with
the seven neural choices. Test eight minimum match lengths from four
to 16, joint confidence thresholds of 0, 0.5 and 0.9, and either
exact matches or one consistent token substitution. Pick the largest
modeled saving on the original five code prompts. Charge the full
neural draft plus the measured table verification cost at each width.

At a minimum of 12 matching IDs and 0.9 confidence, allowing one
substitution saved an estimated 94 ms on the five code replies and
10 ms on the additional three. The dates table lost 84 ms across
eight extensions with no pass saving. Exclude numeric fragments:
copying a changing date from a previous row is unreliable.

`a3869f1` matches the last five verified IDs plus all seven neural
choices against the most recent eligible fragment within 768 output
tokens. It appends eight previously generated tokens, applying the
same substitution, and excludes digits and control IDs. The target
checks all 15 proposals. On advancing Q8 replay the CSV parser saved
four passes, the forest and asynchronous queue one each. Original
code went from 768 to 763 passes, additional code from 394 to 393.
The eight tables were unchanged. Each of the five extensions
accepted four to seven extra IDs before a mismatch.

Across all starts there were 25 extensions, one miss within the
neural prefix and 76 extra accepted IDs. Optimized and sanitized
checks agreed with an independent search on 59,955 decisions,
including 50,000 randomized cases. The digit restriction was chosen
after observing the date regression. The projected gain depends heavily
on one reply, and wide code verification may cost more than wide
table verification.

On the [six-bit capture](#six-bit-replay-of-numeric-extensions),
keep the match length, confidence and exclusions unchanged. The
independent search matched on 59,953 checks including the same
50,000 randomized cases. Across all starts there were 26 offers,
one early miss and 79 additional hits. Advancing by each simulated
accepted prefix and bonus left seven offers, all in code. They accepted
35 additional IDs in total. The parser saved four passes, the
forest, asynchronous queue and Go JSON reader one each. Original
code took 768→763 passes and additional code 395→393. Estimated
savings were 66 and 25 ms. Without the digit exclusion, the dates
table would again lose about 84 ms. With it, all eight tables were
unchanged. Require live confirmation with automatic fallback:
the diagnostic used 179 passes on the interval tree versus 192
on the native control. That request had no extensions.

## Repeated fragments with automatic fallback

Compare `d37eb89` (A) with `a3869f1` (B) on the original five
coding requests and three additional ones. Both runs used A/B/B/A
after one warmup per build. All 4,096 native IDs per leg and all
48 HTTP replies including warmups matched the frozen references.
The HTTP servers allocated 24.88 GiB each. Timed legs in both runs
had zero storage reads and major faults.

| Decode tok/s | A | B | Change | Saved ms by pair |
|---|---:|---:|---:|---:|
| Native, original five | 135.444 | 135.990 | +0.40% | 77.5 / 74.0 |
| Native, all eight | 140.867 | 141.383 | +0.37% | 106.6 / 105.2 |
| HTTP, original five | 135.495 | 136.146 | +0.48% | 87.5 / 93.0 |
| HTTP, all eight | 140.925 | 141.546 | +0.44% | 121.6 / 133.2 |

With automatic fallback the interval tree took 192 passes in both
builds. The original five took 781→776 passes, all eight 1,176→1,169.
All seven sixteen-row passes were partial hits. HTTP acceptance across
the eight rose from 2,912/4,318 to 2,919/4,337. The CSV parser alone
saved 59 and 61 ms. The focused GPU checks covered cancellation at
outputs 321, 351, 390 and 412 and five complete runs with reuse.

Combine with `6082761` at `bc68b54`. Check confidence once, prefer
the numeric extension and try the repeated fragment only if all
seven neural IDs remain unextended and eight extra IDs fit.
Optimized and sanitized replay matched the isolated decisions and
buffer guards at 20,400 seven-token starts across five budgets. No
start qualified for both extensions. Advancing replay used 35 numeric
and seven repeated extensions. The live coding gain is small and
concentrated; check both orders against Loom on the complete panel.

## Short final blocks after numeric forecasting

Reuse an existing dense eight-row graph for four to six proposals
only if the [joint confidence reaches 0.8](draft-coverage.md#finish-a-short-remainder-in-one-verification-pass)
and all eight rows fit below the sparse boundary and within capacity.
Count at most the requested proposals and one bonus. Roll back the
unused suffix even if every requested proposal matched.

Replay the 16 Q8 histories from a cold graph per request, charging
the measured median cost of eight rows on each widened finish.
Optimized and sanitized C++ agreed. With `3916e73`, the original
tables needed 467→464 passes (37.9 ms estimated saving, 0.30%) and
all eight needed 684→680 (52.5 ms, 0.28%). All 139 forecast calls
were unchanged. Original code saved one pass (11.2 ms, 0.06%).
These estimates exclude automatic handoff.

The isolated build passed 43 CTests, the 300-token oracle, 47 exact
sweep rows, both prefix replays, six multi-prefill bounds, scheduler
checks and three width-eight repetitions. The separate cancellation test enabled
prefix caching with a 4,096-token context. The control rejected that
configuration before generation: a full 4,096-token chunk must
leave room for another token. Use 8,192 for this test on both builds
and retain 4,096 without caching for the timed comparison. The
recorded proposals predict full hits, misses and cancellation at
each of the three depths. Confirm these on the GPU before timing.

At 8,192 context both builds passed cold and warm starts, cancellation
and subsequent reuse. `f9d49a4` exercised six, four and four widened
finishes at depths four, five and six respectively in uncancelled
requests. Two missed at each depth. The control never widened.

Compare `ee52fac` and `f9d49a4` in native A/B/B/A order without
prefix caching. All 8,192 IDs per leg matched. The original tables
took 472→469 passes, saving 48 and 35 ms (193.649→194.258 tok/s).
Squares and cubes, amortization and Fibonacci each saved one pass.
All eight tables improved 205.508→205.906 tok/s, saving 43 and
33 ms. The other five tables together lost 2 and 6 ms. The first
control switched predictors early on the priority queue, taking
189 passes versus 173 in the last control. Even excluding that
prompt, coding saved 240 ms then lost 14 ms. Use a full warmup
before testing both pairs over HTTP.

## Warmed HTTP comparison of short final blocks

Compare `ee52fac` and `f9d49a4` after an untimed 56-prompt leg on
each. All 336 replies matched. No timed request had storage reads
or major faults. Five requests saved one pass each in both pairs:
the priority queue, squares and cubes, amortization, Fibonacci and
one records request. Together they saved 67 and 59 ms, including
56 and 51 ms of verification.

| HTTP decode | Control tok/s | Trial tok/s | Saved ms per pair |
|---|---:|---:|---:|
| Original tables | 193.439 | 193.989 | 39 / 36 |
| Eight tables | 205.269 | 205.608 | 37 / 28 |
| Eight code | 139.519 | 139.536 | −2 / 9 |
| Original 50 | 111.530 | 111.529 | −35 / 32 |
| All 56 | 116.310 | 116.305 | −44 / 23 |

The 45 other original requests lost 102 and 27 ms, largely in
verification. Keep the change isolated. The table gain repeated,
but the original 50 and all 56 were flat with opposite pair results.
Reassess only if longer forecasts still leave enough short finishes
to cover the extra rollback logic.

---

[Previous: Twelve- and sixteen-row verification](wide-verification.md) · [All chapters](../proposals.md)
