# Integrated checks, throughput and completion times

[Qwen4 history](../README.md) · [Matched Qwen4 comparisons with Loom](../comparison.md)

## Combined forecast and fallback checks at `bc68b54`

Use the compact four-slot MTP head. For solo requests combine the
full-vocabulary fallback, inactive ranges, wider numeric forecasts
and both extensions of high-confidence seven-token drafts. Check
the 204-file build manifest and compare all 142 source and test
files to Git. The ROCm Clang 22 Release build passed all 43 CTests
on gfx1151. The five reference runs matched 300, 128, 128, 128 and
32 tokens with zero top-k KL and maximum logit error.

All 47 sweeps and 104 prefill seeds passed, along with both prefix
checks, all six paired prefill bounds, stalled readers, cancellation,
slot reuse and mixed histories. Four two-row spans reproduced the
same IDs and per-slot commit counts in three 96-cycle repetitions
on each fixed essay (650 printing press, 630 lighthouse).

The `gungnir-forecast-test` regression returned
5,750 tokens over 13 calls and 633 passes, including 112 twelve-row
and 66 sixteen-row passes. All four cancelled calls matched the
eight-row greedy prefixes:

| Maximum rows | Visible outputs | Passes | Twelve-row passes | Sixteen-row passes |
|---:|---:|---:|---:|---:|
| 12 | 110 | 15 | 1 | 0 |
| 12 | 233 | 27 | 9 | 0 |
| 16 | 110 | 15 | 1 | 0 |
| 16 | 233 | 24 | 4 | 5 |

The nine completed calls covered reset and a dense-to-sparse
transition. A separate repeated-fragment test cancelled after 321,
351, 390 and 412 outputs. Each of its five complete runs produced
the same 512 IDs in 136 passes with four partial wide hits.

### Fixed work in L/G/G/L order

Compare `bc68b54` against Loom using the same preset, 29,184 MiB
budget and warmup as in the [six-bit run](draft-precision.md#fixed-work-with-six-bit-drafting-at-93561b5).
Each leg generated 56 × 512 tokens, with 511 timed commitments per
request and 25,550 across the original 50. Pool by elapsed decode
time. All 224 replies passed. Each engine repeated its own text,
and all six cross-engine matches and 56 common prefix lengths were
unchanged from `93561b5`. The table reports execution order.

| Decode tok/s | L1 | G1 | G2 | L2 | Pooled G / L | G faster both times |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 133.850 | 136.037 | 136.041 | 134.054 | 136.039 / 133.952 | 2/5 |
| Records | 164.278 | 171.160 | 172.032 | 164.398 | 171.595 / 164.338 | 4/5 |
| Original tables | 204.309 | 208.930 | 208.930 | 203.532 | 208.930 / 203.919 | 2/5 |
| Original 50 | 105.578 | 113.230 | 114.176 | 106.015 | 113.701 / 105.796 | 38/50 |
| Additional code | 146.229 | 151.354 | 151.234 | 147.326 | 151.294 / 146.776 | 1/3 |
| Additional tables | 230.653 | 274.958 | 274.845 | 229.786 | 274.902 / 230.219 | 3/3 |
| All 56 | 110.431 | 118.566 | 119.486 | 110.880 | 119.024 / 110.655 | 42/56 |

Both Gungnir legs cleared 112 tok/s, with 2.48 and 4.35 seconds
to spare. The original code group saved 307 and 278 ms. Gungnir
used 781 passes against 818, accepting 1,774/2,623 vs 1,737/2,398.
The Rust CSV parser saved 1.024 s on average, while the C++ interval
tree lost 593 ms. The latter used 197 passes as in `e905d06`,
five more than in the isolated repeated-fragment test. Relative to
`e905d06`, the extensions saved five passes on the original code
and seven across all eight. All eight averaged 141.385 vs 138.489
tok/s. None had identical text across engines.

The original tables saved 277 and 324 ms. Gungnir used 431 passes
against 457, accepting 2,124/2,483 vs 2,098/2,479. Fewer passes
saved an estimated 803 ms, offset by 503 ms of higher cost per pass.
Unit conversion and integer powers saved 374 and 291 ms on average.
The other three lost a combined 365 ms. All eight averaged 229.592
vs 213.046 tok/s. The four with identical text averaged 271.565 vs
229.653, ahead by 1.36 and 1.39 s.

Gungnir allocated 24.88 GiB and had zero major faults. Decode reads
were 670.27 / 2.41 MB, including 164 / 0 kB for code, zero for tables
and zero for all six additional prompts. Loom sampled up to 28.82 GiB
and read 1,335.22 / 109.82 MB including client warmup. Excluding
requests with more than 1 MB read in either Gungnir leg leaves only
14 originals, including all ten code and table requests. They saved
1.95 and 2.00 s. This subset cannot establish the original-50 rate
on its own. Five Gungnir requests varied in proposal counts between
legs, all outside code and tables. Confirm in the opposite order.

### Interrupted natural-answer comparison at `bc68b54`

Exclude timings from the first G/L/L/G attempt. Gungnir returned
200 HTTP 200 responses with the frozen content, stops, 87,513
input tokens and 8,282 outputs. All per-request proposal counts
matched the first `746376c` leg: 2,461 passes, 8,074 drafts and
5,691 accepted. There were no major faults.

Loom's first warmup returned an empty reply (`curl` 52) before
any timed request. Registration reported ready and compilation
reported zero errors. The sampled VRAM plus GTT peak was 28.68 GiB,
below the cutoff. The only server log entry reported readiness.
This run did not establish the cause of the failure.

### Interrupted fixed-work comparison at `bc68b54`

Exclude the first G/L/L/G fixed-work attempt as well. All 56
Gungnir responses reproduced their frozen deltas. The 10,572 passes
and 18,044 accepted proposals accounted for 28,616 commitments.
Decode read 48.35 MB with no major faults.

The first Loom warmup returned `curl` 52. This time the post-failure
status showed registration had changed from ready to failed, code 8,
“model residency is waiting for capacity”. Peak retained allocation
was 29,504,909,312 bytes against a 30,601,641,984-byte limit, the same
as in the [earlier fixed-work failure](matched-answers.md#fixed-work-warmup-failure-at-15f2974).
Sampled VRAM plus GTT peaked at 28.62 GiB. Keep the matched settings
and repeat all four legs.

### Non-streaming completion in L/G/G/L order at `bc68b54`

All 800 responses matched frozen text, natural stops and usage, with
87,513 input tokens per leg. The original [paired quality result](../../history/34-43-serving/phase41.md#natural-answers-gung-563)
therefore carries over: 158/200 vs 151/200, with a 2.60 percentage
point upper bound on the deficit. Repetition adds no independent
samples. Gungnir generated 8,282 outputs and Loom generated 8,850.
Both Gungnir legs matched all 200 per-request counts from the first
`746376c` leg, including 5,691 acceptances from 8,074 proposals.

| Completion seconds | L1 | G1 | G2 | L2 | Mean G / L | Change |
|---|---:|---:|---:|---:|---:|---:|
| All 200 | 101.402 | 96.534 | 96.151 | 101.403 | 96.343 / 101.403 | −4.99% |
| Identical 138 | 46.941 | 46.315 | 46.245 | 47.014 | 46.280 / 46.978 | −1.49% |
| Identical C++ (33) | 13.221 | 13.644 | 13.628 | 13.226 | 13.636 / 13.224 | +3.12% |
| Retrieval (20) | 23.180 | 22.826 | 22.814 | 23.224 | 22.820 / 23.202 | −1.65% |

The 138 identical answers saved 626 and 770 ms. Each leg used
83,408 inputs and 2,872 outputs on these requests. Gungnir took
514 passes with 2,258/2,699 accepted. Its memory allocation was
25.34 GiB and Loom's sampled peak was 29.15 GiB. Gungnir had no
major faults and read 6.62 / 0 MB across prefill and decode.
Only request 47 exceeded 1 MB. Excluding it leaves 199 requests
at 93.518 vs 97.535 s (−4.12%), including all identical answers.

### Fixed work in G/L/L/G order at `bc68b54`

Repeat the entire [Loom-first panel](#fixed-work-in-lggl-order) with
the same settings. All 224 responses passed. The six exact text
matches and all 56 common prefix lengths repeated. Use unrounded
decode intervals for pooling. The last column combines both complete
orders, keeping the slower legs.

| Decode tok/s | G1 | L1 | L2 | G2 | This order G / L | Both orders G / L |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 132.219 | 133.652 | 135.315 | 135.701 | 133.937 / 134.479 | 134.980 / 134.215 |
| Records | 170.660 | 164.489 | 165.213 | 171.544 | 171.101 / 164.850 | 171.348 / 164.594 |
| Original tables | 207.268 | 204.265 | 203.978 | 208.431 | 207.848 / 204.121 | 208.388 / 204.020 |
| Original 50 | 112.925 | 105.464 | 106.922 | 114.023 | 113.471 / 106.188 | 113.586 / 105.992 |
| Additional code | 149.788 | 148.089 | 149.092 | 150.900 | 150.342 / 148.589 | 150.816 / 147.677 |
| Additional tables | 273.583 | 230.443 | 230.090 | 274.538 | 274.060 / 230.266 | 274.480 / 230.242 |
| All 56 | 118.202 | 110.373 | 111.823 | 119.323 | 118.760 / 111.093 | 118.892 / 110.874 |

**Original 50 and tables met their goals.** Across the two orders,
all four Gungnir legs exceeded 112 (112.925–114.176 vs Loom's
105.464–106.922). Tables won all four pairs (207.268–208.930 vs
203.532–204.309). This order saved 181 and 268 ms on five tables:
the 431 vs 457 passes saved an estimated 805 ms on average, offset
by 580 ms in pass costs. The four identical tables across the eight
averaged 270.698 vs 229.637 tok/s. All eight pooled across both
orders reached 229.072 vs 213.122. Records and the three additional
tables also finished ahead four times each.

**Coding split in this order.** Original code lost 207 ms in pair one and
saved 54 ms in pair two. The priority queue changed from 191 to 173
passes (320/484 to 338/503 accepted), taking 4.414 vs 4.086 seconds.
Its verification time fell from 3,887 to 3,562 ms. The other four
kept the same counts and together trailed Loom by 124 and 135 ms.
Across both orders original code ranged from 132.219 to 136.041
vs 133.652 to 135.315. The three additional prompts won all four
pairs. All eight pooled at 140.513 vs 138.965, but none produced
identical text across engines.

Gungnir allocated 24.88 GiB with no major faults. It read 63 / 0 MB
during prefill and 1,171 / 155 MB during decode, including 115 / 12 MB
on original code and 45 / 3 MB on original tables. All 50 originals
exceeded 1 MB of reads in G1. Loom peaked at 29.33 GiB and read
1,380 / 218 MB including client warmup. The priority queue read
29.21 / 3.65 MB. Elapsed time affects the block draft budget; the
request counters alone cannot identify the switch position or
attribute the pass change to storage. See the [warm recheck](#warm-coding-comparison-at-bc68b54).

### Sensitivity of the priority queue to predictor cost

Replay the [six-bit block capture](../proposals/extensions.md#six-bit-replay-of-numeric-extensions)
through `bc68b54`'s `BlockBudget`. Optimized and sanitized C++ agreed
on the trace checks, including all 1,855 visited starts. The priority
queue and interval tree made no new forecast offers. Charge captured
draft and verification times, excluding commit. Compare warm timing
throughout with the production estimate for the first block, then
scale the measured intervals uniformly. This isolates the decision;
the capture does not time the subsequent MTP steps.

After block 136 the queue had advanced 355 tokens, allowing 3,195 ms
at 9 ms per token. The captured work took 3,163.14 ms, or 3,165.03 ms
with the first-block estimate. Without extra delay it reached block
172 and advanced 510 tokens. At just 1% higher measured cost the
first-block estimate put it over budget at block 136. For comparison,
the other four original code requests with unchanged pass counts took
1.14% longer together in G1 than G2, and 1.39% longer than their
Loom-first Gungnir mean. Applying these two slowdowns to the queue
triggered fallback at blocks 136 and 135 respectively in both replays.
The interval tree switched at block 48 in all cases.

A small timing change can therefore alter the number of verification
passes substantially. The live server did not record the switch
position. Keep the elapsed-time policy pending evidence that a change
also benefits other mixed workloads.

### Non-streaming completion in both orders at `bc68b54`

Repeat the [Loom-first comparison](#non-streaming-completion-in-lggl-order-at-bc68b54)
in G/L/L/G order. All 800 new responses matched the frozen text,
stop and usage. Across the two complete orders, all 1,600 checks
passed. Each engine used 87,513 inputs per leg. Gungnir generated
8,282 tokens and Loom 8,850. The last column averages four legs
per engine.

| Completion seconds | G1 | L1 | L2 | G2 | Both orders G / L | Change |
|---|---:|---:|---:|---:|---:|---:|
| All 200 | 96.840 | 103.160 | 101.577 | 96.946 | 96.618 / 101.886 | −5.17% |
| Identical 138 | 46.251 | 47.352 | 47.138 | 46.281 | 46.273 / 47.112 | −1.78% |
| Identical C++ (33) | 13.619 | 13.411 | 13.379 | 13.645 | 13.634 / 13.310 | +2.44% |
| Retrieval (20) | 22.802 | 23.237 | 23.191 | 22.812 | 22.813 / 23.208 | −1.70% |

All four pairs favored Gungnir on the identical answers, saving
626, 770, 1,101 and 857 ms. C++ trailed in all four. The only
per-request proposal counts that varied between orders belonged to
request 47, outside the identical set. In both new legs it took 126
passes with 204/273 accepted, versus 115 with 212/335 accepted in
both earlier legs. Each new leg took 2,472 passes with 5,683/8,012
accepted overall.

Gungnir allocated 25.34 GiB. Loom's sampled peak was 29.33 GiB.
Gungnir had no major faults and read 251.11 / 201.67 MB. Excluding
requests with more than 1 MB of reads in either new Gungnir leg
retained 162 requests at 50.356 vs 52.549 s (−4.17%). These included
all 138 identical answers, with 0.08 / 4.44 MB of reads in total.

### Warm coding comparison at `bc68b54`

To separate first-use effects from repeated work, start each engine
fresh with the [fixed-work settings](#fixed-work-in-gllg-order-at-bc68b54).
After the ordinary warmup, run the original five and additional three
coding requests twice in the same order. Report the first eight as
warmup and time the second eight. Each pass has 446 inputs and
4,096 outputs. Check every 512-token response against that engine's
frozen text, with 511 timed commitments per request. Each Loom prefill
counter increment matched the full prompt length. No coding texts
matched across engines.

| G/L/L/G, tok/s | G1 | L1 | L2 | G2 | Pooled G / L |
|---|---:|---:|---:|---:|---:|
| Warmup, original five | 132.023 | 133.938 | 133.990 | 135.796 | 133.883 / 133.964 |
| Warmup, all eight | 137.948 | 139.000 | 139.008 | 141.084 | 139.498 / 139.004 |
| Timed, original five | 136.117 | 135.942 | 134.508 | 136.242 | 136.179 / 135.221 |
| Timed, additional three | 151.505 | 149.821 | 148.506 | 151.524 | 151.515 / 149.160 |
| Timed, all eight | 141.507 | 140.834 | 139.437 | 141.597 | 141.552 / 140.132 |

All 64 responses matched. The original five saved 24 and 242 ms
in the timed pairs. The priority queue accounted for 170 and 237 ms
of savings. The other four together lost 146 ms then saved 4 ms.
G1 needed 191 passes on the queue during warmup (320/482 accepted),
then 173 timed (338/503). All other counts matched the Loom-first
fixed reference throughout, including both queue runs in G2.
The first five took 781 vs 818 passes per timed leg.

Gungnir allocated 24.88 GiB and had no major faults. Warmup read
211.01 / 17.57 MB. The only timed reads were 589,824 bytes on the
G1 queue. Loom peaked at 29.33 GiB and read 151.59 / 31.01 MB
across both passes per server. The warmed result leaves the original
full-panel loss in the record.

### Warm coding in both orders at `bc68b54`

Repeat the same two passes per fresh server, this time starting with
Loom. All 64 responses matched their respective references, bringing
the total to 128. Every leg processed 892 input tokens across the two
passes. All timed per-request pass, draft and acceptance counts matched
within each engine across both orders. Rates pool by elapsed decode time.

| L/G/G/L, tok/s | L1 | G1 | G2 | L2 | This order G / L | Both orders G / L |
|---|---:|---:|---:|---:|---:|---:|
| Warmup, original five | 132.647 | 132.404 | 136.164 | 135.539 | 134.258 / 134.077 | 134.070 / 134.021 |
| Warmup, all eight | 137.749 | 138.307 | 141.535 | 140.398 | 139.902 / 139.061 | 139.700 / 139.032 |
| Timed, original five | 135.676 | 136.148 | 136.195 | 135.724 | 136.172 / 135.700 | 136.175 / 135.460 |
| Timed, additional three | 149.575 | 151.565 | 151.569 | 149.614 | 151.567 / 149.595 | 151.541 / 149.377 |
| Timed, all eight | 140.574 | 141.547 | 141.580 | 140.620 | 141.564 / 140.597 | 141.558 / 140.364 |

**GUNG-559 met the warmed throughput goal.** The original five saved
65 ms in each reverse pair. All four timed pairs favored Gungnir on
the original five (136.117–136.242 vs 134.508–135.942), additional
three (151.505–151.569 vs 148.506–149.821) and all eight combined
(141.507–141.597 vs 139.437–140.834). The pooled gains were 0.53%,
1.45% and 0.85% respectively. Only two of the original five and one
of the three additional prompts were faster individually. The priority
queue averaged 125.395 vs 119.664 tok/s. The other four originals
together averaged 139.167 vs 140.083.

G1 again needed 191 passes on the queue during warmup (320/484
accepted) and 173 timed (338/503). The first warmup pair lost 35 ms
on the five and the second saved 87 ms. Gungnir allocated 24.88 GiB,
had no major faults and read 139.46 / 0 MB in warmup. Only the G1
queue read storage during timing (548,864 bytes). Loom peaked at
29.33 GiB and read 251.48 / 19.53 MB over the two passes per server.
These results establish repeatability after warmup. The mixed panel
still lost one of four pairs, and the [identical C++ answers](../latency/matched-streams.md#streaming-in-both-orders-at-bc68b54)
remain slower to complete.

---

[Previous: Six-bit drafting and compact confidence](draft-precision.md) · [All chapters](../comparison.md)
