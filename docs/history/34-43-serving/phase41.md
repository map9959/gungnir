# Phase 41: real-world comparison

Production baseline `3c89c98`. Phase 40 only added documentation.
Use original Q4_K_XL shards, FP16 KV, gfx1151, the existing 32 GiB
cap and 2 GiB reserve. Keep [the 50-prompt speed test](phase36.md)
and the [32-item regression suite](phase39.md) separate from this
quality test. Use the old panels for development only. Do not select
optimizations or alter grading based on the new answers.

**Decision:** The primary quality panel met the five-point margin.
The matched runs did not establish faster general serving. Keep the
existing automatic speculation and scheduler defaults. Retain the
opt-in exact checkpoints and the Qwen4 thinking response fix. The
independent FP32 gate, code and table parity, 112 tok/s overall and
230 tok/s four-stream targets remain open.

## Frozen evaluation protocol

The primary panel is 200 greedy, natural-stop requests per engine,
thinking off, 768-token maximum. Use one server at a time and include
the model name required by each endpoint. The separate thinking check
uses items 5, 15, …, 195 with a 2,048-token maximum. Compare the same
items with thinking off; report separately. No prefix keys. Record
prompt and generated counts, finish reasons and elapsed times. A
transport error invalidates a pair; retain the failed attempt and
repeat it after resolving the cause. A length stop fails the item.

| IDs (1-based) | Domain | Grading |
|---|---|---|
| 1–30 | C++ generation | All 32 vectors must pass |
| 31–50 | C++ repair | Same tests, with erroneous function in prompt |
| 51–75 | Mathematics | Exact integer |
| 76–95 | Logic | Exact short answer |
| 96–120 | Structured data | Exact requested serialization |
| 121–145 | Multilingual | Exact native-script answer or requested digits |
| 146–165 | Retrieval | Exact tag in 200–500 records at five depths |
| 166–180 | Conversation | Exact response to a follow-up after a fixed acknowledgement |
| 181–200 | Writing | Blind review |

Trim outer ASCII whitespace and normalize CRLF. Allow a single outer
code fence only for C++. Compile and run each answer inside a disposable
Linux namespace with no network, host working tree or writable host
mount. The toolchain under `/usr` is read-only. Apply memory, output,
process and time limits. Run only on a dedicated evaluation machine;
namespace isolation shares the host kernel. Compiler errors, crashes
and timeouts fail the item. Abort on sandbox setup failure. Compare
stdout to expected results outside the sandbox.

Before revealing model labels, shuffle left/right independently per
writing item. Score each answer independently on instruction adherence
(including the 120-word limit), coherence, factual consistency and
specificity, one point each. Require adherence and at least three
points. Count words by whitespace. Record rationale and flag subjective
decisions. Do not infer a writing result from a missing review.

Report both wins and losses. For the five-point non-inferiority test,
bound P(second alone correct) from above and P(first alone correct)
from below with exact one-sided 97.5% binomial limits. Subtract for
a conservative one-sided 95% upper bound on the deficit. Require the
bound below 0.05 on the complete panel. Report each domain separately.
This inference assumes independent draws. Similar templates, fixed
prompts and subjective grading limit generalization even on a pass.
If inconclusive, use a fresh independent panel, without regrading
or repeatedly adding examples until a pass.

## Baseline (GUNG-567)

Build a clean archive of `3c89c98` in Release mode with ROCm Clang
22.0.0 and Ninja. Both servers resolve to the same two target files
(24,719,106,144 and 11,520,258,240 bytes) and 420,178,784-byte
DFlash2 file. Compare file identity after following symbolic links.
The baseline passed 43/43 CTests and 300/300 frozen DFlash2 essay
tokens with zero prompt top-k KL and maximum absolute error.
`check-cached` reports on story, source and ledger matched the
[Phase 37](phase37.md) reports byte for byte (438 KL exceedances,
22 different winners). The independent gate is still open.

## Natural answers (GUNG-563)

**The thinking-off panel passed the five-point test.** Gungnir
scored 158/200 and Loom 151/200. With 12 Gungnir-only successes
and five Loom-only successes the upper bound on Gungnir's deficit
was 2.60 percentage points. This is one fixed, partly templated
panel with a single blinded AI reviewer. It cannot establish general
superiority or parity within each domain.

| Domain | n | Gungnir | Loom | Wins | Losses | Gungnir s | Loom s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 30 | 29 | 28 | 1 | 0 | 16.77 | 16.08 |
| Repair | 20 | 15 | 15 | 0 | 0 | 12.34 | 13.52 |
| Math | 25 | 13 | 9 | 5 | 1 | 4.89 | 5.80 |
| Logic | 20 | 11 | 9 | 3 | 1 | 2.59 | 2.18 |
| Structured | 25 | 21 | 23 | 0 | 2 | 3.94 | 3.55 |
| Multilingual | 25 | 25 | 25 | 0 | 0 | 2.77 | 2.73 |
| Retrieval | 20 | 20 | 20 | 0 | 0 | 26.57 | 23.23 |
| Conversation | 15 | 7 | 8 | 0 | 1 | 2.18 | 1.90 |
| Writing | 20 | 17 | 14 | 3 | 0 | 34.41 | 33.18 |
| Total | 200 | 158 | 151 | 12 | 5 | 106.47 | 102.17 |

Run the entire panel on Gungnir first (8,192 context) then Loom
(`vision-mtp-32k`). All 400 requests returned HTTP 200 and stopped
naturally. Prompt counts agreed pairwise (87,513 per engine).
Gungnir generated 8,282 tokens and Loom 8,850. Summed client
wall time including prefill was 4.2% higher for Gungnir. This
single ordered run used non-streaming responses and unequal output
lengths. It measures time to a complete response, separate from
fixed-work decode speed.

Automatic results alone were 141/180 vs 137/180 (9 wins, 5 losses,
upper bound 4.05 points). Both failed some items despite correct
underlying values: e.g. bold digits on 68 and 166, capitalized
answers on 82 and 84. Both also gave incorrect values on 66 and 86.
Keep exact grading. The [blinded rubric](../../benchmarks/prompts/phase41-writing.txt)
was recorded before decoding sides. Loom was on the left at IDs
181, 184, 185, 188–190, 195, 198 and 200. Writing differences
were 182, 188 and 197, all over the word limit for Loom.

### Thinking trial

The original server decoded with special tokens removed, dropping
the boundary between reasoning and the final answer. Gungnir failed
all 18 automatic items with that combined field; Loom passed 13.
Both passed 15/18 on these same items with thinking off. All 20
requests per server stopped naturally (9,824 input tokens each;
4,678 vs 3,277 generated; 38.04 vs 26.50 seconds). Exclude the two
mixed-field writing pairs from review. Preserve these measurements
separately from a corrected server run. Do not edit the answers.

`00ce15c` separates Qwen4 output at the closing token ID before
decoding. Rerun all 20 Gungnir requests and compare to the original
Loom responses. All stopped naturally in 37.55 seconds total.
For every item, joining `reasoning_content` and `content` exactly
reproduced the original Gungnir text, and token counts matched.
`bash scripts/check_thinking.sh "$ENDPOINT"` passed eight paired
ordinary and streaming checks including one-token caps.

| Same 20 prompts | Gungnir | Loom | Gungnir wins / losses |
|---|---:|---:|---:|
| Thinking off | 16 | 16 | 1 / 1 |
| Thinking on, corrected | 16 | 15 | 2 / 1 |

Both passed both corrected [writing pairs](../../benchmarks/prompts/phase41-thinking-writing.txt)
(Loom left on 185, right on 195). The corrected upper deficit bound
is 23.64 points. This small diagnostic cannot establish parity with
thinking enabled. Keep thinking off by default.

## Fixed work (GUNG-568, GUNG-559, GUNG-560)

Repeat [Phase 39](phase39.md) in Gungnir, Loom, Loom, Gungnir
order. Warm each fresh server and issue the same 50 prompts in
order. Gungnir used 4,096 context and automatic DFlash2. Loom used
`vision-mtp-32k` with a 29,184 MiB budget. All 200 requests
generated 512 tokens without a cache hit or retry. Prompt counts
agreed throughout; lengths alone cannot establish token identity.
Divide 511 commitments per sample by summed HTTP decode seconds.
The last two columns pool both legs of each engine.

| tok/s | G1 | L1 | L2 | G2 | Gungnir | Loom |
|---|---:|---:|---:|---:|---:|---:|
| Code | 121.68 | 132.65 | 134.96 | 126.32 | 123.96 | 133.80 |
| Reasoning | 139.19 | 146.14 | 147.81 | 142.24 | 140.70 | 146.97 |
| Fiction | 84.77 | 86.66 | 88.58 | 86.58 | 85.67 | 87.61 |
| Non-Latin prose | 75.33 | 69.38 | 70.68 | 76.87 | 76.09 | 70.03 |
| Records | 153.84 | 163.84 | 165.56 | 154.56 | 154.20 | 164.70 |
| Explanation | 104.56 | 103.41 | 105.27 | 106.10 | 105.33 | 104.33 |
| Tables | 179.65 | 203.12 | 204.24 | 183.51 | 181.56 | 203.68 |
| European languages | 76.40 | 73.11 | 74.74 | 78.08 | 77.23 | 73.91 |
| Translation | 100.48 | 98.70 | 100.50 | 102.97 | 101.71 | 99.59 |
| Planning | 97.87 | 95.78 | 97.54 | 99.94 | 98.89 | 96.65 |
| All | 104.86 | 104.95 | 106.80 | 107.10 | 105.97 | 105.87 |

Gungnir was faster on 27 of 50 prompts. The overall difference
(+0.09%) changed sign between paired runs. Code (−7.35%), tables
(−10.86%) and records (−6.37%) trailed in both. Gungnir allocated
24.87 GiB. Loom's device-wide sampled VRAM plus GTT peaked at
28.82 GiB; this includes other allocations.

| Gungnir totals | Accepted / drafted | Cycles | Draft s | Verify s |
|---|---:|---:|---:|---:|
| Code | 3,470 / 5,222 | 1,640 | 5.61 | 35.47 |
| Records | 3,868 / 4,856 | 1,242 | 4.28 | 28.75 |
| Tables | 4,166 / 5,038 | 944 | 4.14 | 23.88 |

Even eliminating half of draft time would save only 2.07 seconds
on tables. Matching Loom requires saving about 3.06 seconds across
these ten requests. Keep verification cost in the comparison.

### First content

The 512-token client logged only decode rate. Repeat the same
50-prompt ABBA with `--output-tokens 64` and the instrumented client.
Discard an initial partial sequence where Loom's startup guard
refused admission while the previous server's memory was visible.
Wait for release before each fresh server. All 200 measured requests
passed length, cache and stream checks and agreed on prompt counts.

| First nonempty text (ms) | Gungnir | Loom |
|---|---:|---:|
| Mean | 93.16 | 85.59 |
| Median | 89.81 | 83.35 |
| p95 | 109.10 | 94.46 |
| Code mean | 87.93 | 82.56 |
| Records mean | 100.25 | 90.92 |
| Tables mean | 102.58 | 91.30 |

Loom delivered first text sooner on average in all ten categories.
Gungnir decoded the remaining 63 tokens at 105.62 vs 104.18 tok/s
pooled, giving almost identical mean total times (about 690 ms).
On tables the shorter budget widened the decode deficit to 23.13%
(128.43 vs 167.07 tok/s). Keep these results separate from both
the 512-token comparison and natural answers.

## Four concurrent streams (GUNG-562)

Run five changing-prompt C4 windows on each of two fresh Gungnir
servers after the adaptive warmup. Use 1,024 context per slot, four
predictors, depth three and 65,536 draft rows. All 40 streams
delivered 400/400 events. The last 20 requests per server accepted
6,232 of 9,826 proposals combined, with zero errors or cancellations.

| Server | Window 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| G1 | 225.06 | 221.37 | 217.07 | 221.93 | 220.75 |
| G2 | 215.98 | 221.42 | 219.50 | 219.81 | 222.95 |
| Loom 1 | 222.21 | 214.91 | 221.94 | 224.55 | 223.95 |
| Loom 2 | 215.56 | 218.00 | 221.41 | 214.03 | 217.75 |

Gungnir mean steady throughput was 220.58 tok/s (sample SD 2.67), below
230. Individual streams ranged from 52.26 to 56.67 tok/s. One
stream in each window received first text in 91–93 ms, the other
three in 258–264 ms. Test whether a bounded idle wait can share the
first prefill and reduce that disparity. The server allocated 23.91
GiB; 604 device samples including warmup averaged 86.27 W and
peaked at 25.26 GiB VRAM plus GTT.

Loom averaged 219.43 tok/s (sample SD 3.86) on two later servers
with the same client and full preset. Individual rates ranged
52.50–61.20 tok/s. All four streams received first text in
120–125 ms. Peak sampled VRAM plus GTT was 29.65 GiB. Exclude a
startup returning an empty reply before warmup; retry under the
same limits. The 0.53% Gungnir advantage is smaller than the
variation between windows. Loom can combine tokens in one event;
the overlap calculation apportions tokens across events.

### Batching experiments

In `7f83b69`, delay idle admission up to 300 µs for short prompts.
The four-slot scheduler passed stalled reader, cancellation and
reuse tests. On 20 valid windows (five per server, ABBA), mean
steady throughput moved 221.15→222.59 tok/s but changed sign
between pairs. Mean first text moved 220.40→220.98 ms; the first
request still ran separately. Reject the unconditional wait.

In `6b8b1cb`, wait up to 6 ms only when the previous burst reached
at least four live slots. All 20 windows and the same scheduler
checks passed. Mean first text improved 218.72→165.23 ms and the
range narrowed from 90–263 to 163–167 ms. The earliest stream
paid about 73 ms more. Steady throughput fell 223.03→221.88 tok/s,
losing both pairs. Keep immediate admission. If the priority
changes to worst-case first text, retest this tradeoff on mixed
arrivals before considering it for production.

### Bursts and disconnects

Use one eight-slot server with four predictors, depth three, 1,024
context and 24.27 GiB allocated. Run four simultaneous science
lesson bursts per client count at 192 output tokens. HTTP rates
include prefill. This workload differs from the C4 target above.

| Clients | Median HTTP tok/s | Median overlap tok/s | First text p50 / p95 ms |
|---:|---:|---:|---:|
| 1 | 96.08 | 100.14 | 81 / 81 |
| 2 | 137.58 | 147.71 | 130 / 183 |
| 4 | 217.48 | 236.46 | 235 / 237 |
| 8 | 229.90 | 238.66 | 278 / 321 |

Two rounds of ten turns per client at eight clients completed 160
requests at 218.52 and 219.97 HTTP tok/s. Five deliberate
disconnects all had a replacement publishing during the anchor.
The server logged no batch errors.

### Fairness and bounded soak (GUNG-569)

Repeat five bursts per client count with the instrumented client.
For each burst compute Jain's index `(sum r)² / (n × sum r²)` on
individual decode rates, excluding first-text latency.

| Clients | Individual tok/s range | Minimum index |
|---:|---:|---:|
| 1 | 98.22–99.63 | 1.000000 |
| 2 | 70.54–74.49 | 0.999288 |
| 4 | 55.76–60.96 | 0.999031 |
| 8 | 28.73–29.89 | 0.999931 |

Keep that baseline server alive for the [Phase 36 soak](phase36.md#bounded-soak).
All 2,048 short streams passed; four rounds measured 132.77–132.91
HTTP tok/s with p95 first text 276 ms. Eight deliberate disconnects
had overlapping replacements. All four oversized requests returned
400, and all health checks passed. The log had 2,179 generations
including bursts and warmups, eight cancellations and zero errors.
RSS was 611,088 / 612,328 / 612,432 / 596,564 KiB. VRAM grew
0.55 MiB between the first and last snapshots; GTT held steady.
This covers repeated short completions, not sustained long prompts.

## Checkpoint profiling (GUNG-565)

Profile a single cold 4,096-token prefill with one output and no
warmup using `rocprofv3` and `FETCH_SIZE`. The 40 packed dense
8,192 × 2,048 projections alone fetched 12.25 GB in 131.21 ms.
The 38 routed HC launches fetched 6.43 GB in 100.24 ms and 24
Q4_K BF16 gate/up launches fetched 6.51 GB in 96.87 ms. These
are instrumented totals. Checkpoint reuse skips all three groups
for the restored rows.

The short checkpoint (`57dd919`) passed 43/43 tests and 300/300
oracle tokens with zero top-k KL and max error. Both plain MTP and
DFlash2 passed `gungnir-prefix-check`. For DFlash2, save the final
dense logits and first token as well as the recurrent state, KV,
draft ring and IDs. An identical request can reuse a complete
256–4,096-token prefill. Changing the last ID of a shorter prompt
requires recomputation. A full 4,096-token snapshot can also serve
as the first chunk of a longer request. A cancelled bonus token
now invalidates the session just like a cancelled proposal.

At 512, 1,024, 2,048 and 4,096 tokens the native check saw
213 / 382 / 728 / 1,247 ms without a key versus 1.33 / 1.42 /
1.66 / 2.18 ms restored. These are individual prefill measurements,
excluding HTTP. All dense rows and 32 continuation IDs matched;
edits, isolation, cancellation, tiny tails and 8,200 tokens passed.

`gungnir-prefix-boundaries MODEL DRAFT split` compares 256- and
512-row caps with the unmodified 4,096-row prefill on ten lengths.
Both smaller caps changed logits at 513 (max absolute error 2.85601)
and 576 (0.757122), even though 512, 640, 982, 1,024, 1,536, 2,048,
3,072 and 4,096 matched. The failing tails have one or 64 rows;
the engine changes dispatch for short remainders. Reject blanket
rechunking. Exact retries do not solve arbitrary short-prefix edits.

With only the first checkpoint, repeat three five-leg native tests
per length, checking 32 IDs each time. Mean first-token time at
8,192 was 2,456 ms bypassed and 1,266 ms restored (48.4% saving);
at 16,384 it was 5,093 and 3,914 ms (23.2%). Both missed their
targets, motivating a second snapshot at a later full chunk.

### Streamed retries through 16K

At 8,192 tokens and above the DFlash2 configuration switches to
MTP. After installing the verification screens, allocate a second
snapshot if the cap and reserve allow it. Save the last complete
4,096-row boundary up to 16,384. Both snapshots share a session;
an edit after the first chunk can fall back to it. A non-final
boundary lacks final logits, so shrinking to that exact length
requires replay from an earlier boundary. If allocation fails the
original first checkpoint still works.

`a386251` passed 43/43 CTests, 300/300 oracle tokens with zero
top-k KL and max error, and both prefix checks including a long
append, edit, cancellation and session change. Serve DFlash2 with
`--ctx 16896 --prefix-cache` (25.81 GiB allocated). Run
`gungnir-concurrent retries 3 --retries`, then `gungnir-concurrent
edit 3 --prefix`. The retry fixture uses synthetic public session
keys on an isolated server. Each repetition measures bypass, save
under a fresh key, two hits, bypass. Require matching serialized
content for each 32-token response. Means to first nonempty text:

| Input | Bypass ms | Save ms | Retry ms | Reduction | Goal |
|---:|---:|---:|---:|---:|---:|
| 512 | 221.38 | 221.24 | 2.88 | 98.70% | 30% |
| 1,024 | 386.62 | 389.44 | 3.45 | 99.11% | 50% |
| 2,048 | 732.65 | 744.12 | 3.88 | 99.47% | 60% |
| 4,096 | 1,246.82 | 1,249.30 | 4.41 | 99.65% | 65% |
| 8,192 | 2,435.63 | 2,437.47 | 5.62 | 99.77% | 70% |
| 16,384 | 4,985.66 | 4,989.00 | 7.97 | 99.84% | 75% |

The largest mean save penalty was 1.57%. All six targets pass on
identical retries only. For the separate 5,138-token changing
suffix, reusing 4,096 reduced first text from 1,706 to 439 ms
after priming. Short changing prompts still need a full prefill.

## Reproduction

From the repository root on Linux with GCC, jq and bubblewrap:

```sh
g++ -std=c++17 -O2 bench/panel41.cpp -o /tmp/opencode/panel41
panel=/tmp/opencode/panel41
"$panel" --self-test
"$panel" --emit >requests.jsonl
"$panel" --thinking | sed -n '5~10p' >thinking.jsonl
```

Save each endpoint's replies as `1.json` through `200.json` in
separate directories. The thinking subset is numbered 1–20 in request
order. Run with new output directories:

```sh
bash scripts/compare_quality.sh "$panel" "$first" "$second" results
bash scripts/compare_quality.sh "$panel" "$first_on" "$second_on" thinking-results subset
```

`first` and `second` in each output directory contain ID, domain,
finish reason and pass bit. Before review, writing has score −1 and
is excluded. Show the reviewer only `review`. Record one line per
pair: ID, left and right four-digit binary scores in rubric order,
then the rationale. After review, decode the private `key` (ID, 1
if swapped) and include writing in the paired totals:

```sh
bash scripts/score_writing.sh "$panel" results rubric.txt
bash scripts/score_writing.sh "$panel" thinking-results thinking-rubric.txt subset
```

## Verification cost (GUNG-564)

`gungnir-verification-cost ROWS VOTES IDS` replays the archived
[Phase 28](../27-33-drafting/phase28.md) teacher histories with the assisted selector
and [Phase 31 cost table](../27-33-drafting/phase31-544.md). Estimate commits as one
plus the sum of joint probabilities through each allowed depth
(1, 2, 3 or 7), then maximize commits per millisecond. For the
calibrated variant estimate conditional hit rates in ten equal-width
confidence bins per mask, shrinking toward the original probability
with 20 pseudo-observations. Fit on the first six prompts only.
Advance each policy independently. The model excludes MTP fallback
and uses historical costs, so these are estimates, not live timings.

| Estimated gain vs native width policy | First six | Last four |
|---|---:|---:|
| Raw | −2.13% | −1.33% |
| Calibrated | −0.47% | −0.36% |

Held-out passes fell from 650 to 608 or 636 respectively. Both
models spent more on wide passes than they saved. Retain the policy.

### Draft graph hypothesis

Phase 39's table profile recorded 48 DFlash2 calls, 960 convolution
launches and 240 draft attention launches. Table drafting took about
2.06 seconds over 472 passes without profiling. Capture the fixed
proposal body once and upload the current position with the mask IDs.
This should reduce host launch work without changing any proposal
arithmetic. Keep the optional MTP vote and selection outside capture.
Check token IDs and cold cost as well as sustained throughput.

`9221c4b` passed 43/43 CTests and the 300-token frozen oracle
with zero top-k KL and maximum error. Run native generation in ABBA
order, A = baseline, B = graph. Use the ten alternating code and
table prompts from Phase 36 followed by the six from Phase 39,
512 outputs each, ignoring EOS, resetting between prompts without
a separate warmup. Each leg matched all 8,192 IDs from A1.

| Native tok/s | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Eight code | 131.53 | 133.05 | 133.00 | 132.95 |
| Eight tables | 194.71 | 195.74 | 195.79 | 195.33 |
| All 16 | 157.00 | 158.42 | 158.40 | 158.21 |
| Draft time (ms) | 7,646 | 7,644 | 7,660 | 7,645 |

On the first ten, code moved 127.47→127.66 and tables
184.06→184.57. On the last six, code moved 141.03→143.04 and
tables 216.50→217.79. The first request took 605–606 ms of drafting
including first use. Draft time overall did not decrease; A1 on
the last six was unusually slow (168.99 vs 172.65 on A2). Recheck
the apparent gain across the full HTTP workload.

**Reject the graph.** All 200 HTTP requests completed. The
throughput change reversed between pairs overall, on code and on
tables. Across each pair of legs drafting took 63.82 seconds on A
and 64.04 seconds on B. The extra graph did not establish a saving.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A → B |
|---|---:|---:|---:|---:|---:|
| All | 108.09 | 108.28 | 108.34 | 108.42 | 108.25 → 108.31 |
| Code | 127.23 | 127.79 | 127.71 | 127.82 | 127.52 → 127.75 |
| Tables | 184.11 | 184.42 | 184.47 | 184.54 | 184.32 → 184.44 |
| Records | 157.89 | 157.02 | 157.20 | 157.27 | 157.58 → 157.11 |

These are Gungnir-only trials. Use the earlier matched comparison
for Loom parity. The 112 overall, 135 code and 205 table goals
remain open.

## Integrated qualification (GUNG-569)

Build the integration tree at `156241c` from a clean archive using
the baseline toolchain. The integrated engine passed all 43 CTests,
300/300 oracle tokens with zero top-k KL and maximum error, both
`gungnir-prefix-check` modes, `gungnir-prefix-cost --check` with
the model, and the four-slot MTP scheduler test. The native boundary
test matched all 248,320 finite logits at each of the six lengths
and all 32 output IDs in each of 90 timed requests through 16K.

The first one-repetition HTTP run reused a synthetic key across
sizes, correctly hitting 4,096 rows on the intended cold 16K save.
`189e73a` makes the key unique by size and repetition. The earlier
three-repetition test already changed keys at each transition.
Rebuild the client and repeat the gates: 43/43, 300/300 with zero
KL and maximum error, all 30 streamed retry requests and all eight
ordinary/streamed thinking pairs passed. The 16K second hit took
8.03 ms to first text versus 4,980 ms on the closing bypass.

The quality, throughput and bounded soak figures above were measured
on the baseline. No changes to unkeyed thinking-off inference or
batch scheduling were promoted. The integrated checks cover the
changed paths; the complete quality panel and soak were not rerun
on the integration tree.
