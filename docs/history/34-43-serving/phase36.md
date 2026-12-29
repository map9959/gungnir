# Phase 36: fidelity and workload coverage

Starting point `4684df9`. Original Qwen4-35B-A3B-UD-Q4_K_XL,
FP16 KV, gfx1151. All numerical checks use the full original target.

## Independent reference checks

Run [check and check-cached](../../qwen4/reference.md) at 0.001 nat on
the three original CPU traces. Run cached replay on the three
[corrected FP32 traces](../11-13-verification/phase13-quality.md) after verifying both
files for each against the saved SHA-256 manifests. Advance with
the external token at every position. The last column is the common
prefix of a separate free M3 generation, in tokens.

| Reference | Replay | Forced matches | KL > 0.001 | Mean KL | p95 KL | Free prefix |
|---|---|---:|---:|---:|---:|---:|
| CPU prose | full | 60/64 | 50 | .025785 | .102082 | 34 |
| CPU prose | cached | 60/64 | 51 | .026727 | .129471 | 34 |
| CPU code | full | 64/64 | 18 | .001881 | .009996 | 64 |
| CPU code | cached | 64/64 | 20 | .001364 | .007165 | 64 |
| CPU long | full | 4/4 | 1 | .000598 | .002388 | 4 |
| CPU long | cached | 4/4 | 1 | .000598 | .002388 | 4 |
| FP32 story | cached | 690/704 | 226 | .004567 | .024818 | 20 |
| FP32 source | cached | 700/704 | 120 | .001632 | .006448 | 367 |
| FP32 ledger | cached | 700/704 | 92 | .005494 | .015935 | 242 |

All nine checks failed the existing gate. Among the 438 FP32 KL
failures, 417 still selected the reference token. Conversely, story
step 670 flipped from 64700 to 92217 at KL .000749. The reference
preferred its choice by .06927 logits and Gungnir preferred the other
by .00792. Keep both tests. Neither the internal oracle nor text
reproducibility establishes independent parity.

Split the 2,112 FP32 rows by the external winner's lead over its
runner-up. Compute the lead before looking at Gungnir's winner.

| Reference margin (logits) | Positions | Different winner | KL over limit |
|---|---:|---:|---:|
| ≤ 0.1 | 22 | 9 | 20 |
| (0.1, 0.5] | 68 | 11 | 58 |
| (0.5, 1] | 70 | 1 | 62 |
| > 1 | 1,952 | 1 | 298 |

The 90 closest decisions account for 20 of the 22 flips. However,
298 KL failures occur even at margins above one. The new reference
report exposes this margin and counts KL failures with a matching ID.

### Layer-by-layer router comparison

Read the [Phase 24 captures](../24-26-accuracy/phase24-509.md) for the 20 story and
seven code and prose **decode** positions each, excluding prefill.
Compare sorted top-eight expert sets and the relative L2 error of
the 2,048-element mixed activation entering the router against FP32.
Each cell reports different sets / rows, then mean relative error.

| Layers | Story | Code | Prose |
|---|---|---|---|
| 0–9 | 15/200, 2.37% | 8/70, 1.96% | 4/70, 2.26% |
| 10–19 | 54/200, 6.72% | 14/70, 4.64% | 23/70, 7.74% |
| 20–29 | 85/200, 11.76% | 30/70, 9.62% | 40/70, 16.83% |
| 30–39 | 76/200, 11.25% | 28/70, 8.97% | 38/70, 17.22% |

For 1,240 of 1,360 rows the external eighth and ninth scores were
within 0.1 logits. Membership differed on 407 of those and eight of
the other 120. A small gap alone would flag nearly every row. The
increase in activation error points to earlier layers as well as the
router itself. The archived layer probes and the held-out FP32 panel
use different inputs and cannot be joined by step number.

### Recurrent history

Reanalyze the [34 archived interventions](../24-26-accuracy/phase26-526.md) across
story, code and prose. Mean full-vocabulary KL was .009411 on the
native path and .004058 when supplying external router logits only
at the current step. With the same current-step intervention, swapping
in GDN state from the externally routed history gave .001942
(26/34 improved), swapping convolution history gave .002009 (25/34),
and swapping both gave .000564 (28/34). Routing externally throughout
gave .000468. Both histories used native recurrence arithmetic. These
are offline diagnostics; no external scores enter the serving path.

## Fixed-work regression panel

Use the [p4 data setup](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
for the warmup. Start a fresh single-slot server with `--ctx 4096`,
`--model "$MODEL" --dflash2 "$DRAFT" --request-stats`. Run:

```sh
build/gungnir-concurrent panel 1 --url "$ENDPOINT" --loom diverse "$DATA" \
  --prompt-file docs/benchmarks/prompts/phase36-prompts.txt --output-tokens 512
```

The 50 prompts repeat ten categories in order: code, reasoning, fiction,
non-Latin prose, structured records, explanation, tables, European
languages, translation and planning. Each category has five requests.
There are no repeats from the scheduling comparison. The client keeps
the 300-token essay warmup and requires all timed requests to reach
the specified length on their first attempt. A natural early stop
invalidates a fixed-work sample even if its answer is correct.

The baseline completed 50/50 requests (25,600 output tokens). Each
had 511 decode commitments after the first token. Server accounting
gave 10,171 cycles and 15,379 accepted proposals out of 25,506
drafted (60.3%). Drafting took 31.09 s and verification 212.05 s.
The client measured 104.71 pooled decode tok/s, median 103.23,
range 65.58–229.77. Startup allocation was 24.65 GiB. These checks
measure stream integrity and speed; a 512-token cutoff can truncate
the requested story, table or program.

### Comparison with Loom

One fresh server per engine on the same Radeon 8060S, 100 W PPT,
same original model and Q8_0 drafter, greedy, thinking off. Gungnir
ran first. Loom 0.3.0 used its full automatic preset with a larger
context budget. Both completed 50/50 with a length finish and equal
output counts. Pool 25,550 tokens over the sum of first-text-to-end
times. Gungnir led on 23 prompts but trailed by 1.07% overall.
One pass per engine cannot resolve a small timing difference. Loom's
median was 107.34 tok/s and sampled peak VRAM plus GTT was 28.82 GiB;
the Gungnir startup figure above is a different memory measure.

| Five requests per group | Gungnir tok/s | Loom tok/s | Change |
|---|---:|---:|---:|
| Code | 121.34 | 134.04 | −9.48% |
| Reasoning | 138.72 | 147.21 | −5.77% |
| Fiction | 84.92 | 87.55 | −3.01% |
| Non-Latin prose | 75.03 | 69.93 | +7.29% |
| Structured records | 152.96 | 164.91 | −7.25% |
| Explanation | 104.43 | 104.28 | +0.14% |
| Tables | 177.48 | 204.06 | −13.03% |
| European languages | 76.54 | 73.80 | +3.71% |
| Translation | 100.71 | 99.62 | +1.09% |
| Planning | 97.97 | 96.49 | +1.54% |
| **All 50** | **104.71** | **105.84** | **−1.07%** |

Per-request decode tok/s in file order, Gungnir / Loom. Add the
column offset to the zero-based row index. The Hindi request (43)
had different reported prompt counts, 114 vs 87. Excluding it gives
105.24 vs 106.37 tok/s (−1.06%). Equal counts elsewhere do not prove
token identity. Both servers generated their own continuations.

| Index | +0 | +1 | +2 | +3 | +4 |
|---:|---:|---:|---:|---:|---:|
| 0 | 119.17/114.01 | 135.64/115.89 | 83.57/86.19 | 82.07/77.50 | 107.44/144.32 |
| 5 | 101.70/105.13 | 182.99/207.59 | 78.13/76.73 | 114.11/107.50 | 96.95/94.29 |
| 10 | 113.04/118.22 | 126.42/120.73 | 85.40/89.60 | 69.40/62.86 | 229.77/198.61 |
| 15 | 102.05/107.18 | 202.36/226.91 | 81.86/80.44 | 108.56/115.53 | 100.30/100.54 |
| 20 | 112.42/138.62 | 182.91/202.28 | 86.23/97.04 | 65.66/56.74 | 111.12/118.53 |
| 25 | 118.36/112.43 | 189.27/220.13 | 85.70/78.43 | 82.27/78.95 | 92.44/88.12 |
| 30 | 124.71/144.30 | 116.46/156.17 | 84.02/85.09 | 77.62/75.14 | 197.51/206.18 |
| 35 | 102.17/97.38 | 147.56/173.78 | 65.58/61.91 | 108.36/108.10 | 96.66/92.69 |
| 40 | 141.72/168.72 | 149.08/175.27 | 85.44/81.39 | 83.77/85.04 | 201.33/197.28 |
| 45 | 99.88/100.59 | 175.26/200.76 | 74.65/74.69 | 97.18/96.97 | 104.29/109.51 |

## Adaptive verification experiment

Verification accounted for 87% of combined draft and verification
time. Test whether the previous block's acceptance predicts when to
spend more verification rows. After a fully accepted DFlash2 block
of at least three proposals, reduce the threshold on the sum of
joint probabilities for masks four through seven from 1.5 to 1.0
for the next block only. Keep the original threshold otherwise.
The target still checks every proposed ID.

Compare baseline A and scratch build B with ROCm clang 22, native
`generate_m4`, chat framing, depth seven, 65,536 draft vocabulary,
4,096 context and 512 generated tokens ignoring EOS. Warm each
process with the printing press essay. Reset between prompts and
require every output ID to match A1. The candidate passed the
DFlash2 kernel test and the frozen 300-token oracle with zero top-k
KL and maximum error. Native timings exclude HTTP and prefill.

Use lines 1, 2, 4, 6, 9, 10, 12, 13, 15, 16 of the
[earlier panel](../../benchmarks/prompts/phase34-prompts.txt) and 1, 2, 4, 12, 17, 28 of
the new panel (one-based). All four legs matched. In ABBA order
the pooled rates were 118.27, 120.04, 120.75, 120.51 tok/s.
Seven-proposal blocks increased from 534/542 to 582/582, and
total passes fell from 2,724/2,722 to 2,699/2,699. The apparent
0.85% throughput improvement is smaller than the baseline spread.

Hold out lines 21, 22, 25, 27, 31, 32, 35, 37, 41, 42, 45, 47
from the adaptive trial (code, reasoning, records and tables).
These had already been measured in the HTTP panel. At 512 tokens,
ABBA gave 149.59, 150.26, 150.88, 151.15 tok/s with identical IDs.
The candidate needed 1,518 passes per leg versus 1,528 and 1,526.
It spent 586 passes at full width versus 555. The saving of nine
passes on average yielded just +0.13% pooled throughput, well inside
the baseline range. Retain the original threshold of 1.5.

At 128 tokens on the original 16 trial inputs, ABBA gave 111.12,
112.70, 112.78, 112.00 tok/s and 790, 789, 789, 790 passes. Every
leg used 32 full-width blocks and matched the baseline IDs. The
short test alone shows little change in the work performed.

The integrated release build with the unchanged policy passed 43/43
CTests including the 50-prompt file check, plus all 300 frozen
oracle tokens with zero top-k KL and maximum error.

### Short museum hardware profile

Run the first scheduling prompt with `gungnir-bench --max-tokens 128
--warmup 0 --reps 1 --spec-stats` and the same model and drafter.
The initial profiler setup emitted no dispatch data. With the
[Phase 30 runtime libraries](../27-33-drafting/phase30.md), separate rocprofv3 trace
and `FETCH_SIZE` runs both reported 41 cycles, 113 proposals and 86
acceptances. Match by dispatch ID and kernel name starting at the
first draft embedding after prefill and ring initialization. All
28,780 dispatches matched by name. Summed kernel durations came
from the trace; bytes came from the counter run (KiB × 1,024).

| Kernel family | Time (ms) | Fetch (GB) |
|---|---:|---:|
| Routed gate/up with SiLU and quantization | 205.72 | 21.32 |
| `stream_down` | 118.59 | 12.82 |
| GDN verification | 146.87 | 16.70 |
| All decode kernels | 884.05 | 89.42 |

The three families account for 53% of traced kernel time. This
short request used only three DFlash2 cycles before fallback. The
profile mostly describes MTP and cannot price wider DFlash2 blocks
on the 512-token workload. Counter collection slowed generation;
exclude both profiled runs from throughput comparisons.

## Concurrent serving

Repeat [changing-prompt C4](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
with two 400-token overlap windows per fresh server, in ABBA order.
Gungnir uses four slots and predictors, depth-three MTP, 65,536 draft
rows, 1,024 context per slot. Loom 0.3.0 uses its automatic full preset.

| Server | Window 1 | Window 2 | Mean tok/s |
|---|---:|---:|---:|
| Gungnir | 220.10 | 214.53 | 217.32 |
| Loom | 215.16 | 215.40 | 215.28 |
| Loom | 207.71 | 219.62 | 213.67 |
| Gungnir | 222.09 | 218.64 | 220.37 |

All eight windows were valid. Gungnir averaged 218.84 vs 214.47
tok/s (+2.04%). The ranges overlap and the 230 tok/s goal remains
open. This is a multi-slot MTP result. Single-stream DFlash2 uses
one feature history and ring, so enabling it for shared slots would
require separate per-sequence state and rollback support.

`allocate_draft` allocates a shared checkpoint bank (the GGUF is
400.7 MiB), a 40 KiB feature vector per prefill row and one 10 MiB
FP16 ring (five layers × 2,048 entries × 512 elements). Four
independent rings would add 30 MiB. The verification budget is a
separate constraint: four anchors with seven proposals each need
32 rows, twice the scheduler limit of 16. With four equal shares,
each slot can verify at most three proposals in one pass. A first
prototype would need to gather feature rows by slot, advance only
committed history and handle cancellation and reuse. The single-slot
measurements give no estimate of its throughput.

### Eight clients

On the same eight-slot configuration as the soak, compare
`--speculative-slots 4` (A) and `8` (B), two repetitions per server:

```sh
build/gungnir-concurrent wide 2 --url "$ENDPOINT" --clients 8 --turns 2 --output-tokens 96
```

ABBA server medians were 219.90, 261.57, 262.55, 222.56 aggregate
HTTP tok/s. Eight predictors gained 18.46% on these science lessons
at a cost of 10 MiB more startup allocation. First-text p95 rose
from 278–283 to 350–351 ms. With four predictors, the scheduler
falls back to autoregressive decoding when all eight clients are live.

Repeat ABBA on fresh servers with three workloads in order. Use two
repetitions of the client for the first two. For the third, submit
the first 16 panel prompts as two waves of eight non-streaming chat
requests (greedy, thinking off). Time each wave from launch to the
last HTTP completion, including client launch and prefill.

| Workload | Four predictors | Eight predictors | Change |
|---|---:|---:|---:|
| 8 clients × 4 turns × 8 tokens | 134.52 | 131.33 | −2.37% |
| 4 clients × 2 turns × 96 tokens | 205.11 | 204.00 | −0.54% |
| 16 mixed prompts × 256 tokens | 184.47 | 192.65 | +4.43% |

The first two rows average server medians; the last pools 8,192
tokens per configuration. All 64 mixed completions reached 256
tokens and matched the corresponding first-run text byte for byte.
The four-predictor servers drafted nothing on the mixed requests;
the eight-predictor servers accepted 3,226 of 5,045 proposals.
Short-request first-text p95 also increased from 276–281 to
323–331 ms. Keep four by default and use `--speculative-slots 8`
for sustained eight-client generation when throughput matters more
than first-text latency. A blanket increase would penalize short
requests.

### Bounded soak

Run one eight-slot M4 server, 1,024 context per slot, depth three,
four predictors and `--batch-stats`. Repeat the two client commands
four times, followed each time by a `Hi` request for 1,023 tokens:

```sh
build/gungnir-concurrent soak 1 --url "$ENDPOINT" --clients 8 --turns 64 --output-tokens 8
build/gungnir-concurrent replace 2 --url "$ENDPOINT" --agents --disconnect --require-overlap
```

All 2,048 short requests passed stream and length checks. The four
rounds measured 132.85–132.91 aggregate HTTP tok/s including prefill;
p95 first text was 276–277 ms. Each of eight deliberate disconnects
had a replacement producing content during the anchor's lifetime.
All four over-capacity requests returned HTTP 400. The server logged
2,096 generations including warmups, eight cancellations and zero
scheduler errors, and remained healthy.

After each round RSS was 556,816 / 560,448 / 561,784 / 561,964 KiB.
Sampled VRAM grew 0.75 MiB from round one to four; GTT was unchanged.
This exercises repeated allocation, cancellation and request handling
with short completions. It does not establish stability under a long
mixed-context soak or validate the text of each response.

Separately, an eight-predictor server returned HTTP 400 for a lone
opening brace, empty messages, numeric messages, a negative output
limit and conflicting thinking controls. Then send seven consecutive
trip-to-station assignments, resubmitting the conversation with the
actual assistant replies. It returned S1 through S7 and recalled S3
when asked about trip three on turn eight. Health remained OK.
The station numbers follow the trip numbers, so this checks the
multi-turn request path only.
