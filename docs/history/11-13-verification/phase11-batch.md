# Phase 11.2: scheduling four Qwen4 predictors

## Cost after the expert-down stripes

Base `d924222`, gfx1151, original Qwen4 UD-Q4_K_XL, no repacking. Trace
the Phase 10 release with `scripts/run_gpu.sh --profile "$OUT" --
build/gungnir-batch-test "$MODEL" --mtp --four` (ROCm 7.2.1, CSV).
Take the final pair of four-stream verifications, from the target
`embed_init_kernel<true>` through the target stage-two argmax inclusive.
Each has 1,158 dispatches. These are summed durations from a diagnostic
with short prompts, excluding proposal, rollback, launch gaps and prefill.

| Target rows | Snapshots | Kernel ms | Expert gate/up + down ms | GDN ms |
|---:|---:|---:|---:|---:|
| 8/16 | 4/12 | 37.08 | 14.75 | 2.50 |
| 16/16 | 12/12 | 51.91 | 24.74 | 3.71 |

The expert projections account for 9.99 of the 14.83 additional ms.
At eight rows the first Q4_K gate/up dispatch used 88 VGPRs, 512 bytes
LDS and no scratch per block; the Q5_K down dispatch used 72 VGPRs,
no LDS and no scratch. Row utilization here measures scheduler capacity,
not achieved wave occupancy. A full tile still has 120 GDN recurrence
launches. Compare [the earlier packed GDN trial](../09-10-baselines/phase10-batching.md).

## What an extra row buys

Use the [C4 workload](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
with four slots and four predictors, M4 depth three, 65,536 draft rows,
context 1,024, 400 outputs and batch statistics. In a temporary scheduler
build, override adaptation with uniform widths `1 2 3 4 4 3 2 1` in
16-cycle blocks whenever all four predictors are ready. Keep queue and
token limits. Time `batch_speculate_multi` on the owner through synchronous
commit, with no extra fences. Use the last two of four passes, dropping
the first cycle of each block and incomplete tiles. The table reports
total commits divided by summed call time. Width one still maintains
predictor KV. A separate one-predictor release control transitioned to
AR and measured 96.30 tok/s, with 1.38 GB process reads over the panel.
The sweep itself had 1.92 GB of reads; paging can affect the means.

| Rows | Calls | Mean ms | Extra ms per added row | First accepted | Second given first | Third given second | Committed tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 120 | 35.63 | — | — | — | — | 112.26 |
| 8 | 107 | 53.82 | 4.55 | 247/428 | — | — | 117.21 |
| 12 | 105 | 65.57 | 2.94 | 275/420 | 144/275 | — | 121.87 |
| 16 | 92 | 82.04 | 4.12 | 243/368 | 128/243 | 76/128 | 107.98 |

The 12-row sample also had easier first drafts. Pooling first proposals
gives 765/1,216 accepted; second drafts added 272 commits per 788 attempts.
At those rates, 12 rows buy 21.2% more commits than eight for 21.8% more
time. The third depth adds just 76/368 per stream for another 25.1%
time. These are different token positions, so the small difference between
eight and twelve is uncertain. Filling all 16 rows looks expensive.

## Candidate: omit a low-confidence draft

At about 120 tok/s, 2.94 ms is worth 0.35 committed tokens. Test whether
one weak proposal can be removed before target verification. On dense
four-way width-two scheduler calls, compute all four first-stage argmax
reductions in one grid. Read back the 128 partition maxima per sequence
at the existing proposal fence. The largest exponential divided by the
sum over these maxima bounds the shortlist top probability from above.
It is a heuristic for agreement with the target. Omit only the lowest
if below 0.25, limiting steady layouts to five in the eight-entry graph
cache. Compact positions, histories and snapshot offsets together. Keep
the predictor KV already computed for the anchor and replace its hidden
state with verified trunk output. Count even an omitted draft as proposed.
The owner still reserves every anchor, honors output room, rotates slot
priority and publishes after synchronous commit. No change to admission,
stalled readers, cancellation or the 16-row/12-snapshot limits.

## Checks and first comparison

Release build with ROCm Clang 22.0.0. All 36 CTests passed, followed by
`gungnir-batch-test MODEL --mtp` on Qwen4 with `--four`, `--long` and
`--scheduler`, and Qwen3.6 with `--four` and `--scheduler`. Subsequent
AR max KLD was zero for both models; transition greedy matched at depths
0–3 with max KLD 0 and 0.0001341 respectively. Four sparse pooled
rollbacks passed, as did cancellation, stalled readers and reuse. These
tests compare to matching isolated schedules. Separate original-path
greedy prefixes A/B/C/D were 0/9, 5/5, 5/5, 3/3 for Qwen4 and 9/9,
4/5, 5/5, 3/3 for Qwen3.6. The fixed-width `--four` calls preserve the
requested layout; the scheduler enables pruning.

Run the standard `gungnir-concurrent LABEL 1 --loom c4 DIR` client in
A/B/B/A server order under one `scripts/run_gpu.sh --wait 7200 --timeout
1200 --bench` lock. A is the Phase 10 release, B the candidate. Restart
for each row and perform three full warmups per process.

| Arm | C4 tok/s | Accepted / drafted | Max server TTFT ms |
|---|---:|---:|---:|
| A | 123.98 | 623/987 | 298 |
| B | 128.77 | 642/966 | 314 |
| B | 131.80 | 639/960 | 301 |
| A | 127.09 | 628/979 | 297 |

All 16 timed streams completed 400 tokens. Median steady rate increased
from 125.54 to 130.29 tok/s (+3.8%), but B also accepted a larger
fraction of proposals on timestamped prompts. The last A warmup reached
129.84 tok/s. Repeat with three timed passes per process.

## Confirmation and decision

Repeat ABBA under a second exclusive lock, inserting a separate
16-slot, four-predictor, context-512 server after each C4 process.
Use `--clients 16` with four bursts, then one `--clients 16 --turns 3`
run. Burst rates include prefill and queueing. All rates are tok/s.

| Arm | Three C4 passes | Median | Accepted / drafted | Burst median | Three turns |
|---|---|---:|---:|---:|---:|
| A | 131.25, 124.75, 125.64 | 125.64 | 1,905/2,916 | 226.38 | 228.82 |
| B | 129.09, 126.08, 128.02 | 128.02 | 1,881/2,930 | 217.21 | 228.75 |
| B | 131.10, 125.99, 127.45 | 127.45 | 1,927/2,909 | 227.74 | 227.87 |
| A | 128.81, 125.52, 129.32 | 128.81 | 1,867/2,944 | 227.95 | 229.06 |

**Reject confidence pruning.** The median of C4 process medians moved
from 127.23 to 127.73 (+0.4%). The second pair reversed and both
arms spanned roughly 125–131 tok/s. All 48 timed streams completed.
Server statistics count proposals, so these results cannot establish
how many omissions saved work. At 16 live clients the existing scheduler
uses AR, outside the steady pruning path. Burst medians fell from 227.17
to 222.47; three turns were close at 228.94 and 228.31. Neither the
150 C4 nor the 245 burst goal was reached. Retain the release policy.
