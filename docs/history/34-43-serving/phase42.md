# Phase 42: table, code and four-stream throughput

Baseline `c012440`, [Phase 41](phase41.md). Keep the original
Q4_K_XL shards and Q8_0 DFlash2 model, greedy target verification,
FP16 KV, 32 GiB cap and 2 GiB reserve. Separate experiments from
the frozen natural-answer evaluation. Use the same gfx1151 device
and ROCm Clang 22 Release build on both sides.

## GUNG-560 and GUNG-559: Q4_K gate/up

Collect `rocprofv3` `FETCH_SIZE` on `gungnir-bench --model "$model"
--dflash2 "$draft" --prompt "$prompt" --max-tokens 256 --reps 1
--warmup 0 --spec-stats`. Use lines 7 and 1 respectively of
[the fixed-work panel](../../benchmarks/prompts/phase36-prompts.txt). Group streaming
Q4_K gate/up by grid Y (8 × target width). These totals exclude
prefill. Fetch is the raw counter in KiB × 1,024, not DRAM traffic.

| Target width | Table calls | ms | GB | Code calls | ms | GB |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 48 | 4.00 | 0.406 | 480 | 34.37 | 3.512 |
| 3 | 48 | 4.31 | 0.448 | 432 | 39.77 | 4.247 |
| 4 | 1,512 | 176.03 | 18.719 | 1,464 | 163.22 | 17.277 |
| 8 | 24 | 4.43 | 0.466 | 24 | 3.98 | 0.412 |

Profiling triggered fallback after four DFlash2 cycles on tables
and three on code. Use these traces to identify work, not to infer
the unprofiled mix. At width four, 24 Q4_K layers took 2.79 and
2.68 ms/pass. The 30 GDN input projections took 3.57 and 3.58 ms;
at 26.88 MB each this already represents about 225 GB/s of logical
payload. Focus on gate/up where the reader also exchanges data
within each wave.

### One exchange per pair

`f7a2792` reads the same 32 bytes per four lanes. Number words
0–7. Load pairs starting at 0, 4, 2 and 6. Even lanes keep the
first word and odd lanes keep the second. Swap the unused words
between adjacent lanes with a single DPP operation. This produces
the original `(i, i+4)` pair for lane `i`. The previous
[four-move experiment](../24-26-accuracy/phase24-503.md) kept consecutive owners
and exchanged both halves twice. Keep the native layout, integer
dots, FP32 order, reductions and quantizer. A 5% improvement on
the width-four Q4 work would save about 0.14 ms per pass.

Disassembling the gfx1151 code objects confirmed the change. In
both streaming Q4 kernels, static `ds_bpermute` instructions fell
from 133 to 5 and `quad_perm` rose from 40 to 72. The adjacent
and nonadjacent variants went from 91 and 78 `s_waitcnt` instructions
respectively to 61 each. Both still used 223 VGPRs, 46 SGPRs,
zero private bytes and 114 global loads. These are static counts;
the number of executed instructions depends on expert fanout.
The candidate passed 43/43 CTests and all 300 oracle tokens with
zero top-k KL and maximum absolute error.

Native `generate_m4`, 4,096 context, depth seven, 65,536 draft
vocabulary, no separate warmup, ignore EOS. Use the 16 alternating
prompts below. All 8,192 IDs per leg matched A1.

| tok/s | A1 | B1 | B2 | A2 | Pooled change |
|---|---:|---:|---:|---:|---:|
| Code | 132.865 | 133.152 | 133.116 | 133.086 | +0.12% |
| Tables | 195.876 | 195.839 | 195.691 | 195.583 | +0.02% |
| Both | 158.332 | 158.523 | 158.449 | 158.392 | +0.08% |

The priority queue request used 99 DFlash2 cycles in A1 and 60
in every other leg. Total passes changed from 188 to 190. The
other requests matched in both counts. The timing-based fallback
therefore complicates attributing the small code difference.

`gungnir-verify-width "$model" 12 --tokens` matched counts and
tokens across ABBA for widths 1–4, 8, 12 and 16. Average the two
warm repetitions per process. Four-slot width eight took 26.213,
26.173, 26.207 and 26.197 ms/cycle. Width 16 took 41.007, 41.006,
41.034 and 41.025 ms. Both paired differences changed sign.
Leave `f7a2792` on the trial branch.

### Matched verification passes

On the unchanged baseline, alternate eight code and eight table
prompts, then issue five structured records. Use the five original
pairs from [Phase 36](../../benchmarks/prompts/phase36-prompts.txt) followed by the three
additional pairs from the Phase 39 screen. Start fresh servers in
Gungnir, Loom, Loom, Gungnir order. Use the Phase 41 fixed-work
settings, a 300-token essay warmup and 512 outputs per prompt.

Difference Loom's cumulative `traversals`, `draft_proposed_tokens`
and `draft_accepted_inputs` after each response, starting with the
warmup. Subtract one prefill traversal. Take Gungnir cycles, drafted
and accepted counts from `--request-stats`. Require passes plus
accepted inputs to equal 511 per sample. Divide total commitments
and HTTP decode time by total passes separately. The resulting ms
per pass includes proposal, verification, commit and delivery.
Different widths and continuations can change both columns.

Exclude the first incomplete sequence: Loom closed the connection
on the startup check. Repeat the entire sequence with the same
29,184 MiB Loom budget. All 84 measured requests passed the length
and accounting checks. Prompt token counts matched across all legs.
Pool the two runs per engine by elapsed time. G = Gungnir, L = Loom.

| Work | G1 / G2 tok/s | L1 / L2 tok/s | Pooled G / L | Passes G / L | Commits/pass G / L | ms/pass G / L |
|---|---:|---:|---:|---:|---:|---:|
| Code | 132.94 / 133.04 | 139.79 / 140.32 | 132.99 / 140.05 | 2388 / 2462 | 3.424 / 3.321 | 25.74 / 23.71 |
| Tables | 195.42 / 195.75 | 214.43 / 214.53 | 195.59 / 214.48 | 1388 / 1368 | 5.890 / 5.977 | 30.12 / 27.87 |
| Records | 157.45 / 157.82 | 166.15 / 166.31 | 157.63 / 166.23 | 1224 / 1196 | 4.175 / 4.273 | 26.48 / 25.70 |

| Work | Accepted / proposed G | Accepted / proposed L | G draft / verify seconds |
|---|---:|---:|---:|
| Code | 5788 / 8658 | 5714 / 8082 | 9.20 / 52.03 |
| Tables | 6788 / 7918 | 6808 / 7858 | 6.09 / 35.55 |
| Records | 3886 / 4914 | 3914 / 5674 | 4.58 / 27.72 |

The five original pairs alone pooled 127.66 vs 135.86 tok/s
on code and 184.41 vs 205.47 on tables. The three extra pairs
pooled 142.94 vs 147.65 and 217.56 vs 231.39 respectively. Keep
these separate from the general 50-prompt comparison.

Gungnir already needed fewer passes on code. For tables, matching
Loom's pass count at current cost would save only 0.60 seconds
of the 3.68-second gap. At unchanged yield, parity requires
reducing each pass by about 1.30 ms on code and 2.65 ms on tables.
The stage totals favor investigating verification. Loom's counters
do not isolate the source of the time difference.

## GUNG-562: price four independent assisted drafts

Test the [four-stream proposal budget](../optimization-history.md#what-would-justify-concurrent-dflash2)
before adding rings or rollback state. Use four tables (lines
7, 17, 27, 37), four coding prompts (1, 11, 21, 31) and four
timestamped lighthouse essays. Generate 400 tokens per request
ignoring EOS, context 1,024. In a diagnostic build only, keep the
assisted selector, truncate its seven candidates to three before
verification and suppress fallback. Advance each stream by its
own accepted prefix plus the anchor. At the end truncate to the
remaining budget. Require cycles plus accepted proposals to equal
399 per request.

Compare the resulting IDs against real four-slot MTP at two or
four rows per stream. Reset and prefill each slot separately, then
time synchronous `batch_speculate_multi` until a stream lacks room
in the 400-token reference for a complete pass. Repeat and report
the second run. This measures MTP, including proposal and commit.
The independent DFlash2 runs estimate yield only. They do not
measure concurrent DFlash2.

The first diagnostic incorrectly required a draft on every pass.
Exclude that run. A final one-token pass has depth zero. The
corrected check counted at most one such pass per request and
required all other passes to use DFlash2. Both builds passed
the frozen token comparison during qualification of this phase;
the diagnostic's 43 CTests and oracle ran with its override off.
All compared MTP IDs matched the independent references.

For four continuously occupied slots, sum `399 / passes` across
the four independent requests. Divide by 0.230 to get the cycle
budget at 230 tok/s. This assumes the same mean acceptance in
each stream throughout the overlap.

| Work | Independent passes | Expected commits | Budget ms | MTP 8 ms / tok/s | MTP 16 ms / tok/s |
|---|---|---:|---:|---:|---:|
| Tables | 106, 102, 109, 126 | 14.50 | 63.06 | 32.64 / 236.57 | 50.81 / 274.76 |
| Code | 137, 154, 156, 140 | 10.91 | 47.44 | 32.05 / 220.38 | 49.45 / 210.87 |
| Essays | 194, 174, 171, 199 | 8.69 | 37.77 | 29.40 / 226.54 | 44.95 / 194.22 |

For essays the estimated budget leaves only 1.26 ms above the
historical 36.52 ms target device sum. Even one assisted draft
averaged about 4.2 ms in these solo runs. Code would need to
beat the complete width-16 MTP cycle by 2.01 ms. Tables have
headroom, but the existing MTP engine already exceeded 270 tok/s
at that width. Test MTP scheduling first. No shared DFlash2 state
was added.

### Automatic width for predictable streams

At eight rows, first-proposal acceptance was 93.0% for tables,
76.6% for code and 66.5% for essays. At 16 rows the respective
commit counts were 13.96, 10.43 and 8.73 per pass. A blanket
increase would repeat the [essay regression](../11-13-verification/phase12-schedule.md).

Trial `1897143` records the last 32 first-proposal outcomes per
request, initially all misses. Require at least 116 hits out of
128 across four ready streams before offering three proposals per
stream. Recheck every pass. Keep the one-proposal cap otherwise.
Require depth three, no probability cutoff, 12 snapshots, 16 rows,
and room for four tokens on each stream. Never inspect prompt text.

Use the Phase 41 four-stream HTTP setup in ABBA order with five
timed changing essay windows per leg after warmup. Then run two
windows per group without further warmups: the original tables and
code above, followed by separate groups using lines 47 and 41
respectively plus the alternating table and code prompts from
[Phase 39](../../benchmarks/prompts/phase39-prompts.txt). Use the exact structured prompts
without timestamps. Each window requires four 400-token streams.

| Work | Windows per build | Baseline mean (range) tok/s | Adaptive mean (range) tok/s | Mean first text ms, A / B |
|---|---:|---:|---:|---:|
| Essays | 10 | 219.88 (215.40–227.19) | 218.61 (215.92–221.07) | 219.81 / 220.44 |
| Tables | 4 | 235.50 (235.38–235.71) | 263.83 (259.39–265.76) | 305.16 / 303.10 |
| Code | 4 | 219.42 (219.14–219.67) | 219.89 (219.70–220.10) | 220.90 / 219.36 |
| Additional tables | 4 | 242.12 (241.00–242.81) | 287.94 (285.89–290.96) | 302.61 / 304.85 |
| Additional code | 4 | 236.88 (236.07–237.64) | 238.32 (237.03–239.89) | 224.03 / 223.48 |

All 208 timed streams completed 400 tokens. Essay and table streams
had 400 content events each. Code had 388–400 events with the same
counts per prompt in every leg. The [overlap metric](../../../bench/concurrent_window.hpp)
prorates tokens by the fraction of events inside the common window.
Essay per-stream rates spanned 52.81–57.80 and 52.40–57.83 tok/s.
Both builds reported 23.91 GiB allocated at startup with 12 snapshot
rows. Neither baseline leg reached 16 rows. In each candidate leg,
all table and additional code requests did, and no essays or original
code requests did. No scheduler errors or cancellations were logged.

Table gains were 12.0% and 18.9%. The essay means differed by
−0.58% with overlapping ranges. Keep the standard essay gate at
230 tok/s; the separate table results do not satisfy GUNG-562.

Retain the automatic policy in `0964476`. The candidate passed
43/43 CTests, 300/300 oracle tokens with zero top-k KL and maximum
absolute error, and `gungnir-batch-test "$model" --four --mtp
--scheduler` (stalled reader, cancellation and slot reuse). In a
separate native check, submit each of the four structured groups
to `BatchScheduler` concurrently within the group, 400 tokens per
request. All 6,400 token IDs matched the unchanged scheduler.
Both table groups and the additional code group reached 16 rows.
The solo engine and its speculation settings remain unchanged.
