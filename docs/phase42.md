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
[the fixed-work panel](phase36-prompts.txt). Group streaming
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
[four-move experiment](phase24-503.md) kept consecutive owners
and exchanged both halves twice. Keep the native layout, integer
dots, FP32 order, reductions and quantizer. A 5% improvement on
the width-four Q4 work would save about 0.14 ms per pass.

## GUNG-562: price four independent assisted drafts

Test the [four-stream proposal budget](optimization-history.md#what-would-justify-concurrent-dflash2)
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
