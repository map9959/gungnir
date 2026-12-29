# Phase 10.4 — Grouped routed expert tiles

Base `6b62be2`, gfx1151, ROCm Clang 22.0.0, Qwen4-35B-A3B-UD-Q4_K_XL
with original weights and F16 KV.

## Hypothesis

[Phase 9](phase9-moe.md) measured 14,399 tiles of 64 rows across 40 layers
at pp2048. Switching every tile to 32 rows required 24,276 weight stagings
per output stripe. Instead, partition each expert into 96-row tiles and
round only the final tile up to 32, 64 or 96 rows. This schedules exactly
the same 776,832 rows as the 32-row experiment, while requiring at most
14,399 weight stagings per stripe. The savings depend on expert skew.

For Qwen4 chunks of at least 1,024 tokens, the device route builder writes
three contiguous lists in the existing tile array. Each short list needs
at most 256 entries (one tail per expert); the long list needs at most
256 + floor(32,768 / 96) = 597. Both projections consume the same lists
in three launches each, without a host readback. The extra four launches
per layer and blocks exiting outside the live lists count against any win.

At BM=96 each thread stages three 16-byte activation vectors. Gate/up
reuses activation and weight LDS for the gate epilogue after the final
barrier. Both projections need 32,640 bytes per block, just within the
two-block LDS limit of 64 KiB per CU. Each wave now holds six FP32 WMMA
accumulators instead of four. The quantized layouts, reduction order,
BF16 intermediates and top-eight combine order are unchanged.

## Compiled resources

`llvm-readobj --notes` on the gfx1151 code objects showed zero private
bytes for all four paths in both builds. LDS rose from 27,904 to 32,640
bytes for the largest tiles. VGPR counts per thread:

| Projection | BM=64 baseline | BM=96 grouped |
| --- | ---: | ---: |
| Gate/up Q4_K | 112 | 137 |
| Gate/up Q5_K | 135 | 151 |
| Down Q5_K | 132 | 148 |
| Down Q6_K | 124 | 137 |

## Profiling

The default runtime produced no CSV output. With the ROCm 7.2.1 profiling
runtime, the combined `SQ_WAVES,SQ_INSTS_VALU` and single `SQ_INSTS_VALU`
attempts both aborted in `hsa_ven_amd_aqlprofile_get_info` during queue
creation. For context, the separate Phase 10 release M4 pp2048 captures
(one warmup and one timed pass, 80 calls per stage per counter) gave these
mean sums per pass in raw rocprofv3 counter units:

| Stage | FETCH_SIZE | WRITE_SIZE |
| --- | ---: | ---: |
| Gate/up | 7,897,570 | 327,841 |
| Down | 6,672,730 | 1,304,480 |
| Combine | 1,639,720 | 313,523 |

These are baseline traffic counters only. Grouping can reduce repeated
weight fetches but leaves the down output and combine traffic intact.

Separate `rocprofv3 --kernel-trace --stats` runs succeeded on the profiling
runtime. M3 pp2048, no warmup, one pass, two outputs, summed duration in ms:

| Stage | Release | Grouped total | BM=32 | BM=64 | BM=96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate/up | 149.37 | 154.55 | 34.56 | 15.20 | 104.79 |
| Down | 87.65 | 83.26 | 21.77 | 7.55 | 53.93 |
| Route builder | 1.56 | 1.59 | | | |
| Combine | 19.68 | 19.77 | | | |

Each projection went from 40 to 120 calls. Down saved 4.39 ms, but
gate/up cost 5.19 ms more. The two smaller groups together accounted
for 49.76 ms of gate/up. A future trial could keep the original gate/up
schedule and group down independently; the observed down savings alone
would cover only about 0.5% of the warm pp2048 request's prefill time.

## Correctness and timing protocol

The GPU-locked `prefill-wmma` and `qwen4-kernels` CTests passed. The
operator tests cover shared primitives; full-model comparisons exercised
the grouped dispatch. Frozen M3 checks gave zero top-64 KLD and zero
maximum logit difference at all four lengths: 64/64 greedy matches each
at 512 (short-path control), 2,048 and 4,096 tokens, plus 32/32 on the
8,143-token chat-formatted document from the Phase 9 batching study.

Warm ABBA used `scripts/run_gpu.sh --bench`, M3, `--ctx 9216 --max-tokens 8`,
one warmup per process, three timed repeats per synthetic input and two
per document. A is the Phase 9 release build and B the grouped trial.
Rates and TTFT are means of the two process medians per arm; brackets
show the full timed range in tok/s.

| Tokens | A tok/s | B tok/s | Change | A → B TTFT (ms) |
| --- | ---: | ---: | ---: | ---: |
| 2,048 | 2314.25 [2235.63, 2347.79] | 2284.62 [2226.33, 2325.73] | −1.28% | 884.97 → 896.43 |
| 4,096 | 2201.15 [2196.27, 2263.55] | 2193.59 [2188.63, 2254.63] | −0.34% | 1860.85 → 1867.26 |
| 8,143 first run | 1715.75 [943.84, 2053.92] | 2044.48 [2042.34, 2046.66] | +19.16% | 5262.38 → 3982.93 |
| 8,143 repeat | 2032.88 [1986.61, 2049.99] | 2044.76 [2040.89, 2047.50] | +0.58% | 4006.35 → 3982.38 |

The first document ABBA had process medians 1380.22, 2045.25, 2043.70,
2051.28 tok/s. One 943.84 tok/s baseline observation dominated the
two-repeat summary. Repeating the entire ABBA gave 2018.30, 2045.62,
2043.91 and 2047.46 tok/s. The final A process beat both B processes
in each comparison.

## Decision

Reverted the grouped trial. Both synthetic lengths regressed and the
document repeat fell well short of the 5–10% target. The trial changed
tile size, resource usage and launch count together; these measurements
cannot isolate the cost of each change. No decode, repack or precision
changes were made.
