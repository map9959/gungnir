# Phase 9.3 — Qwen4 routed MoE prefill

Baseline `7e9c8c1`, ROCm Clang 22.0.0, gfx1151. Measurements use the original
Qwen4-35B-A3B-UD-Q4_K_XL weights, F16 KV, and `gungnir-bench --prompt-tokens
2048`. This prompt repeats a short passage; real conversations can have a
different distribution of expert assignments.

## Method

- Count assignments from `MoERouting::counts` after routing, separately from
  timing. For each layer and expert with count `c`, the number of physical
  rows is `BM * ceil(c / BM)`. Empty experts cost zero rows. Blocks at or above
  `num_tiles` return early and are excluded. The same rows feed both GEMMs.
- Compare against an M3 frozen oracle (top 64 logits and eight greedy tokens).
  The oracle runs prefill twice, once for logits and once for generation.
- Inspect the compiled code object. At BM=64, Q4_K gate/up and Q6_K down use
  112 and 124 VGPRs respectively, 27,904 bytes LDS per block and zero private
  bytes. BM=32 uses 91 and 107 VGPRs and 23,168 bytes LDS. Both fit two blocks
  per 64 KiB CU by LDS capacity. The gate/up ISA issues two 128-bit quant loads
  and waits for them before finishing dequantization.

## Observed routing

Both prefill passes gave the same totals. Across 40 layers there were 655,360
assignments, 5,895 active layer/expert pairs out of 10,240, and 3,388 active
pairs with at most 32 assignments. The busiest expert saw 1,937 rows. The
model uses Q4_K gate/up in 24 layers and Q5_K in 16; down uses Q5_K in 16
and Q6_K in 24. A Q4_K-only change therefore affects gate/up alone.

| Row policy | Tiles | Useful rows / scheduled rows |
| --- | ---: | ---: |
| BM=64 | 14,399 | 71.12% |
| BM=32 | 24,276 | 84.36% |

There are 4,522 BM=64 tiles with at most 32 live rows. Skipping their second
half saves 15.7% of WMMA rows at most. All waves still need to participate in
weight dequantization and block barriers. Switching the whole prompt to BM=32
would repeat weight staging for 68.6% more tiles.

## Baseline trace

The M4 pp2048 rocprofv3 trace (depth 3, draft vocabulary 65,536) contains
40 gate/up and 40 down calls. Summed over prefill, gate/up took **147.57 ms**
(Q4_K 83.09, Q5_K 64.48), down **85.82 ms** (Q5_K 31.39, Q6_K 54.43),
and BF16 combine 18.64 ms. Top-8 selection took 0.65 ms, route construction
1.53 ms and shared router dot 0.56 ms, excluding the dense router projection.
Even eliminating the serial route builder entirely saves under 2 ms. The
separate M3 pp2048 counter capture gives the following raw totals. One Q5_K
call in each projection returned zero for both counters and is excluded.

| Kernel | Valid calls | SQ_WAVES | SQ_INSTS_VALU / wave |
| --- | ---: | ---: | ---: |
| Gate/up Q4_K | 24 | 786,432 | 5,430 |
| Gate/up Q5_K | 15 | 491,520 | 8,208 |
| Down Q5_K | 15 | 983,040 | 1,977 |
| Down Q6_K | 24 | 1,572,864 | 2,326 |
| Top-8 | 40 | 81,920 | 932 |
| Route builder | 40 | 320 | 1,229 |

Wave counts include early returns: the grid reserves 512 tiles per layer,
versus 360 live tiles on average. The occupancy limits above are static;
these counters do not measure VMEM stalls or DRAM bandwidth.

## Candidate screens

HIP events around each phase, mean of the two M3 oracle passes, summed over
40 layers in ms. These instrumented runs screen candidates; event insertion
and synchronization change scheduling, and the GPU lock permits builds.

| Policy | Gate/up | Q4_K portion | Down |
| --- | ---: | ---: | ---: |
| Baseline BM=64 | 148.34 | 83.49 | 86.24 |
| BM=32 | 175.75 | 98.90 | 101.55 |
| Q4_K lookahead | 146.69 | 82.17 | 84.99 |
| Lookahead with lane exchange | 147.14 | 82.70 | 85.24 |

The lookahead variant issued the next two `uint4` loads before processing the
current 64 columns within a superblock. The exchange variant instead had each
adjacent lane load half the next payload and exchange four words with its
partner. Both left down unchanged. Their Q4_K savings (1.32 and 0.79 ms) are
comparable to the variation in down and around 0.1% of warm request time.
Neither justified a production change. Smaller tiles clearly lost.

## Adaptive half-tile ABBA

B retained 64-row staging but suppressed the WMMA loop in waves responsible
for rows 32–63 when `tile.count <= 32`. The branch was wave-uniform, with
both block barriers still unconditional. Only Qwen4 BM=64 dispatch opted in.
A was the unmodified baseline. Warm `--bench` run, M4 depth 3, draft vocabulary
65,536, pp2048, eight generated tokens, one warmup and three timed repetitions
per process. Each process reported 24.516 GiB GPU memory.

| Process | Prefill tok/s median [min, max] | TTFT median (ms) | Total median (ms) |
| --- | ---: | ---: | ---: |
| A | 2125.59 [2124.11, 2127.07] | 963.50 | 1035.09 |
| B | 2136.64 [2060.97, 2136.76] | 958.52 | 1031.18 |
| B | 2132.77 [2066.99, 2141.09] | 960.26 | 1033.04 |
| A | 2121.80 [2048.98, 2123.38] | 965.22 | 1037.36 |

Across six observations per arm, median prefill rose from 2123.74 to 2134.70
tok/s (+0.52%). The mean of process median totals improved by 0.40%. Both B
medians were faster, but the effect was small relative to run variation and
limited to a single highly repetitive prompt. Reverted pending confirmation
on varied routing distributions and prompt lengths.

## Lossless Q4_K repack

A temporary GPU transpose grouped each expert's 512 rows by K superblock,
then by plane: a contiguous 16-byte header per row followed by four planes
of 32-byte payloads per row. It copied bytes exactly and used 288 MiB of
reusable scratch for one gate/up pair. Keeping copies for all 24 Q4_K layers
would add 6.75 GiB, exceeding the 30 GiB working budget at the measured M4
footprint. A permanent layout would need a compatible decode reader.

On identical activations, each layer ran transpose, original gate/up, then
packed gate/up, feeding the packed result into down. Mean summed HIP event
times over the two passes were **65.03 ms** for conversion, **86.16 ms** for
original and **91.04 ms** for packed gate/up. Packed was slower in all 48
comparisons (+5.66% aggregate), even excluding conversion. This fixed-order
screen does not isolate cache effects. Reverted.

## Decision and limits

Retain baseline kernels and layout. `prefill-wmma` and `qwen4-kernels` passed
on the trial builds. The M3 pp2048 oracle gave zero top-64 KLD, zero maximum
logit difference and 8/8 greedy agreement for each variant. The operator tests
exercise shared primitives; the full-model oracle exercised the experimental
Qwen4 dispatches. Only the adaptive variant advanced to end-to-end ABBA.
No MQ4, long-context or Qwen3.6 runs were made; this investigation leaves all
production code unchanged.
