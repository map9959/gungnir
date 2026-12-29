# Phase 10.3: Qwen4 Q8 dense prefill (GUNG-284)

Baseline `6b62be2`, gfx1151, ROCm clang 22.0.0, original UD-Q4_K_XL weights.
The live M4 pp2048 trace (depth 3, 65,536 draft rows, one warmup and one
measurement, one generated token) gives the following averages per pass.
These include cold dispatches; use unprofiled ABBA for throughput.

| Output width × K | Calls | Time (ms) | VGPRs | LDS (KiB) |
|---|---:|---:|---:|---:|
| 260 × 8192 | 80 | 127.88 | 224 | 40 |
| 2048 × 4096 | 40 | 73.25 | 224 | 40 |
| 12288 × 2048 | 30 | 95.23 | 144 | 20 |
| 8192 × 2048 | 10 | 19.81 | 144 | 20 |
| 512 × 2048 | 20 | 3.41 | 144 | 20 |

HC down computes 260 columns in three 128-wide tiles. Its 48 workgroups
leave most of the 40 CUs idle during the last round if each CU takes one
workgroup (40 KiB out of 64 KiB LDS). Useful throughput is just 5.46 TFLOPS
versus 33.3 TFLOPS on the 12288-wide projection. A narrower tile could
both reduce padding and spread the work more evenly. Splitting K would
change accumulation order, so keep each output's full sequence of BF16
WMMA instructions on one wave.

The shared M4 `FETCH_SIZE` pass averaged 47.06 MiB per HC down dispatch
(160 calls), compared with 32 MiB of BF16 activations plus 2.16 MiB of
Q8 weights. Treat the SDK metric as cache traffic, not a measurement of
LPDDR bandwidth. A separate `SQ_WAVES,SQ_INSTS_VALU` M3 run (pp2048+1,
no warmup, one rep) confirmed 384 waves and 12,307,696 VALU instructions
per HC down call, versus 12,288 waves and 103,440,384 VALU instructions
for 12288 × 2048. The profiler required matching 7.2.1 HIP/HSA and AQL
libraries; the default environment produced no records.

## Tile and layout screen

An isolated HIP event test used four warmups and 24 measured launches per
shape on repeated buffers. Each candidate first matched the original FP32
output on all elements after poisoning its destination. Times in ms:

| Tokens × N × K | Original | 64 register prefetch | 96 register prefetch | 128 register prefetch |
|---|---:|---:|---:|---:|
| 512 × 260 × 8192 | 0.249 | 0.121 | 0.144 | 0.176 |
| 2048 × 260 × 8192 | 0.628 | 0.594 | 0.484 | 0.548 |
| 4096 × 260 × 8192 | 1.962 | 2.835 | 2.942 | 2.695 |
| 2048 × 2048 × 4096 | 1.237 | — | 1.434 | 1.563 |
| 2048 × 12288 × 2048 | 3.361 | — | — | 3.759 |

The original 64×64 kernel also lost on HC down at 2K and 4K (0.729 and
3.837 ms). Reject the general projection changes: even the shape-specific
128 variant without the original grid swizzle regressed at large N.
Repeated 2K loads are much faster than HC down in the model. At 4K the
activation alone takes 64 MiB and adjacent pairs of lanes read 16 KiB
apart. Test writing the preceding combined RMSNorm output directly as
`[256][tokens][32]`, so each wave loads 16 adjacent 64-byte segments.
HC up also reads this layout. No extra allocation or transpose kernel.

With the packed input, the same isolated test gave:

| Tokens | Original | Packed 64 | Packed 96 | Packed 128 |
|---|---:|---:|---:|---:|
| 512 | 0.248 | 0.119 | 0.148 | 0.179 |
| 2048 | 0.632 | 0.433 | 0.393 | 0.475 |
| 4096 | 1.964 | 0.839 | 0.989 | 1.054 |

Only the projection is timed here. The model measurement also includes
the cost of changing the producer stores and HC up reads. The first
integrated trial uses 96×96 across lengths: six wave32s per block, each
covering 48 tokens × 32 columns. Each thread fetches 16 activations and
16 weights for the next step before computing on the previous 32-wide
tile. A single 15 KiB LDS stage holds activations and dequantized weights.
Inactive rows clamp their loads to the last valid row and skip stores.

## Integrated checks

`5a96fd0` changes Qwen4 only. Use packed activations when combined norm
feeds a Q8_0 260 × 8192 down projection followed by Q8_0 up, above 64
tokens. Standalone norm (including after PLE), repacked weights and the
shared Qwen3.6 implementation retain their existing layouts.

`prefill-wmma` and `qwen4-kernels` passed. The latter checks both packed
consumers against the original kernels on 133 tokens, including a partial
last token tile and a partial last output tile. M3 frozen checks at 512,
2048, 4096 and 8143 real-text tokens all gave zero top-64 KLD and zero
maximum logit difference, with 64/64, 64/64, 64/64 and 32/32 greedy matches.
The real-text reference used serialized copies. The multi-span dispatch
uses the same producer/consumer selection but was not timed separately.

## Warm ABBA

Release A and candidate B, `scripts/run_gpu.sh --bench`, one process per
observation with `--mode m3 --ctx 9216 --max-tokens 2 --warmup 1`.
Synthetic prompts use `--prompt-tokens`; the real document uses
`--prompt-file`. Rates are means of two process medians in tokens/s
with extrema across timed samples. TTFT is the mean of process medians.

| Tokens | Reps/process | A | B | Change | TTFT ms A → B |
|---:|---:|---:|---:|---:|---:|
| 512 | 3 | 1914.4 [1903.6, 1921.8] | 1975.3 [1946.8, 1978.2] | +3.2% | 267.5 → 259.2 |
| 2048 | 3 | 2320.7 [2238.8, 2346.1] | 2531.4 [2420.3, 2579.7] | +9.1% | 882.5 → 809.1 |
| 4096 | 2 | 2246.7 [2208.9, 2294.0] | 2368.9 [2325.6, 2412.0] | +5.4% | 1823.6 → 1729.6 |
| 8143 | 1 | 2050.6 [2043.3, 2057.9] | 2165.0 [2159.9, 2170.1] | +5.6% | 3971.1 → 3761.2 |

Keep the packed 96×96 path. Both B observations beat both A observations
at every length with 24.121 GiB reported throughout. The best gain falls
short of the 10–18% target. Only two timed samples per arm support the
real-text result. Packed 64 was faster in isolation at 512 and 4096, but
there is no end-to-end evidence for switching geometry by length.
