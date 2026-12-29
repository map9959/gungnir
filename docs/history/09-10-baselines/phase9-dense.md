# Phase 9.5: Qwen4 Q8 dense prefill

Baseline `7e9c8c18`, gfx1151, ROCm clang 22.0.0, Qwen4-35B-A3B
UD-Q4_K_XL, M4 depth 3, draft vocabulary 65536, no repack, deterministic
2048-token prompt and 24 generated tokens.

The initial rocprofv3 trace attributed 767.45 ms (48.63%) to 340 Q8
128×128 plain-store GEMMs. Dispatch 670 alone took 381.956 ms. The other
39 calls with the same shape took 60.85 ms **combined**. The trace gives
no cause for that outlier. Use warm wall-clock measurements for decisions.

| Output rows | K | Calls | Total ms | Median ms |
|---:|---:|---:|---:|---:|
| 260 | 8192 | 80 | 122.98 | 1.549 |
| 512 | 2048 | 100 | 46.00 | 0.242 |
| 2048 | 4096 | 40 | 442.80 | 1.523 |
| 8192 | 256 or 2048 | 90 | 53.56 | 0.392 |
| 12288 | 2048 | 30 | 102.11 | 3.396 |

Grid X identifies padded output width; matrix dimensions come from the
projection call sites. The 260-row HC down projection launches only 48
blocks at this prompt length, with four useful columns in the last tile.
Its input alone is 32 MiB, about 0.15 ms at 220 GB/s for one read.
The 12288-row projection sustains about 30 TFLOPS at the median.

The baseline uses 224 VGPRs, zero scratch and 40 KiB LDS per 256-thread
block, allowing one block per 64 KiB CU. Test issuing the following
K=32 tile's VMEM reads before WMMA, deferring dequantization and LDS
writes until after consumption. This trades an extra barrier for 20 KiB
LDS and avoids branching around partial input loads.

## Shape selection

The all-shape trial reduced VGPRs to 144 with 20 KiB LDS and zero
scratch. The table compares mean dispatch durations from a four-pass
baseline trace (2048+1) and a single trial trace (2048+24). Separate
M3 pp2048 baseline counters show the instruction count per wave. These
are diagnostic runs; use paired M4 timing to evaluate the final dispatch.

| Rows × K | SQ_WAVES | SQ_INSTS_VALU/wave | Baseline ms | Trial ms |
|---|---:|---:|---:|---:|
| 260 × 8192 | 384 | 32051 | 1.520 | 1.535 |
| 512 × 2048 | 512 | 11027 | 0.464 | 0.361 |
| 2048 × 4096 | 2048 | 21395 | 1.559 | 1.931 |
| 8192 × 256 | 8192 | 1955 | 0.391 | 0.308 |
| 8192 × 2048 | 8192 | 11027 | 2.239 | 1.984 |
| 12288 × 2048 | 12288 | 11027 | 3.442 | 3.249 |

Retain double buffering for K > 2048. For the 260-row projection there
are too few blocks to exploit much additional residency. The 2048 × 4096
regression outweighs any benefit from higher theoretical occupancy there.
The trial keeps BF16 rounding and the WMMA reduction order unchanged.

On the selected dispatch, the first four M3 pp2048 prefetch launches
showed 1698 VALU instructions per wave for HC up (down from 1955) and
8418 for the 12288- and 512-row projections (down from 11027). Wave
counts were unchanged. The 260- and 2048-row projections retained
their original VGPR, LDS and instruction counts.

## Decision

Keep register prefetch for Qwen4 plain-store Q8 128×128 launches with
K ≤ 2048 and at least 1024 tokens. The lower token bound is conservative;
only 2048 and 4096 were timed. Other dispatches retain the existing path.
`prefill-wmma` passed (generic path); the Qwen4 M4 frozen 2048+24 oracle
gave top-64 KLD 0, max absolute difference 0 and 24/24 greedy matches.

The integrated build before the 4K batching change passed 34/34 CTests,
including a direct comparison of both Q8 schedules on a 137 × 511 output
with K = 2048. Poisoning the output before launch catches unwritten elements
in both partial tiles. M4 with 65,536 draft rows also matched all 384 greedy
tokens from six M3 references (Qwen4 and Qwen3.6 at 512, 2048 and 4096);
prompt top-64 KLD and maximum logit difference were zero throughout.

Warm M4 `gungnir-bench` ABBA, one warmup and three timed repetitions per
process, 24 output tokens. Prefill tok/s below are process medians with
min–max. Gains compare the means of the two process medians per variant.

| Prompt | A | B | B | A | Gain |
|---|---:|---:|---:|---:|---:|
| 2048 | 2112 (2054–2128) | 2128 (2072–2171) | 2112 (2083–2167) | 2083 (2041–2114) | +1.08% |
| 4096 | 1966 (1963–1990) | 2004 (1983–2033) | 2000 (1982–2002) | 1963 (1962–1988) | +1.95% |

Mean of process median TTFT fell from 976.6 to 966.1 ms at 2048 and
2085.3 to 2045.5 ms at 4096. The 2048 ranges overlap substantially.
The shared expert accounts for part of the 512-row traffic, so a fused
shared expert may reduce the incremental gain.
