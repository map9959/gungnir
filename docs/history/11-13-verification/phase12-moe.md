# GUNG-312: packed fragments for routed prefill

Base `e06bbab`, Phase 11 release control (`050f239`, identical inference
sources), gfx1151, ROCm Clang 22.0.0. Original Qwen4-35B-A3B-UD-Q4_K_XL,
FP16 KV, M3.

## Budget

The [Phase 12 trace](phase12.md#real-8k-prefill) has four generations.
Summing the third generation (second timed, 8,143 tokens) gives:

| Projection | Dispatches | GPU ms |
| --- | ---: | ---: |
| Gate/up Q4_K | 48 | 353.38 |
| Gate/up Q5_K | 32 | 249.94 |
| Down Q5_K | 32 | 127.15 |
| Down Q6_K | 48 | 199.86 |

Reaching 800 ms from 930.34 ms requires saving 17.8% of the Q4_K and
Q5_K time if Q6_K stays fixed.

## Experiment

The baseline assigns adjacent lanes to different nibble planes of the
same 32 packed bytes. Each lane loads both 16-byte vectors, selects one
plane and applies one scale/min pair. The trial assigns one vector to
each lane and expands both planes. Packed masks extract four quants at
a time, including the fifth bit for Q5_K. Each lane writes two separate
16-element BF16 fragments to the original LDS layout. This halves lane
payload loads for the quant planes while doubling scale/min calculations.
The lanes already shared cache lines, so external traffic may change little.

Unlike the [Phase 11 trial](phase11-moe.md), this keeps the split waves
and gate exchange. The tile shapes, two barriers per K step, FP32 FMA,
BF16 rounding, WMMA order, consumer indexing and decode are unchanged.

## Checks and compiled resources

`prefill-wmma` and `qwen4-kernels` passed. Frozen top-64 KLD and maximum
logit difference were zero for 512, 2,048 and 4,096 tokens (64/64 greedy
each) and the 8,143-token document (32/32). These are internal references.

For 64-row tiles, `llvm-readobj --notes` reports gate/up VGPRs changing
from 112 to 111 for Q4_K and 135 to 110 for Q5_K. Down Q5_K drops from
132 to 107. All three have zero private bytes in both builds.

## Warm real-text measurements

`gungnir-bench --ctx 9216 --max-tokens 8 --warmup 1 --memory-stats`,
chat-formatted `doc_2000.txt` and `doc_8000.txt`. A is the release,
B the trial. Each panel holds one exclusive `--bench` lock. Values are
the means of the two process medians per arm, with all timed rates in
brackets. ABBA used three timed generations per process and BAAB five.

| Tokens | Order | A tok/s | B tok/s | Change | A → B TTFT ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,167 | ABBA | 2560.97 [2478.34, 2609.96] | 2605.98 [2492.13, 2638.50] | +1.76% | 846.18 → 831.55 |
| 8,143 | ABBA | 2399.30 [2374.71, 2410.14] | 2418.39 [2415.95, 2431.38] | +0.80% | 3393.92 → 3367.12 |
| 2,167 | BAAB | 2467.16 [2420.00, 2601.53] | 2486.65 [2455.89, 2634.66] | +0.79% | 878.34 → 871.46 |
| 8,143 | BAAB | 2398.56 [2327.44, 2405.14] | 2419.93 [2069.03, 2542.83] | +0.89% | 3394.96 → 3364.99 |

The first 8K BAAB trial process incurred 289 major faults across three
generations, including the slowest TTFT (3,936 ms). All other timed
generations had zero major faults. Across both panels, A/B timed reads
totaled 11,759,616/139,264 bytes at 2K and 12,288/36,896,768 bytes at
8K. Peak per-generation host memory full stalls were 4.43/9.92 ms and
4.32/11.40 ms respectively. Power was not sampled.

As a sensitivity check, pool only generations with zero major faults
and zero storage reads. Median TTFT falls from 873.81 to 866.89 ms at
2K (15/14 samples) and 3394.45 to 3367.10 ms at 8K (15/12 samples).

**Keep.** Both trial process medians beat both controls in each panel
at each length. The gain is small, but repeats in both orders and the
shared helper removes duplicated unpack code. Individual timings overlap.
There is no candidate GPU trace establishing the 800 ms routed target;
the 27–30 ms 8K TTFT reduction is well short of the 130 ms budget.
