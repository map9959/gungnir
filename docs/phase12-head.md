# GUNG-317: exact wide Q6_K head

Baseline `e06bbab`, gfx1151, ROCm Clang 22.0.0, `-O3`. The Phase 11
release and baseline Qwen 4 kernel headers matched by SHA-256. The
[C4 trace](phase12.md#target-verification) measured 3.24 ms at eight
queries. Reading 248,320 × 8 × 210 bytes once at 220 GB/s takes 1.90 ms.

Within each half of a Q6_K block, groups 0 and 2 use different nibbles
of the same low words, as do groups 1 and 3. Unrolling the four groups
and two sub-blocks exposes that reuse and makes the shifts constant.
The half loop stays rolled. The candidate changes only unroll directives;
it preserves both scale multiplications, each FMA, the LDS reduction
order and the entire target vocabulary. No screening or repacking.

## Standalone projection

A temporary HIP probe used synthetic signed queries and Q6_K blocks
(MT19937 seed 317, finite half scales), 2,048 columns and 248,320 rows.
Before timing, each variant matched all 31,288,320 finite baseline logits
across widths 5–16 by float equality. Each sample used one warm-up and
12 projections between HIP events under `run_gpu.sh --bench`. Run the
columns left to right then right to left, repeating width eight at the
end of the sweep. Median sample ms (four samples at eight, two elsewhere):

| Queries | Baseline | Groups + sub-blocks | Also unroll halves | Sub-blocks only |
|---:|---:|---:|---:|---:|
| 5 | 2.943 | 2.559 | 3.386 | 2.977 |
| 6 | 2.966 | 2.573 | 3.365 | 2.967 |
| 7 | 2.970 | 2.568 | 3.361 | 2.949 |
| 8 | 2.982 | 2.625 | 3.435 | 2.998 |
| 9 | 2.986 | 2.646 | 3.350 | 2.993 |
| 10 | 2.996 | 2.660 | 3.340 | 3.004 |
| 11 | 3.001 | 2.712 | 3.353 | 3.006 |
| 12 | 3.013 | 2.728 | 3.353 | 3.000 |
| 13 | 3.021 | 2.756 | 3.364 | 3.025 |
| 14 | 3.027 | 2.804 | 3.492 | 3.016 |
| 15 | 3.136 | 2.900 | 3.591 | 3.211 |
| 16 | 3.219 | 2.918 | 3.620 | 3.206 |

At eight queries the baseline ranged from 2.966 to 3.162 ms and the
group plus sub-block candidate from 2.595 to 2.692 ms. The 0.357 ms
median saving is about 0.8% of the traced 43.73 ms target pass. Only
this candidate advanced to the engine.

At width eight, a separate `rocprofv3` pass with matching ROCm 7.2.1
runtime and AQL libraries recorded 124,160 waves per projection.
In table order, `SQ_INSTS_VALU / SQ_WAVES` was 1,032.5, 971.5, 943.5
and 950. VGPR counts were 96, 168, 256 and 96. Only full unrolling
used scratch (88 bytes). All used 8 KiB LDS. `SQ_INSTS_VMEM` was
unavailable, so these counters cannot quantify low-word load reuse.

## Engine gates and C4 decision

All 36 CTests passed. Qwen 4 `gungnir-batch-test --mtp --four` passed
matched-boundary greedy parity with zero maximum KLD and absolute error,
including mixed MTP with two rejected spans. The separate original-path
prefix diagnostic remained A 0/9, B 5/5, C 5/5, D 3/3. Frozen M4 checks
(depth three, draft prefix 65,536) had zero top-k KLD and maximum absolute
difference, matching 64/64 tokens at each of 512, 2,048 and 4,096 and
300/300 on the printing-press essay.

Real HTTP C4, Qwen4-35B-A3B-UD-Q4_K_XL, `pressure10.sh c4 none q4`,
Phase 11 release A and candidate B under `run_gpu.sh --bench`. Four
predictors, 1,024 context, three warm-ups and two measured runs per
fresh server. All streams completed 400 tokens. Server I/O and major
fault deltas include warm-ups. Sampled power was about 85 W per leg.

| Leg | Steady tok/s, runs 1 and 2 | Mean | Reads GB | Major faults |
|---|---:|---:|---:|---:|
| A1 | 123.03, 119.94 | 121.49 | 1.62 | 74,426 |
| B1 | 126.19, 129.53 | 127.86 | 2.72 | 73,581 |
| B2 | 119.49, 126.72 | 123.10 | 2.26 | 68,962 |
| A2 | 123.39, 130.98 | 127.18 | 2.35 | 60,770 |

**Revert.** The candidate gained 5.2% in the first pair and lost 3.2%
in the second. Pooled medians were 123.21 → 126.45 tok/s, but the
variation between release legs alone exceeded the expected saving.
Every leg incurred substantial I/O and memory pressure. This panel
does not establish a repeatable end-to-end gain.
