# Phase 12: narrow Qwen4 hyperconnections (GUNG-310)

The [Phase 12 trace](phase12.md#target-verification) attributed 3.42 ms
per MTP pass to hyperconnections. The screening target was 2.8 ms.
[Phase 10](../09-10-baselines/phase10-megakernel.md) had already combined residual update,
grouped RMSNorm and quantization, and folded the low-rank epilogue into
the up projection. Its largest decode stage was HC up.

## Candidate

Test native Q8 up at widths 1–4 on `e06bbab`. When the residual update
feeds the next mix, keep the four inverse RMS values per token in the
existing scratch space. Write the down projection's Q8 bytes and scales
as before. At collapse, recompute `(residual * inverse RMS) * weight`
in FP32, in stream order. This replaces a 32 KiB normalized write per
row with 16 bytes. Collapse now reads residuals and normalization weights;
the logical write reduction does not establish a DRAM traffic reduction.
Skip the 8 KiB FP32 mixed write on GDN layers without live draft taps.
Attention, routing and draft taps still receive FP32.

Map four up columns to a wave. Each eight-lane group evaluates the
original XOR-16 and XOR-8 reduction steps locally before shuffling by
4, 2 and 1. This preserves the tree while changing load locality and
register lifetimes. Keep the global boundary at down projection: every
column needs all four streams. Leave packed prefill unchanged.

## Method

Release, ROCm Clang 22.0.0, gfx1151, original Qwen4-35B-A3B-UD-Q4_K_XL,
FP16 KV. A is the Phase 11 release (`050f239`); B is the candidate.
Use the four [real prompts](phase11-draft.md), M4 depth 3, 65,536 draft
rows, 8,448 context, `--stop-eos --memory-stats --spec-stats`. Each leg
starts a fresh process per prompt, with one warm-up and three timed runs
under the exclusive benchmark lock. Compare means of leg medians.

## Correctness

All five Qwen4 and DFlash2 CTests passed. The operator test covers
widths 1–4, including an all-zero low-rank group. It compares residuals,
down inputs, injection, FP32 collapse and Q8 outputs against the split
path and checks Q8-only output separately.

The four-slot MTP test passed isolated greedy parity, 16 verification
rows and two rejected spans with maximum AR KLD zero. Its separate
original-path prefix diagnostic reported 0/9, 5/5, 5/5 and 3/3. Both
MTP and depth-seven hybrid matched all 684 frozen greedy IDs across the
four texts. MTP also matched 32/32 on the 8,143-token serialized
reference at context 9,216. All nine checks had zero initial top-64
KLD and maximum logit difference.

## Warm decode

First ABBA, tokens/s, median [min, max]:

| Prompt | A1 | B1 | B2 | A2 | Gain |
|---|---:|---:|---:|---:|---:|
| Essay | 68.91 [68.76,68.92] | 69.43 [69.28,69.44] | 69.38 [69.23,69.40] | 68.75 [67.70,68.83] | 0.84% |
| Code | 114.14 [113.46,115.63] | 116.68 [115.22,116.73] | 116.55 [103.02,116.69] | 114.88 [114.02,115.39] | 1.84% |
| Reasoning | 113.55 [112.62,114.08] | 114.84 [113.87,115.26] | 114.75 [113.80,115.40] | 113.55 [112.63,114.09] | 1.09% |
| JSON | 117.85 [116.79,118.29] | 118.94 [118.00,119.56] | 119.13 [118.06,119.60] | 118.34 [116.60,118.35] | 0.80% |

The slow B2 code run put mean verification time for that leg at
1,030 ms versus 1,000 ms for A2. Both arms had zero timed major faults
and 16 KiB of timed reads. Host full memory pressure totaled 7.46 ms
for A and 5.56 ms for B. Approximate median sampled power across whole
processes was 85.03/85.04 W. Essay TTFT medians were 76.12–76.24 ms.

Repeat with the same settings:

| Prompt | A1 | B1 | B2 | A2 | Gain |
|---|---:|---:|---:|---:|---:|
| Essay | 48.20 [33.12,68.61] | 69.36 [64.98,69.37] | 69.18 [67.24,69.37] | 68.86 [68.12,68.87] | excluded |
| Code | 114.05 [102.99,115.70] | 115.84 [115.17,116.85] | 115.75 [115.26,116.60] | 114.94 [114.04,115.51] | 1.14% |
| Reasoning | 113.48 [112.75,114.03] | 114.39 [110.82,115.19] | 114.28 [113.74,115.08] | 113.13 [112.48,113.96] | 0.91% |
| JSON | 117.33 [116.68,118.19] | 118.56 [114.24,119.58] | 117.90 [116.23,118.63] | 116.94 [116.70,118.04] | 0.93% |

Exclude the repeat essay comparison from the speedup estimate. A1
had 589 ms of full host memory pressure during two slow timed requests,
after 6,063 major faults during warm-up. Across all repeat timings A/B
had 11/12 major faults, 132/112 KiB of reads, 729/21 ms of full pressure
and approximately 85.02/85.06 W sampled process medians. Last-run
acceptances/proposals stayed at 148/307, 93/98, 92/99 and 95/95 in
table order throughout both experiments.

## Decision

**Keep the narrow Q8 change.** Gains are below 3%, but both B medians
beat both A medians for each prompt in both runs. No new allocation or
dispatch is needed. A separate `rocprofv3` essay trace used one warm-up
and one timed generation. From target embedding through stage-two argmax,
each of the 151 timed passes contained 81 fused Q8 up calls. Median
summed HC dispatch time was **3.109 ms**, versus the earlier Phase 12
baseline of 3.42 ms. The 2.8 ms target remains open. Split-K down,
fused up and combined residual/norm medians were 1.254, 1.267 and
0.569 ms respectively. Width-three up reported 72 VGPRs, 2,560 bytes
LDS and zero scratch. Profiling reduced throughput to 34.67 tok/s;
use the unprofiled comparisons for user-visible gains.
