# GUNG-326: full Q6_K target head

Base `c813190`, candidate `0ff6466`. [Phase 12](phase12-head.md)
measured 3.24 ms for eight queries, against a 1.90 ms weight-read floor
at 220 GB/s. The INT8 WMMA projection used 1,032.5 VALU instructions per
wave. Test whether eliminating the query-scale shuffles and multiplies
offsets the cost of constructing BF16 weight fragments.

The integrated controls (`bd68a17`) found that 235/244 C4 passes
used eight rows (3.26 ms head out of 43.92 ms summed kernels).
MTP mostly used two to four rows, where the INT8 GEMV already took
1.79–1.82 ms. Both regimes matter. The opt-in branch also covers one
row, including the cached M3 protocol in `cb8e4ab`: `target_head`
dispatches by weight type before the legacy narrow/wide split.

At `0ff6466`, set `GUNGNIR_Q4_BF16_HEAD=1` before engine construction to select the
candidate for native Q6_K target projections. It converts the final
FP32 hyperconnection mix to BF16 (nearest even) in the existing
`d_mixed_bf16` workspace. The producer still emits Q8; the target reads
the FP32 mix directly. Draft projections, repacked heads and the default
remain unchanged. Each wave expands signed codes exactly, applies the
FP32 product of the half block scale and signed subscale after each
16-element WMMA dot, then contributes to an ordered eight-wave sum.
The full target uses the same reduction for solo and batched rows.

ROCm Clang 22.0.0, Release `-O3`, gfx1151. Engine object disassembly
contains `v_wmma_f32_16x16x16_bf16`. Code object metadata reports 211
VGPRs versus 94 for the INT8 WMMA kernel, both wave32 with zero spills
and zero private segment bytes. Each uses 8 KiB LDS.

## Operator gate

At `0ff6466`, run `scripts/run_gpu.sh -- ctest --test-dir build -R qwen4-bf16-head -V`.
The test uses MT19937 seed 326 and independent scalar Q6_K decoding.
It accumulates in double twice, using the original FP32 inputs and
independently rounded BF16 inputs. The fixed synthetic gates are
relative L2 ≤0.003 and maximum absolute error ≤0.15 for input rounding,
≤0.000001 and ≤0.0001 for accumulation. Every batched logit must equal
its solo result and each GPU winner must equal the rounded-input
reference winner. A separate 19 × 256 case exercises a partial tile
and a near tie. A zero query exercises exact ties.

**Passed.** All widths 1–17 agreed exactly with solo evaluation, including
the second tile at 17. All winners agreed with the scalar reference. Error
statistics below count each of the 17 distinct inputs once.

| Shape | Error source | Relative L2 | SNR dB | Max absolute |
|---|---|---:|---:|---:|
| 19 × 256 | input rounding | 0.00155226 | 56.181 | 0.00382101 |
| 19 × 256 | accumulation | 6.65e-8 | 143.541 | 2.01e-7 |
| 248,320 × 2,048 | input rounding | 0.00147596 | 56.618 | 0.0263944 |
| 248,320 × 2,048 | accumulation | 9.47e-8 | 140.472 | 2.98e-6 |

The separate M=1 probe passed the `7ba5158` head accumulator limits.
It fed the frozen Phase 11 step-zero `result_norm` FP32 vector directly
to the candidate cast and projection using the original `output.weight`.
Against all 248,320 scalar double sums using independently decoded
weights and BF16-rounded inputs, relative L2 was 1.13523e-7, SNR
138.898 dB and maximum absolute error 2.75934e-6. Both chose ID 11751.

## Isolated screen

Temporary HIP probe, same shape and seed as the full synthetic test,
random signed queries without the zero and tie overrides. A is the
existing Q8 activation path (GEMV through four rows, INT8 WMMA above);
B includes the FP32 to BF16 cast and BF16 WMMA projection. Both assume
the producer has already emitted FP32 and Q8. Exclude argmax. Under
`scripts/run_gpu.sh --bench`, run ABBA in ascending width then BAAB in
descending width. One warm-up per leg, six projections between HIP
events. Report median milliseconds per projection (range), four samples
per implementation.

| Width | A: Q8 (ms) | B: BF16 (ms) |
|---:|---:|---:|
| 1 | 1.779 (1.779–1.783) | 2.345 (2.335–2.378) |
| 2 | 1.799 (1.796–1.801) | 2.394 (2.371–2.450) |
| 3 | 1.823 (1.822–1.825) | 2.458 (2.412–2.514) |
| 4 | 1.908 (1.882–1.913) | 2.446 (2.409–2.559) |
| 5 | 2.973 (2.959–2.982) | 2.516 (2.499–2.536) |
| 6 | 2.940 (2.911–2.985) | 2.473 (2.418–2.496) |
| 7 | 2.963 (2.932–4.401) | 2.497 (2.390–4.696) |
| 8 | 2.975 (2.940–3.860) | 2.481 (2.396–3.472) |
| 9 | 2.974 (2.970–2.990) | 2.514 (2.424–2.596) |
| 10 | 2.980 (2.966–2.995) | 2.532 (2.440–2.581) |
| 11 | 3.016 (3.000–3.020) | 2.548 (2.510–2.598) |
| 12 | 3.034 (3.026–3.047) | 2.566 (2.538–2.586) |
| 13 | 3.023 (2.977–3.034) | 2.560 (2.525–2.624) |
| 14 | 3.027 (3.014–3.038) | 2.599 (2.554–2.611) |
| 15 | 3.048 (3.010–3.066) | 2.559 (2.554–2.574) |
| 16 | 3.059 (3.035–3.074) | 2.601 (2.585–2.610) |

**Revert (`6bb6ffb`).** The eight-row median saving of 0.494 ms
corresponds to about 1.1% of the C4 target kernel sum if it transfers.
Widths seven and eight had outliers in the ascending sweep. At widths
one through four every BF16 leg lost to every Q8 leg. Weighting the
median differences by the trace's 1/9/18/7 MTP passes predicts about
0.60 ms extra per target pass. Switching back to Q8 for narrow rows
would change target arithmetic between solo and batched verification.
Stop at the operator screen. No model timing, rollback, CPU parity or
held-out FP32 scores are claimed. The candidate and its independent
test remain available together at `0ff6466`.
