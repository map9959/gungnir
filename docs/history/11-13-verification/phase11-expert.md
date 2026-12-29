# Phase 11.1: packed expert gate/up

Control: integrated Phase 10 (`d924222`), Qwen4-35B-A3B-UD-Q4_K_XL,
original weights and FP16 KV, Release, ROCm Clang 22.0.0 on gfx1151.

**Decision: revert both trials.** Neither reached the 8% decode goal or
the 3% retention threshold. The larger gain required a second metadata
load path in the shared quantization helper for 1.15% on one prompt.

## Hypothesis

[Phase 10](../09-10-baselines/phase10-verify.md#observed-routes) found that most packed
experts serve one or two consumers on prose. The singleton path computes
gate and up separately. Reuse the solo paired dot with the input offset
`slot[0] / 8` to share activation loads, scales and integer sums. For two
consumers, use two fixed accumulators per projection with mask `3` instead
of testing four dynamic slots. The three- and four-consumer cases retain
the original loop. Both changes preserve the superblock, wave and final
expert reduction orders. Routing, scheduling and weight layout stay fixed.

## Measurement

Use `rocprofv3` with `SQ_WAVES,SQ_INSTS_VALU` on the
[printing press essay](../09-10-baselines/phase9.md#reproducing-the-diagnostics) with 32
outputs, no warmup and one repetition. Select mode 2 of
`qwen4_moe_gu_silu_quant_kernel` and infer verification width from
grid size divided by 32,768 (16 groups × 8 slots × 256 threads).
Exclude prefill and solo dispatches. Counter collection changes timing;
use separate unprofiled runs for throughput.

Mean per packed dispatch, control → paired singleton and fixed pair.
Both traces had 15 cycles and 16/31 accepted drafts.

| Type | Rows | Samples per build | VALU instructions (M) | Profiled µs |
|---|---:|---:|---:|---:|
| Q4_K | 2 | 72 | 4.85 → 4.33 | 96.6 → 85.7 |
| Q4_K | 3 | 192 | 6.49 → 6.52 | 134.0 → 130.0 |
| Q4_K | 4 | 96 | 8.64 → 8.40 | 163.0 → 157.5 |
| Q5_K | 2 | 48 | 5.41 → 4.91 | 105.4 → 104.2 |
| Q5_K | 3 | 128 | 6.67 → 7.44 | 152.4 → 149.5 |
| Q5_K | 4 | 64 | 9.61 → 9.47 | 188.2 → 187.0 |

VGPRs rose from 88 to 104 for Q4_K and 96 to 112 for Q5_K, with
zero reported scratch. The VALU saving at two rows did not carry over to
three rows, the most frequent width.

The same counters on `gungnir-batch-test "$MODEL" --mtp --wide` exposed
a regression at wider shapes. The test exercised widths 2, 3, 4, 5, 7,
8, 11, 15 and 16. At 16 rows Q4_K rose from 27.42M to 29.65M VALU
instructions and 340.1 to 372.6 µs (120 dispatches per build); Q5_K
rose from 29.22M to 31.32M and 362.1 to 403.0 µs (80 dispatches).
At eight rows the profiled means also rose, from 192.0 to 216.8 µs
and 210.0 to 241.1 µs respectively.

A separate trial kept Phase 10's
consumer loops and replaced the Q4_K/Q5_K fragment's metadata shuffles
with direct loads of the four header words and Q5_K high bits. This trades
redundant lane loads for fewer cross-lane dependencies.

## Warm essay ABBA

One warmup and three timed 300-output generations per leg, MTP depth
three, 65,536 draft rows, EOS stopping, `--spec-stats --memory-stats`.
Combine the per-leg median and range to recover all three samples. Sum
verification times across depth buckets per repetition.

| Trial | Control tok/s, median [range] | Trial tok/s, median [range] | Verify ms, median | Decode gain |
|---|---:|---:|---:|---:|
| Paired singleton + fixed pair | 68.814 [68.577–69.014] | 69.281 [68.698–69.349] | 3964.6 → 3935.1 | +0.68% |
| Direct metadata | 68.809 [68.564–68.863] | 69.603 [68.765–69.654] | 3964.8 → 3914.7 | +1.15% |

Both trials had 151 cycles and 148/307 accepted drafts on every leg.
Timed process major faults by leg: 1, 0, 1, 2 for the first comparison
and zero throughout the second. Both comparisons have overlapping ranges.

## Correctness

Both candidates passed `qwen4-kernels`, `dflash2-kernels` and
`gungnir-batch-test "$MODEL" --mtp --wide`: eight predictors, 16 rows,
two rejected spans and zero subsequent AR KLD. Matched-schedule isolation
had maximum KLD 7.57e-13, maximum absolute error 2.86e-6 and SNR 138.80 dB.
The separate different-chunk diagnostic still matched 0/9 on stream A.
Each candidate matched all 684 frozen greedy tokens with zero prompt
top-64 KLD and maximum difference: MTP depth three on the essay (300)
and DFlash2 depth seven on code, reasoning and JSON (128 each), using
65,536 draft rows. For the first trial the additional DFlash2 kernel
CTest ran after the essay ABBA; all four oracle checks preceded timing.
