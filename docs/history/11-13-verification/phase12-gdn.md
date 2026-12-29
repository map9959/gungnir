# GUNG-314: GDN prefill on gfx1151

## Cost and experiment

In the [Phase 12](phase12.md#real-8k-prefill) 8,143-token trace, the
middle timed request had 60 calls each to `conv_norm_parallel` (76.80 ms),
`conv_update_history` (0.15 ms) and `scan_and_gate_v128_c16` (222.06 ms).
The scan used 192 VGPRs, zero scratch and 60,928 bytes of LDS per 512-thread
block. Doubling just the Q/K tiles would exceed 64 KiB. With convolution
unchanged, reaching 230 ms requires cutting scan time by 31%.

The candidate based on `e06bbab` keeps 16-row tiles, the existing tail
mask and the ordered path through 64 rows. In the scan, each lane extends
its column's decay product by up to two factors in token order. Wave zero
keeps the triangular inverse in registers, one column per lane duplicated
across the two half-waves. Each pivot broadcasts its coefficient by shuffle
before earlier columns apply their FMAs. Only the first half writes back.
No prefix division, new rounding boundary or workspace change is needed.
The code object reports 186 → 191 VGPRs for each gate, both within the
same 192-register allocation, 60,672 bytes of static LDS and zero scratch
in both builds. The trace above reports rounded allocations.

## Measurement protocol

Release build, ROCm Clang 22.0.0, gfx1151. Compare the Phase 11 release
(A, `050f239`) with the candidate (B, `71f284d`). The temporary HIP replay loads both GDN
libraries and gives them identical nonzero initial state and history.
Use `mt19937(314)`, uniform FP32 inputs in [-0.5, 0.5] and decay
`-0.001 * (head + 1)`. Carry history and state across calls, restarting
the input slice each call. Check both SiLU and sigmoid gates, FP32 output,
BF16 output (packed above 64 rows), final state and history. Span lengths:

* 1, 3, 4, 16, 31, 32, 33, 64, 65, 66, 79, 80, 81, 95, 96, 97, 129;
* 4096 + 4046, including the partial final WMMA tile.

For operator timing, use HIP events around 30 consecutive two-span calls
with BF16 output only, reset before each leg, two ABBA rounds per gate.
This measures synthetic GDN including convolution. Use real documents for
end-to-end timing: original Qwen4 Q4_K_XL, FP16 KV, M4 depth 3, draft
vocabulary 65,536, context 9,216, one output token, `--memory-stats`,
one warm-up and three timed requests per process on `doc_2000.txt` and
`doc_8000.txt` in ABBA order.

## Correctness

Both matched replays (972 and 8,142 total rows) were exact for both
gates. FP32 values were finite and the stored BF16 words agreed. All
36 CTests passed. The frozen 512/2K/4K checks on Qwen4 and Qwen3.6,
plus the Qwen4 multi-span serial reference at context 9,216, matched
416/416 greedy tokens with zero top-64 KL and zero maximum difference.
Both `--mtp --four` batch tests passed at matched boundaries. The original
different-boundary diagnostics still gave Qwen4 A 0/9 and Qwen3.6 B 4/5.

**All three independent CPU checks failed** at the unchanged 0.001-nat
limit, reproducing [Phase 11](phase11.md#integrated-qualification).

| Cached replay | Max full KL | Rows over limit | Forced matches | Free greedy prefix |
|---|---:|---:|---:|---:|
| Prose | 0.165742 | 51/64 | 60/64 | 34/64 |
| Code | 0.017095 | 20/64 | 64/64 | 64/64 |
| Long | 0.002388 | 1/4 | 4/4 | 4/4 |

## Results

Synthetic GDN time in ms for 30 layers, median [min, max] across four
legs per build:

| Gate | A | B |
|---|---:|---:|
| SiLU | 264.47 [263.86, 264.78] | 237.39 [237.25, 237.50] |
| Sigmoid | 265.38 [264.15, 266.30] | 237.86 [237.74, 238.28] |

Real warm TTFT in ms, median [min, max] per leg:

| Tokens | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 2,167 | 890.9 [853.0, 895.5] | 852.6 [845.2, 883.1] | 855.9 [847.1, 886.2] | 863.2 [856.3, 895.6] |
| 8,143 | 3435.2 [3433.1, 3435.6] | 3410.5 [3409.8, 3411.9] | 3411.5 [3408.4, 3413.5] | 3438.1 [3437.7, 3439.9] |

All 24 timed requests reported zero major faults, read bytes and host
full-memory pressure time. Minor faults totaled 37/39 (A/B) at 2K and
78/78 at 8K. GPU allocation was 23.866 GiB. Median device power sampled
every 0.5 s across the 8K processes including startup was 85.12 W.

In a separate `rocprofv3` CSV capture, timed GDN totals were 270.48,
268.17 and 268.17 ms. The first two requests incurred nine and one major
faults. The final request had zero major faults, reads and full-memory
pressure time. Its 60 calls per kernel totaled 76.68 ms convolution,
0.17 ms history and 191.33 ms scan. Relative to the baseline trace,
GDN fell from 299.01 to 268.17 ms (10.3%), missing the 230 ms target.

**Keep the scan change.** At 8K, mean leg medians improved by 25.64 ms
(0.75%), consistent with the isolated sigmoid saving of 27.52 ms. All
six candidate requests beat all six controls. Both 2K medians improved
but ranges overlap. The change is local, preserves the tested arithmetic
and adds no dispatches. The CPU and different-boundary discrepancies
remain open.
