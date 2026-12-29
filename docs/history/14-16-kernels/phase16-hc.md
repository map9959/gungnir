# GUNG-381: Qwen4 decode hyperconnection synchronization

On `95e2c5c`, the shared rocprofv3 solo trace averaged 6.93 µs over
800 three-row `hc_combine_norm_quant_kernel` launches. The four-slot
trace averaged 7.09 µs over 1,280 eight-row launches. Filtering by grid
height excludes prompt work. At 80 calls that is about 0.55–0.57 ms
per pass, only part of which can be synchronization. These are traced
durations, not measurements of barrier stalls.

The trial kept the existing dispatch boundaries and [narrow normalization
replay](../11-13-verification/phase12-hc.md). In the decode branch, each of eight waves still
writes its FP32 partial sum to LDS. After the first barrier, all waves
read the eight partials with 24 zero lanes and repeat the original
XOR reduction and reciprocal square root. This removes the single-lane
LDS write of the inverse RMS and the second workgroup barrier at the
cost of extra wave arithmetic. Residual FMA and storage remain FP32.
Global intermediates, quantization and the prefill branch are unchanged.

Release, ROCm Clang 22.0.0, gfx1151. Disassembly confirmed four static
`s_barrier` instructions across both branches in A and three in B.
Both code objects reported 29 VGPRs, 34 SGPRs and no spills for this
kernel.

## Gates and warm ABBA

`qwen4-kernels` passed: widths 1–4 had zero fused/split maximum difference,
with native Q8 minimum SNR 65.00 dB and maximum error 0.00092 against
the CPU reference. Before timing, the frozen printing press oracle
matched 300/300 greedy tokens with initial top-64 KLD and maximum
absolute difference both zero.

Original Qwen4-35B-A3B-UD-Q4_K_XL, FP16 KV, M4 depth 3, draft vocabulary
65,536. The same `gungnir-bench` loaded either baseline (A) or trial (B)
`libgungnir_qwen4.so` under one exclusive benchmark lock. Use the
[printing press prompt](../09-10-baselines/phase10-megakernel.md) with `--max-tokens 96
--warmup 1 --reps 3 --memory-stats` per process.

| Leg | Decode tokens/s, median [min, max] | Median TTFT (ms) |
|---|---:|---:|
| A1 | 77.325 [76.907, 77.330] | 64.939 |
| B1 | 77.375 [76.736, 77.401] | 64.936 |
| B2 | 77.336 [76.780, 77.377] | 65.437 |
| A2 | 77.289 [76.915, 77.327] | 65.259 |

All legs reported 29 input tokens, 49 cycles and 46/95 accepted drafts.
Timed runs had zero major faults and zero storage reads.

**Reverted.** Both pairs slightly favored B, but the mean of leg medians
rose only 0.063% (77.307 to 77.356 tokens/s), well within run variation.
This single short solo screen does not establish a reliable gain. Wide
and long-context throughput remain unmeasured for the trial.
