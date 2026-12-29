# Q4_K verification follow-up (GUNG-334)

**Keep the Phase 13 integer default.** None of the three experiments
met both the performance and per-workload quality requirements.

* [Channel-interleaved weights](after13-layout.md) reduced measured L2
  events by 78% at eight rows but slowed three-row verification.
* [Packed FP16 dequantization](after13-dequant.md) cut VALU instructions
  by 48%. Story mean KL increased and forced agreement fell by four.
* [Register pressure and load scheduling](after13-registers.md):
  requesting 16 waves/EU serialized loads. Unrolling four pairs instead
  improved native essay throughput 4.31% with the original mixed
  arithmetic, but ledger p95 KL regressed. The equivalent integer
  unrolling experiment slowed all three operator shapes.

## Does packed FP16 also benefit from full unrolling?

Trial `c810089` on `trial-334` applies the four-pair scheduling change
to `62d26fd`. The gfx1151 projection in the mixed operator binary uses
100 compiler-reported VGPRs and zero spills. The loop body has 128
`v_perm_b32`, 128 `v_pk_fma_f16` and 16 WMMA instructions.
The mixed and kernel CTests passed. Four predictors, 16 verification
rows, two rejected spans and depth transitions 0–3 passed with zero
subsequent AR KL. All 2,112 cached FP32-reference score rows matched
the packed-only logs byte for byte, including the Story failure.

Compare A (integer, mixed disabled), B (`62d26fd` library) and C
(`c810089` library) in ABC CBA order, `GUNGNIR_QWEN4_MIXED_Q4=1` for
B/C. Use the same Release executables from C, original Q4_K_XL, FP16
KV and `scripts/run_gpu.sh --bench`. Each leg runs
`gungnir-verify-width "$MODEL" 96` followed by the Phase 13 native
300-token printing-press essay. One warm-up per workload, two measured
repetitions per verification width and three per essay. Median
committed tok/s [range]:

| Workload | Integer | Packed | Packed + unroll |
|---|---:|---:|---:|
| Three rows | 73.05 [72.70–73.30] | 74.56 [74.36–74.58] | 74.75 [74.42–74.87] |
| Eight rows | 150.38 [149.92–150.97] | 154.96 [152.69–155.36] | 157.74 [156.31–157.79] |
| Essay | 69.89 [69.51–69.95] | 69.11 [68.97–69.20] | 69.59 [69.20–69.62] |

Three- and eight-row runs had zero major faults or reads. Timed essays
recorded 164/2/0 major faults and 1,624/8/0 KiB read. At three rows
the arms committed 198/199/199 tokens in 96 cycles, at eight rows
644/659/659. With equal commits, unrolling shortened packed eight-row
cycles from 44.300 to 43.518 ms. On the essay, packed versions accepted
142 drafts vs 148 for integer and needed 157 cycles vs 151. The
shorter cycles did not offset the six extra cycles. The 78.01 tok/s
three-row packed result in the 24-cycle screen does not carry over to
this longer replay or to essay generation. No HTTP benchmark or
production integration was attempted for these rejected candidates.
