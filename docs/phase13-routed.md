# GUNG-322: FP16 routed experts

**Decision: reject both variants for integration.** Keep the prototype
on `p13-322` for reproducibility. Take the results alone into the release
branch. The staged version improves Q4_K gate/up but loses on Q5_K and
Q6_K, missing both routed time targets.

Experimental branch off `c813190`. The [Phase 12 MTP trace](phase12.md)
charged 9.76 ms per pass to routed projections. The hypothesis is that
one decode of each packed weight followed by FP16 WMMA can replace
per-assignment integer dots and their wave reductions. The risk is that
the 16-row matrix instruction does mostly unused work.

## Controls

Set `GUNGNIR_QWEN4_ROUTED_FP16` before constructing the Qwen4 engine:

* Unset or `0`: original integer path, including fused single-row down.
* `4`: original four-assignment work list, changed arithmetic.
* `16`: same arithmetic, one work item per distinct expert.
* `staged`: as `16`, with a second Q4_K gate/up implementation. The
  operator screen labels this mode `17`.

All experiments cover single-row and batched decode, including the
predictor. They require matching gate and up formats and K-quant gate,
up and down (Q4_K, Q5_K or Q6_K). Other shapes retain legacy dispatch.
Prefill using the separate BF16 kernels is unchanged. The shared FFN
still consumes Q8 activations. The routed branch reads the original
mixed FP32 values, rounds them to FP16, and decodes native GGUF blocks
to FP16 with no second weight bank.

One wave computes 16 gate channels and another computes the corresponding
up channels. The half waves decode disjoint halves of each 32-weight
group, then exchange the FP16 fragments. Each wave accumulates in FP32
in increasing K order. One LDS exchange precedes `SiLU(gate) * up`,
rounded to FP16 in the unused FP32 gate scratch. Down uses two independent
waves for 32 channels. The existing FP32 combine reads original token/rank
slots in rank order. Wide groups add a 9,220-byte work list.

### Static budget

Release, ROCm Clang 22.0.0, gfx1151. Full unrolling of the eight groups
per K block used 256 VGPRs and 112–156 private bytes per lane. Unrolling
one nibble pair at a time eliminated private storage in all 12 variants.
Code object metadata, identical register counts for both list capacities:

| Format | Gate/up VGPRs | Down VGPRs |
|---|---:|---:|
| Q4_K | 99 | 94 |
| Q5_K | 116 | 110 |
| Q6_K | 94 | 98 |

Using [previous route counts](phase12-controls.md), useful WMMA rows
are `8 × width / (16 × groups)`. At width three this is 9.46% for
either list. At width eight it rises from 12.42% to 13.79%, with
32.21 versus 29.01 weight traversals per layer. These are estimates
from recorded group means; cache reuse determines physical traffic.
The GUNG-321 integrated control (`bd68a17`) measured 9.69 ms routed at
MTP width three and 20.90 ms at C4 width eight, with one graph replay
per target.

### Second gate/up trial

At width three the synthetic median would need to fall by 56% to match
integer groups. Disassembly of the first Q4_K gate/up kernel already
shows one `global_load_b128` for both nibble planes per K=64 iteration,
but also six byte loads for scales and minima, 16 activation vector
loads and 64 FP32-to-FP16 conversions. Each input token participates in
eight assignments × 32 output tiles × two waves × two half waves. The
first version therefore converts each element 1,024 times, even though
many loads can hit cache.

The second trial stages once per token in unused up scratch, including
the extra dispatch in timing. Each wave reads one 16-byte header per
superblock, then one aligned 16-byte quant vector per half-wave lane
and K=64 pair, explicitly reusing both nibbles. Unused matrix rows read
token zero and discard the results. The loop now has eight activation
vector loads and no activation conversions. The 32 `ds_bpermute_b32`
instructions per four WMMA operations remain. Gate/up uses 100 VGPRs
and zero spills. Down is unchanged. CTest compares every live result
to the first implementation before screening.

## Reproduction

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-routed-fp16-test \
  gungnir-qwen4-kernels-test gungnir-batch-test
scripts/run_gpu.sh -- ctest --test-dir build -V -R 'qwen4-(routed-fp16|kernels)'
scripts/run_gpu.sh --bench -- build/gungnir-routed-fp16-test --screen
scripts/run_gpu.sh --bench -- build/gungnir-routed-fp16-test --screen "$ROUTES"
scripts/run_gpu.sh -- env GUNGNIR_QWEN4_ROUTED_FP16=4 \
  build/gungnir-batch-test "$MODEL" --mtp --four
```

The operator test checks every live hidden value and output for finiteness
and equality across groupings and widths 1–5, 8, 12, 15–17 (17 split
16+1). It checks zero inputs and untouched tails. A scalar GGUF decoder
samples 10 hidden channels and 20 output channels per assignment across
136 assignments per format. Double dots separate operand rounding from
the GPU residual. Down receives the same observed hidden values in both
calculations. These synthetic tolerances do not establish model parity.

`qwen4-routed-fp16` and `qwen4-kernels` passed. Across Q4_K, Q5_K and Q6_K, the worst
measurement in each column was:

| Comparison | Minimum SNR (dB) | Maximum relative L2 | Maximum absolute |
|---|---:|---:|---:|
| SwiGLU, rounding alone | 66.70 | 4.63e-4 | 5.83e-5 |
| SwiGLU GPU vs rounded | 81.37 | 8.55e-5 | 3.06e-5 |
| Down, rounding alone | 73.55 | 2.11e-4 | 6.94e-6 |
| Down GPU vs rounded | 116.00 | 1.59e-6 | 6.29e-8 |

The optional Q4_K screen uses three common experts, two alternating pairs
and three unique experts per token. Inputs are exactly representable as
Q8 and FP16. Each event interval covers 40 repetitions of one layer with
grouping, gate/up, SwiGLU and down. It excludes router, shared FFN and
rank reduction. The same weight bank is reused; do not extrapolate these
times to a 40-layer model.

With `"$ROUTES"` the same operator screen replays the first eight cycles
of the archived IDs per width (SHA-256
`158291d4d0b3f59b887c7b571be51e05611a007b448faf8172ede988db6e6314`).
Each binary record is a little-endian int32 width followed by
`40 × width × 8` int32 IDs. Events span 320 layer launches per projection
using one synthetic 256-expert bank. These first cycles show more reuse
than the full trace at width eight.

| Width | Four-entry groups | Wide groups | Useful WMMA rows, four / wide |
|---:|---:|---:|---:|
| 3 | 4,985 | 4,985 | 9.63% / 9.63% |
| 4 | 6,029 | 6,029 | 10.62% / 10.62% |
| 8 | 9,051 | 7,787 | 14.14% / 16.44% |

### Operator timing

HIP events, microseconds per layer, median [min, max] of four samples
each. Mode order after warmup: `0 4 16 16 4 0`, then `16 4 0 0 4 16`.

| Routes / rows | Integer | FP16 / four | FP16 / wide |
|---|---:|---:|---:|
| Synthetic 3 | 119.8 [115.9, 132.9] | 275.5 [274.7, 276.3] | 274.9 [274.9, 275.2] |
| Synthetic 4 | 192.6 [191.1, 194.1] | 330.5 [329.8, 332.0] | 329.5 [327.5, 329.8] |
| Synthetic 8 | 440.9 [439.9, 444.4] | 610.7 [609.9, 611.2] | 578.8 [577.8, 579.1] |
| Captured 3 | 205.8 [204.9, 326.7] | 292.3 [283.5, 294.4] | 292.8 [281.5, 293.8] |
| Captured 4 | 253.7 [252.0, 256.1] | 342.9 [337.8, 347.7] | 341.0 [338.6, 348.9] |
| Captured 8 | 400.7 [399.6, 406.6] | 470.3 [462.8, 477.6] | 429.8 [421.9, 432.0] |

With the captured routes the four-entry arithmetic change costs 42.0%
at width three, 35.2% at four and 17.4% at eight. Wide grouping recovers
40.5 µs of the 69.6 µs loss at eight. The slow first integer interval
at width three is included.

Repeat with `71dcabc` and the staged gate/up variant inserted after
mode `16` in each forward sweep and before it in each reverse sweep:

| Captured rows | Integer | Four | Wide | Staged |
|---:|---:|---:|---:|---:|
| 3 | 205.2 [205.0, 205.7] | 285.1 [280.7, 293.3] | 286.0 [280.2, 292.5] | 224.3 [219.8, 227.0] |
| 4 | 254.1 [252.4, 254.4] | 339.6 [334.4, 346.0] | 335.5 [334.5, 346.2] | 263.4 [261.5, 266.9] |
| 8 | 416.3 [414.6, 418.6] | 482.5 [481.4, 484.3] | 445.7 [445.1, 447.6] | 341.4 [340.5, 354.3] |

Staged is 9.3% slower than integer at three, 3.7% slower at four and
18.0% faster at eight on these identical Q4_K banks.

Each active group runs `32 × 2 × 128 = 8,192` gate/up and
`64 × 2 × 32 = 4,096` down WMMA instructions. Each instruction needs
eight half-wave word exchanges, so even the staged implementation
performs 98,304 weight exchanges per group. Across the width-three
capture this is 61.25 million WMMA instructions for 9.63% useful
rows. Wider grouping cannot reduce this workload at three or four.

### Where the loss occurs

On the synthetic screen, `scripts/run_gpu.sh --profile "$OUT" --pmc
SQ_WAVES,SQ_INSTS_VALU -- build/gungnir-routed-fp16-test --screen`
with the GUNG-321 AQL runtime measured these means over 161 calls
per projection and width, including warmup. Durations are traced
microseconds; VALU counts are millions of wave instructions per call.

| Rows | Mode | Gate/up µs | Down µs | Gate/up VALU | Down VALU |
|---:|---|---:|---:|---:|---:|
| 3 | Integer | 58.8 | 50.0 | 6.79 | 5.90 |
| 3 | Four | 168.1 | 89.9 | 9.46 | 3.20 |
| 3 | Wide | 167.7 | 89.7 | 9.47 | 3.23 |
| 8 | Integer | 234.7 | 189.7 | 16.09 | 14.22 |
| 8 | Four | 366.6 | 228.4 | 20.10 | 6.81 |
| 8 | Wide | 339.6 | 222.3 | 18.35 | 6.26 |

Gate/up accounts for 73% of the four-entry traced loss at three and
77% at eight. Grouping averages 1.1–1.3 µs. At three, gate/up launched
3,072 integer waves versus 1,536 FP16 waves, but VALU per launched wave
rose from 2,211 to 6,158. Down also slowed despite fewer VALU instructions;
the counters don't isolate memory waits or cross-lane latency.

The second synthetic profile confirms that the gate/up change removed
substantial work. At three, wide gate/up went from 9.47 to 5.38 million
VALU instructions and 169.3 to 71.0 µs, plus 0.85 µs for conversion.
At eight it went from 18.35 to 10.43 million and 340.3 to 192.7 µs,
plus 1.31 µs. At three, down now explains about 75% of the gap:
89.4 vs 50.3 µs for down, 71.9 vs 59.2 µs for gate/up including staging.
At eight, the gate/up saving (40.4 µs) exceeds the down loss (31.4 µs)
under this profile. The synthetic route screen differs from the captured
routes in locality and group sizes.

## Model checks

Original Qwen4-35B-A3B-UD-Q4_K_XL, FP16 KV, mode `4`. The mixed MTP
batch test passed with four predictors, 16 verification rows and two
rejected spans. Subsequent AR maximum KL was zero. The four transition
depths 0–3 matched greedily with zero KL, as did matched-schedule slot
isolation. The separate original-path greedy prefix diagnostic was 0/9,
5/5, 3/5 and 3/3 for A–D. C previously matched 5/5 in
[Phase 12](phase12-expert.md); schedule sensitivity remains.

`gungnir-verify-width "$MODEL" 2` (mode `4`) checked the fixed essay
prefixes and per-slot commit counts across three repetitions. Two cycles
are a correctness screen only. All warm runs had zero major faults and
zero reads, with some host memory pressure. Cycle times include drafts,
verification and rollback.

| Width | Commits | Cold ms/cycle | Warm ms/cycle |
|---|---:|---:|---:|
| 1 | 2 | 43.75 | 22.10 / 22.11 |
| 2 | 3 | 48.73 | 28.44 / 28.43 |
| 3 | 4 | 332.56 | 34.90 / 34.86 |
| 4 | 5 | 41.05 | 38.53 / 38.46 |
| 8 | 14 | 96.53 | 45.39 / 47.00 |
| 12 | 20 | 101.08 | 59.44 / 58.51 |
| 16 | 26 | 115.78 | 72.18 / 71.66 |

The stock Phase 9 CPU code trace, `score check-cached` at 0.001,
confirmed the M=1 path changes. `ldd` with the private build directory
first in `LD_LIBRARY_PATH` resolved every Gungnir dependency there.
The 15-token prefill gave identical KL of 0.000554346. At the first
single-token step KL changed from 0.002383 to 0.003883.

| Mode | Mean KL | p95 | Maximum (step) | Over | Forced | Free prefix |
|---|---:|---:|---:|---:|---:|---:|
| Integer | .001364 | .007165 | .017095 (19) | 20 | 64/64 | 64/64 |
| Four | .001498 | .005160 | .019437 (19) | 21 | 64/64 | 64/64 |

Both fail CPU parity. No scores from the invalid tiled FP32 reference
were used.

### Staged variant, paired width check

`71dcabc`, `gungnir-verify-width "$MODEL" 2`, order integer / staged /
staged / integer. Loaded `libgungnir_qwen4.so` from the second isolated
build (verified with `ldd`). The staged operator CTest passed before
timing. At each width all commit sequences matched across modes. Each
process warmed its graphs once; all 56 warm samples had zero major faults
and read bytes. Power was not sampled separately. Median [min, max]
milliseconds per cycle over four warm samples per cell:

| Rows | Integer | Staged |
|---:|---:|---:|
| 1 | 18.70 [18.68, 28.37] | 21.52 [21.51, 21.53] |
| 2 | 24.35 [24.34, 24.39] | 27.25 [27.14, 27.30] |
| 3 | 28.29 [28.16, 28.36] | 32.26 [32.19, 32.39] |
| 4 | 32.14 [32.12, 32.16] | 36.72 [36.45, 36.86] |
| 8 | 41.19 [40.64, 41.64] | 43.82 [43.61, 43.90] |
| 12 | 52.01 [51.47, 52.39] | 52.13 [52.08, 52.20] |
| 16 | 63.49 [63.30, 64.37] | 61.27 [61.14, 61.31] |

Staging still loses 14.1% at three and 6.4% at eight. The 3.5% reduction
at sixteen is confined to a two-cycle sample with 26 commits. It does
not establish a gain at sustained acceptance, and the staged median
exceeds the Phase 13 59.6 ms break-even estimate at control acceptance.

### Why the width-eight operator win did not transfer

Trace the same two-cycle width check once per mode via `run_gpu.sh
--profile`, with the GUNG-321 profiling runtime. Sort kernel records
by start time. For each target from `embed_init_kernel<true>` through
`qwen4_argmax_stage2_kernel`, require 40 gate/up and 40 down projections.
Skip the first repetition. Means below are milliseconds over four warm
targets. Include the stage kernel with Q4_K gate/up and exclude grouping
as in the integrated control. Routes may change with arithmetic.

| Rows / mode | Q4_K GU (24) | Q5_K GU (16) | Q5_K down (16) | Q6_K down (24) | Total mean | Total median [range] |
|---|---:|---:|---:|---:|---:|---:|
| 3 integer | 3.51 | 2.82 | 1.35 | 2.10 | 9.79 | 9.82 [9.33, 10.21] |
| 3 staged | 3.41 | 4.04 | 2.35 | 4.23 | 14.02 | 13.96 [12.89, 15.27] |
| 8 integer | 6.46 | 4.92 | 1.97 | 3.73 | 17.08 | 17.02 [16.35, 17.92] |
| 8 staged | 4.54 | 5.98 | 2.51 | 6.10 | 19.13 | 19.29 [17.78, 20.16] |

The operator benchmark uses Q4_K throughout. The real trunk has **no
Q4_K down projections**. At eight rows, staged Q4_K gate/up saves
1.91 ms, but Q6_K down alone adds 2.36 ms. Q5_K gate/up and down add
another 1.60 ms. At three rows even an optimistic substitution of only
the staged Q4_K time into the integer measurements leaves 9.69 ms
against the 8 ms target. That substitution is an estimate; mixing paths
would need to account for the Q8 hidden conversion. The short integer
width-eight run also has cheaper routes than the full C4 control.

Stop before corrected FP32 held-out scoring, longer throughput runs
or promotion. Neither variant met the primary latency gates. If revisiting
width eight, isolate Q4_K gate/up with an efficient compatible down path
and measure the conversion and any changes to routing.
