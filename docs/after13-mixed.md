# After Phase 13: Q4_K gate/up with integer down (GUNG-331)

**Stop here.** Neither variant improved committed tokens per second at
three or eight rows. The 32-channel wave shortened the solo cycle by
1.1%, but committed 47 tokens against 48. At eight rows it took longer
and committed 162 against 167. Skip held-out scoring and promotion.

## What changed

Control `1989120`, experimental branch `investigate-331`, gfx1151,
Release Ninja, ROCm Clang 22.0.0. [Phase 13](phase13-routed.md) suggested
that changing only the 24 Q4_K gate/up pairs could save about 1.9 ms
at eight rows. A two-cycle control trace here measured 3.75/6.67 ms
at three/eight rows for those pairs (mean including warm-up).

* `cc96a52` adapts the staged projection from `71dcabc` to four-entry
  groups, 16 channels per wave. Keep Phase 13 fused selection/grouping
  at widths 2–8, ordinary grouping above eight, and add grouping for
  the singleton while retaining its fused integer down/combine.
* `58e07fa` uses 32 channels per wave. Lane `l` reads weight row
  `32*tile+l` and assignment `(l%16)/2`, redirecting unused inputs to
  token zero. Accumulators 0–3 supply the four slots. Each lane decodes
  both halves of each K32 in order without cross-lane weight replication.

`GUNGNIR_QWEN4_MIXED_Q4=1` selects the experiment at engine creation.
Both matrices must be Q4_K at **every** decode/verify width. Stage the
real FP32 mixed activation as FP16 in idle up scratch, accumulate WMMA
in FP32, write FP32 SwiGLU in gate scratch, then run the existing Q8
quantizer into the usual integer down buffers. No new weight bank or
activation allocation. Other formats and prefill stay unchanged.
Unset or `0` selects integer. An unset 32-channel build reproduced the
control commit counts at all seven widths in all three repetitions.

## Correctness and captured routes

Both `qwen4-mixed` and `qwen4-kernels` passed for both variants.
The mixed test checks finiteness, zeros, untouched tails and exact
width agreement of hidden and down outputs at 1–5, 8, 12, 15–17 rows
(17 split 16+1). Scalar GGUF double dots sample 10 hidden and 20
output channels per assignment across 136 assignments. Q8 error covers
all hidden elements. Both implementations printed the same results:

| Comparison | SNR dB | Relative L2 | Max absolute |
|---|---:|---:|---:|
| FP16 operands vs unrounded SwiGLU | 67.01 | 4.46e-4 | 4.87e-5 |
| GPU vs rounded-operand SwiGLU | 98.32 | 1.21e-5 | 9.05e-7 |
| Decoded Q8 vs GPU SwiGLU | 42.42 | 7.57e-3 | 4.69e-4 |
| Q6_K down vs scalar using decoded Q8 | 142.91 | 7.15e-8 | 2.57e-9 |

Before model comparisons, replay the [archived routes](phase13-routed.md)
(`158291d4d0b3f59b887c7b571be51e05611a007b448faf8172ede988db6e6314`).
Use the first eight cycles of 40 layers per width, a synthetic 256-expert
bank, identical representable inputs and Q6_K down throughout. HIP events
include grouping, staging, projection, SwiGLU, Q8 conversion and down;
exclude router, shared expert and rank sum. Median [range] µs/layer,
ABBA then BAAB, four samples per arm. Each variant has its own control.

| Rows | Integer | 16 channels | Integer | 32 channels |
|---:|---:|---:|---:|---:|
| 3 | 208.1 [207.1–209.7] | 200.4 [199.8–432.7] | 206.7 [206.4–208.1] | 189.6 [189.5–191.1] |
| 4 | 252.3 [251.1–254.4] | 240.5 [239.7–241.7] | 250.8 [250.4–250.9] | 235.3 [235.2–235.5] |
| 8 | 383.1 [382.5–384.2] | 324.0 [323.2–325.5] | 382.1 [380.5–382.6] | 353.4 [351.6–355.0] |

On original Qwen4-35B-A3B-UD-Q4_K_XL, FP16 KV, both four-predictor
batch tests passed 16 verification rows, three rejected spans and
subsequent AR max KL zero. Depth transitions 0–3 matched greedily with
zero KL, as did matched-schedule isolation. Original-path greedy prefix
diagnostics A–D were 0/9, 5/5, 3/5, 3/3 for both. These checks establish
rollback consistency; model arithmetic changed.

## Practical cycles

Use `gungnir-verify-width` with its fixed 53-token essay prompts, capacity
1024, draft shortlist 65,536, one slot at three rows and four slots at
eight. Include proposals, verification, acceptance and rollback. Exclude
prefill and HTTP. Run ABBA then BAAB per variant, 24 cycles per repetition,
discard rep 0 per process, keep reps 1 and 2. All within-arm greedy prefix
and replay checks passed. Both variants reproduced each other's commit
sequences at widths 1/2/3/4/8/12/16, with totals 24/39/47/53/162/201/223
against integer 24/42/48/52/167/198/227. No cross-arm token parity assumed.

| Rows | Channels | Integer ms median [range] | Mixed ms median [range] | Integer → mixed tok/s (median) |
|---:|---:|---:|---:|---:|
| 3 | 16 | 28.188 [27.924–32.719] | 28.304 [28.258–29.009] | 70.95 → 69.19 |
| 8 | 16 | 42.578 [42.278–42.985] | 42.733 [42.609–44.251] | 163.43 → 157.96 |
| 3 | 32 | 28.215 [27.926–29.551] | 27.908 [27.872–28.084] | 70.88 → 70.17 |
| 8 | 32 | 42.445 [42.287–45.742] | 43.610 [43.468–45.490] | 163.94 → 154.78 |

All eight warm samples per arm retained. Some had storage or host
pressure. Pairing by leg number and rep and requiring zero major faults,
read bytes and host memory full µs on **both** sides leaves 4/5 pairs
at three/eight for 16 channels and 8/5 for 32. Mixed throughput was
lower in 4/4, 5/5, 7/8 and 5/5 respectively. Nominal 100 W setup;
PPT sampled only for the second sweep (850 samples including loading,
median 85.0 W, peak 110.6 W).

## Where the savings went

Separate rocprofv3 traces with ROCm 7.2.1 profiling runtime, same 24-cycle
sweep. Group dispatches by width and operation, drop the first 24 cycles,
sum per cycle, take medians across 48. Require 24 Q4_K and 16 Q5_K
gate/up, 40 down, plus 24 stages and 24 conversions for mixed. Times
in ms; Q4_K includes both extras. Stage/Q8 columns show their individual
means. Total is the median sum of routed projections, excluding grouping
and dispatch gaps. Individual medians need not add up.

| Rows | Arm | Stage | Q8 | Q4_K GU | Q5_K GU | Down | Total |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | integer | — | — | 3.688 | 2.713 | 3.526 | 9.882 |
| 3 | 16 | .038 | .044 | 3.368 | 2.682 | 3.363 | 9.350 |
| 3 | 32 | .036 | .040 | 3.195 | 2.689 | 3.429 | 9.309 |
| 8 | integer | — | — | 7.436 | 5.149 | 5.999 | 18.504 |
| 8 | 16 | .036 | .054 | 6.732 | 5.495 | 6.833 | 19.170 |
| 8 | 32 | .036 | .046 | 8.354 | 5.464 | 6.569 | 20.597 |

The Q8 kernel cost under 0.06 ms per cycle. At eight rows the unchanged
Q5_K and down kernels took longer, enough to offset the 16-channel
savings. The 32-channel projection itself also slowed. These are live
trajectories with different acceptance; the trace cannot isolate route
effects. One warm traced repetition had reads for 16 channels at eight
and for 32 channels at three. Use unprofiled runs for decisions.

On the synthetic width-eight screen, `SQ_WAVES` / `SQ_INSTS_VALU`
averaged 8,192 / 16.09M for fused integer GU, 4,096 / 11.39M for
16 channels and 2,048 / 10.21M for 32 (161 integer, 162 mixed calls,
including the matching operator check). Stage and quantization together
added 1,152 waves and 0.082M VALU. Both WMMA projections used 104 VGPRs
and zero scratch vs 88 and zero for integer. Halving the wave count
saved only 10% of projection VALU instructions.

## Reproduction

Use a separate build per commit. `$BASE` is the `1989120` build directory.
Keep each interleaved sweep under one `scripts/run_gpu.sh --bench` lock.

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-mixed-test \
  gungnir-qwen4-kernels-test gungnir-batch-test gungnir-verify-width
scripts/run_gpu.sh -- ctest --test-dir build -V -R 'qwen4-(mixed|kernels)'
scripts/run_gpu.sh --bench -- build/gungnir-mixed-test --screen "$ROUTES"
export GUNGNIR_QWEN4_MIXED_Q4=1
scripts/run_gpu.sh -- build/gungnir-batch-test "$MODEL" --mtp --four
scripts/run_gpu.sh --bench -- bash -ec '
  for leg in A1 B1 B2 A2 B3 A3 A4 B4; do
    bin=build
    if [[ $leg == A* ]]; then bin=$1; fi
    "$bin/gungnir-verify-width" "$2" 24 > "$leg.json"
  done' _ "$BASE" "$MODEL"
scripts/run_gpu.sh --profile "$OUT/trace" -- build/gungnir-verify-width "$MODEL" 24
scripts/run_gpu.sh --profile "$OUT/pmc" --pmc SQ_WAVES,SQ_INSTS_VALU \
  -- build/gungnir-mixed-test --screen
```
