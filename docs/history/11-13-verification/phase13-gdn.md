# GUNG-324: Qwen4 GDN input projections

## Dispatch budget

In the [C4 control](phase12-controls.md), select consecutive native Q8
`wmma_wide_kernel<8>` pairs immediately preceding GDN convolution. Across
29,070 pairs (including warm-ups), median QKV/gate and beta/alpha times
were 132.318 and 8.560 µs. The corresponding 9,060 GEMV pairs in the
Phase 12 release essay trace took 122.198 and 5.280 µs. The median gap
was 6.920 µs in both traces; profiler overhead makes that gap unreliable
as a prediction of untraced savings.

The integrated GUNG-321 traces confirm the budget. Match the target pass
by correlation ID, then apply the same pair filter:

| Trace | Passes | Pairs | Median QKV/gate, µs | Median beta/alpha, µs | Median target, ms | Median GDN excluding projections, ms |
|---|---:|---:|---:|---:|---:|---:|
| C4 width eight | 235 | 7,050 | 132.08 | 8.52 | 43.92 | 2.63 |
| MTP widths 1–4 | 35 | 1,050 | 122.16 | 5.28 | 26.27 | 0.84 |

The two matrices read 12,352 × 64 × 34 = 26,877,952 weight bytes per
layer. Streaming them at 210–230 GB/s takes 117–128 µs. A single grid
can hide a short tail but still reads those bytes. Even removing the
entire median beta/alpha dispatch would save only 0.257 ms across 30
layers against 43.80 ms of C4 target dispatches, before gaps.

## Experiment

Compare `c813190` (A) with `850bcbd` (B), Release Ninja builds on gfx1151,
ROCm Clang 22.0.0. Each decode layer launches 3,088 four-row GEMV blocks
for widths 1–4 or 772 sixteen-row WMMA blocks for widths 5–16. The last
16 or 4 blocks respectively switch matrix and output base, subtracting
12,288 from the row. Both use the existing Q8 activation and scales,
dot products and reduction order. This saves 30 launches per target pass.
Prefill above four tokens and repacked weights retain their paths.
Convolution, recurrence, snapshots and span offsets stay separate as in
the control. No repeat of the [packed recurrence trial](../09-10-baselines/phase10-batching.md).

Code-object metadata (`llvm-objdump --offloading`, `llvm-readelf -n`)
shows higher register use. Native wide Q8 grows from 94 to 112 VGPRs
without spilling. GEMV at widths 1–4 changes from 20/27/34/41 to
21/31/40/49. The extra selection logic affects the entire grid even
though beta/alpha contributes only 0.52% of its rows.

## Correctness before timing

`scripts/run_gpu.sh` ran all 36 CTests successfully. With the original
Qwen4-35B-A3B-UD-Q4_K_XL shards, FP16 KV, M4 and 65,536 draft rows,
`gungnir-bench --check-oracle` matched 64/64 (`-35-512`), 300/300 (`ar`)
and 128/128 (`code-none`) greedy tokens. Prompt top-k KL and maximum
absolute differences were zero. These are frozen engine comparisons;
the [external CPU failures](phase12.md#correctness) remain unresolved.

`gungnir-batch-test MODEL --mtp` passed separately with `--four`,
`--scheduler` and `--long`. Matched-schedule isolation had zero maximum
absolute error and infinite SNR. The mixed schedules exercised unequal
spans, pending snapshots across slot reuse, partial commits, 2/3/7
rejections and four pooled block rollbacks, with zero maximum AR KL.
Four predictors verified 16 rows. Cancellation, stalled reader and
immediate reuse passed. Different prefill boundaries still produced
the known 0/9 prefix diagnostic for stream A.

A temporary HIP operator check covered widths 1–16, all 12,352 output
rows and leading/trailing guards. A CPU loop independently decoded the
Q8 blocks and accumulated in double. For reproducibility, seed MT19937
with 324, draw 16×2,048 activations modulo 31 minus 15, then 16×64 scales
from {1,2,3}/32, and zero activation row 1. For each weight block draw
a scale (odd: 1/32, even: 1/16) then 32 codes modulo 31 minus 15.
These small dyadic operands allow exact comparisons. All outputs matched
(maximum error and relative L2 zero), including the zero row.

## End-to-end screen

Under `scripts/run_gpu.sh --bench` each leg used a fresh server, then
the native essay benchmark. Both had one warm-up and one measured call.
Use `gungnir-concurrent` with `--loom c4 --warmups 1`, four streams of
400 outputs, context 1,024, four predictors, 16 verification rows and
12 snapshots. Native: 29 prompt tokens on the printing press, 300 outputs.
Both use depth three and 65,536 draft rows. Nominal 100 W profile; median
sampled C4 power per leg 85.05–85.08 W. HTTP fault and read counts cover
warm-up plus measurement. All eight measured essays had zero major faults
and storage reads, 148 accepted drafts and 299 commits over 151 cycles.

| Leg | HTTP C4 tok/s | Accepted drafts / 1,596 post-prefill tokens | HTTP major faults | HTTP reads (MB) | Native tok/s |
|---|---:|---:|---:|---:|---:|
| A1 | 122.35 | 633 | 42,048 | 1,354 | 69.068 |
| B1 | 126.49 | 640 | 37,529 | 1,300 | 66.105 |
| B2 | 123.09 | 628 | 34,925 | 1,249 | 69.512 |
| A2 | 126.64 | 623 | 25,110 | 589 | 69.286 |
| B3 | 129.32 | 624 | 22,670 | 896 | 69.740 |
| A3 | 128.33 | 636 | 27,613 | 1,007 | 69.287 |
| A4 | 125.26 | 629 | 27,358 | 1,070 | 69.233 |
| B4 | 129.30 | 637 | 25,477 | 553 | 69.478 |

C4 median [range] rose from 125.95 [122.35–128.33] to 127.90
[123.09–129.32] tok/s. The gain was 0.24% in ABBA and 1.98% in BAAB.
No complete HTTP leg was fault-free. Native median rose from 69.260
[69.068–69.287] to 69.495 [66.105–69.740], with a 1.98% loss in
ABBA and a 0.50% gain in BAAB. Retain the slow B1 observation.

## Fixed-prompt replay

To isolate verification from HTTP pressure, run `gungnir-verify-width
MODEL 24` under `scripts/run_gpu.sh --bench` in the same ABBA then BAAB
order. One warm-up plus two measured runs per width per leg, eight
measurements per cell. All 112 measured runs had zero major faults
and zero storage reads. Greedy replay passed and per-slot commit counts
matched across builds at every width. Times include proposal and rollback.

| Width | A ms/cycle, median [range] | B ms/cycle, median [range] |
|---:|---:|---:|
| 1 | 18.632 [18.621–18.663] | 18.583 [18.566–18.589] |
| 2 | 24.019 [23.969–24.056] | 23.930 [23.888–23.961] |
| 3 | 28.411 [28.393–28.653] | 28.345 [28.309–28.394] |
| 4 | 32.611 [32.569–32.835] | 32.512 [32.485–32.530] |
| 8 | 42.909 [42.652–43.369] | 42.320 [42.206–42.530] |
| 12 | 54.524 [54.467–55.054] | 54.096 [54.041–54.297] |
| 16 | 66.099 [65.898–66.695] | 65.733 [65.493–65.791] |

Width eight committed 167 tokens in 24 cycles (6.96/cycle). Median
cycle time fell 42.954→42.357 ms in ABBA and 42.782→42.320 ms in BAAB.
Every fused observation beat every control at this width, with a pooled
1.37% time reduction. The measured change exceeds the isolated short
dispatch budget; the trace cannot attribute the entire difference to
launch overhead. Width four improved 32.629→32.504 and 32.611→32.513 ms.

## Solo confirmation and disposition

Repeat the native essay alone in both orders, one warm-up and three
measurements per leg. Leg medians in order were 69.367 / 69.632 /
69.633 / 69.383 and 69.577 / 69.328 / 69.379 / 69.469 tok/s. Pooling
all 12 measured calls per arm gives A 69.37 [64.05–69.39] and B 69.59
[69.09–69.66]. Excluding two A1 calls and one B1 call with reads or
major faults leaves A 69.37 [69.13–69.39] (10 calls) and B 69.60
[69.44–69.66] (11 calls). All legs retained 148 accepted drafts in
151 cycles. The initial solo slowdown did not repeat.

**Keep `850bcbd` for integrated qualification.** The improvement is below
the preferred 3%. Both HTTP orders improved, fault-free width-eight
ranges separated, and the longer solo repeat showed no regression.
The change uses existing buffers and per-block selection without a new
state or synchronization protocol. Retest HTTP under controlled memory
pressure in integration. The new trace shows no reason to reopen packed
recurrence.
