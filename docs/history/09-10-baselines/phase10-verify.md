# Phase 10.5: Qwen4 routed expert verification

Starting point: `6b62be2`, Release, gfx1151, ROCm Clang 22.0.0,
Qwen4-35B-A3B-UD-Q4_K_XL at original precision. The comparison uses the
Phase 9 release executable as the control. `13c3afb` isolates the stripe
before extending packed routing to narrow verification.

## Decision: keep `3c53b6b`

The integrated change reduced median verification wall time by
4.7–8.1%, below the 10–20% goal. Median end-to-end decode improved
on all four inputs. The original weights, full verification head,
acceptance and output lengths were unchanged. Both CTests, the wide
batch test and all 876 oracle tokens passed again on this build.

Final warm ABBA versus release, median [min–max]:

| Input | Release verify ms | Integrated verify ms | Time saved |
|---|---:|---:|---:|
| Essay | 4507.2 [4488.2–4555.5] | 4253.2 [4238.7–4287.9] | 5.6% |
| Document | 1659.7 [1659.0–1660.9] | 1582.5 [1577.9–1812.4] | 4.7% |
| Counting T≤5 | 925.4 [920.0–932.7] | 872.3 [869.3–922.6] | 5.7% |
| Counting T≤8 | 698.1 [695.0–699.1] | 641.8 [641.3–643.8] | 8.1% |

| Input | Release tok/s | Integrated tok/s | Gain |
|---|---:|---:|---:|
| Essay | 60.74 [60.19–61.02] | 64.09 [63.53–64.30] | 5.5% |
| Document | 69.80 [69.74–69.83] | 72.78 [64.42–73.09] | 4.3% |
| Counting T≤5 | 117.62 [116.58–118.11] | 123.64 [117.65–124.06] | 5.1% |
| Counting T≤8 | 160.07 [159.68–160.56] | 172.30 [172.01–172.40] | 7.6% |

Process/host major fault deltas in ABBA order:

* Essay: 6070/15271, 19/410, 0/327, 0/950.
* Document: 1/129, 0/193, 620/1366, 41/276.
* Counting T≤5: 2/79, 0/31, 1/88, 6/57.
* Counting T≤8: 10/36, 9/72, 0/15, 1/122.

The slow document sample came from the **first** B leg (zero process
major faults); the slow T≤5 sample came from the second B leg (one).
Both are included. Major faults alone do not explain those outliers.

## What can be reused?

For T rows the router selects 8T assignments. At T=2–4 it builds one
entry per distinct expert, with a mask of participating rows. Wider
batches pack up to four assignments per entry, so an expert selected
five times needs two weight traversals. Each wave already loads a
fragment once for all consumers of an entry. The packed path uses
one, two or four accumulators; the mask path specializes singletons.
Both write the original token and rank, preserving the final reduction.

The [Phase 9 trial](phase9-decode-expert.md) identified a separate cost:
the down projection revisits routing metadata while walking a linear
grid of rows. Its 16-row stripe saved 30 µs per layer in a mixed trial,
but one prose comparison regressed. Here each 128-thread block owns a
fixed entry and four wave32 groups each compute four rows. The test
extends the stripe to packed groups and leaves the single-row fused
path, gate/up, shared expert and precision unchanged.

### Observed routes

Temporary device instrumentation counted mask populations once per layer
on separate 96-output runs. These are means for actual verification widths,
including adaptive calls and tails. The last column gives the reduction in
logical weight traversals versus independent per-assignment dots. Both
binaries already benefit from this reuse.

| Input | T | Layer calls | One | Two | Three | Four | Saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Essay | 2 | 480 | 7.94 | 4.03 | 0 | 0 | 25% |
| Essay | 3 | 1,000 | 10.30 | 3.70 | 2.10 | 0 | 33% |
| Essay | 4 | 480 | 12.84 | 3.79 | 1.90 | 1.47 | 38% |
| Document | 2 | 280 | 10.35 | 2.83 | 0 | 0 | 18% |
| Document | 3 | 480 | 11.60 | 3.73 | 1.65 | 0 | 29% |
| Document | 4 | 720 | 14.39 | 4.71 | 1.70 | 0.78 | 33% |
| Counting | 5 | 760 | 15.46 | 5.96 | 2.32 | 1.41 | 37% |
| Counting | 7 | 40 | 15.20 | 8.35 | 3.30 | 3.55 | 46% |
| Counting | 8 | 440 | 15.55 | 9.05 | 3.77 | 4.76 | 48% |

## Method

Use `gungnir-bench --mode m4 --draft-vocab 65536 --spec-stats --warmup 1
--reps 2` under one exclusive benchmark lock in A/B/B/A order.
Sum `verify_ms` over all depth buckets per repetition. This includes
host waits and transfers. Report the median and range over four timed
repetitions per binary. Count process major faults with GNU time and
system-wide `pgmajfault` deltas per invocation, including model loading
and warmup.

* MTP depth 3: [corrected essay](phase9.md#reproducing-the-diagnostics),
  300 outputs with EOS stopping.
* MTP depth 3: the 2K HTTP serving document followed by a newline and
  “Summarize the HTTP endpoints and give an example of deployment management.”
  with a final newline, 128 outputs.
* DFlash2 depths 4 and 7: the [Q8_0 draft](phase9-dflash2.md) and
  “List the integers from 1 to 500 in order, separated by commas.”
  with a final newline, 128 outputs.

## Correctness

`qwen4-kernels` and `dflash2-kernels` CTests passed. All seven oracle
checks had zero prompt top-64 KLD, zero maximum absolute difference
and exact greedy agreement: 64 each at 512/2048/4096 prompt tokens,
300 on the essay, 128 on the 2,183-token document and 128 per DFlash2
depth against the same M3 counting output (876/876 total).
`gungnir-batch-test --mtp --wide` passed with eight predictors and
16 rows, including two rejected spans. Matched-chunk isolation had
maximum KLD 7.57e-13, maximum absolute error 2.86e-6 and SNR 138.80 dB.
The separate [different-chunk diagnostic](phase9-batch.md) still
matched 0/9 on stream A.

## Warm results: stripe alone

| Input | Cycles; accepted/drafted | Verify ms A | Verify ms B | Time saved |
|---|---:|---:|---:|---:|
| Essay | 151; 148/307 | 4502.7 [4481.5–4707.9] | 4345.0 [4339.7–4384.7] | 3.5% |
| Document | 51; 76/117 | 1659.1 [1657.9–1661.0] | 1612.6 [1610.9–1655.0] | 2.8% |
| Counting T≤5 | 26; 101/101 | 920.1 [917.5–927.0] | 868.7 [865.8–872.9] | 5.6% |
| Counting T≤8 | 16; 111/111 | 695.3 [694.2–697.3] | 641.4 [641.2–641.8] | 7.8% |

| Input | Decode tok/s A | Decode tok/s B | Gain |
|---|---:|---:|---:|
| Essay | 60.51 [58.41–61.11] | 62.83 [62.32–62.93] | 3.8% |
| Document | 69.82 [69.75–69.88] | 71.65 [69.93–71.72] | 2.6% |
| Counting T≤5 | 118.12 [117.45–118.40] | 124.16 [123.73–124.47] | 5.1% |
| Counting T≤8 | 160.52 [160.08–160.91] | 172.31 [172.28–172.33] | 7.3% |

Every leg matched output length, cycle count and acceptance. Essay
process/host major fault deltas in ABBA order were 4587/37168,
36/363, 16/313 and 2/267. The first A leg had both slowest runs;
even the last A leg was slower than every B run. The slower document
B sample (69.93 tok/s) was in a leg with 0/361 faults. These deltas
cannot attribute a stall to decode. An initial cold 32-output profiler
probe without working trace output reversed the essay result (537 vs
641 ms verification); it had no fault samples and is excluded from
warm timings.

An independent essay ABBA retained the direction with wider ranges:
4519.2 [4474.1–4835.4] → 4401.2 [4337.2–4620.2] ms verification
(−2.6%) and 60.64 [56.94–61.21] → 62.11 [58.21–62.97] tok/s.
Process/host major faults were 5636/8104, 71/1471, 71/4291 and
269/2718. The slowest A was in the last leg and the slowest B in
the second. This repeat also had memory pressure; the timing spread
exceeds the median gain.

## Packing narrow verification

A second ABBA used `13c3afb` as A and changed only the minimum packed
width from five to two for supported K-quants. The packed path uses a
contiguous consumer mask and specializes two-consumer down dots as well
as singletons. Gate/up launches 8T entry slots instead of a fixed 32.
Rank order in the final sum is unchanged. Both M3 references matched
(300 essay and 128 document tokens, zero KLD and maximum difference).

| Input | Verify ms A → B | Decode tok/s A → B |
|---|---:|---:|
| Essay | 4349.7 [4341.5–4539.2] → 4236.1 [4234.1–4239.7] | 62.79 [60.39–62.91] → 64.34 [64.27–64.37] |
| Document | 1611.8 [1610.6–1612.7] → 1577.8 [1577.1–1578.7] | 71.69 [71.65–71.74] → 73.10 [73.04–73.12] |

The slow first A essay leg had 26/699 process/host major faults;
the other legs had 14/581, 37/329 and 104/877. Acceptance and cycles
matched the stripe trial.

## Integrated kernel trace

With packed routing active for T=2–16, the Q5_K/Q6_K stripe fits directly
inside `grouped_projection`. Q4_K down retains grid-stride traversal.
The solo path and unsupported-format fallback retain their previous
dispatch. A rocprofv3 CSV trace of 32 essay outputs (no warmup, one
repetition, 15 cycles and 16 accepted on both sides) recorded the
following per-dispatch medians. No scratch spills were reported.

| Operation | Dispatches per build | Release µs | Integrated µs | VGPRs |
|---|---:|---:|---:|---:|
| Q4_K gate/up | 360 | 147.98 | 136.78 | 80 → 88 |
| Q5_K gate/up | 240 | 170.08 | 157.34 | 88 → 96 |
| Q6_K down | 360 | 109.52 | 80.12 | 48 → 88 |
| Q5_K down | 240 | 99.30 | 73.26 | 48 → 72 |

On 25 counting outputs at depth seven (three full cycles, 21 accepted),
rocprofv3 `SQ_WAVES,SQ_INSTS_VALU` measured 5,120 → 32,768 waves
per down dispatch. The stripe launches the worst-case 64 groups and
exits unused blocks early. Mean VALU instructions per dispatch fell
from 17.67M to 9.64M on Q6_K and 14.39M to 9.20M on Q5_K. Median
dispatch times under counter collection were 279.09 → 176.48 µs
(72 Q6_K samples) and 188.32 → 123.10 µs (48 Q5_K samples).
This supports reducing work per projection; these counters do not
measure DRAM bytes.
