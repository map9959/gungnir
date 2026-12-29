# Phase 12: split gate/up for routed verification (GUNG-309)

**Decision: revert.** Warm median throughput fell 1.86% on the MTP
essay and 1.91% with four clients. Every timed essay run on the trial
was slower than every control run. Both C4 trial legs also had lower
medians, though individual samples overlapped.

The [Phase 12 trace](phase12.md#target-verification) attributed 9.59 ms
per MTP verification and 20.83 ms per eight-row verification to routed
gate/up and down. The [Phase 11 paired dot](phase11-expert.md) increased
register use and slowed wider batches. This trial shares activations
across waves, keeping only one projection live per wave.

## Layout

Use the existing groups of up to four assignments to one expert. For
each 32-row output group, 256 threads copy each active token's 2,048
Q8 values and 64 scales into LDS once. Four pairs of waves each handle
eight rows. Even waves compute gate and odd waves compute up. Each
wave still owns a complete dot, including the original integer groups,
minimum correction, superblock order and wave reduction. After a barrier,
one wave per consumer applies SiLU, multiplies and quantizes all 32 rows
to the original token and rank. The down projection and final rank order
are unchanged. Restrict the trial to matching Q4_K or Q5_K projections
at widths 2–16.

Release, gfx1151, ROCm Clang 22.0.0, Phase 11 control (`050f239`) and
trial based on `e06bbab`. Code object metadata from `libgungnir_qwen4.so`:

| Format | VGPRs per lane, control → trial | LDS bytes per block | Scratch bytes |
|---|---:|---:|---:|
| Q4_K | 82 → 68 | 512 → 10,240 | 0 → 0 |
| Q5_K | 92 → 73 | 512 → 10,240 | 0 → 0 |

The trial reserves all four activation rows even for singleton experts.
At 64 KiB LDS per CU, at most six such blocks fit by LDS capacity.
These are static limits; the register savings alone cannot establish
achieved occupancy or speed.

## Correctness

Use Qwen4-35B-A3B-UD-Q4_K_XL, original weights, FP16 KV and the full
verification vocabulary. Both `qwen4-kernels` and `dflash2-kernels`
passed. The trial added a direct comparison against the packed kernel
for both formats at widths 2, 3, 4, 8 and 16. All Q8 values and finite
scales matched exactly, including a zero input and experts shared by
more than four tokens.

`gungnir-batch-test "$MODEL" --mtp --four` passed with four predictors,
16 verification rows, two rejected spans and zero subsequent AR KLD.
Matched-schedule isolation had zero maximum KLD and absolute error.
The separate original-path greedy prefix diagnostic was 0/9 on A,
5/5 on B and C, and 3/3 on D.

Frozen oracles matched all 684 greedy tokens with zero prompt top-64
KLD and maximum difference: MTP depth three on the essay (300), then
DFlash2 depth seven on code, reasoning and JSON (128 each). All used
65,536 draft rows. These checks preceded timing under the same exclusive
GPU and build locks.

## Warm ABBA

Run the [printing press essay](../09-10-baselines/phase9.md#reproducing-the-diagnostics)
with `--memory-stats`, then the Phase 11 four-client HTTP panel with
four predictors and a fixed client executable. Restart the process for
each leg. Both workloads used MTP depth three and 65,536 draft rows.
Use one warm-up on the essay and three on C4, followed by three timed
runs per leg. A is the control; B is the split kernel.

| Metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Essay median tok/s | 68.637 | 67.427 | 67.355 | 68.813 |
| Essay median TTFT, ms | 76.155 | 76.468 | 76.428 | 76.229 |
| C4 median steady tok/s | 128.874 | 125.775 | 126.095 | 127.847 |
| C4 median device power, W | 85.011 | 85.010 | 85.043 | 85.000 |
| C4 server major faults | 81,693 | 81,231 | 80,133 | 75,027 |
| C4 server reads, MiB | 1,564 | 2,460 | 2,312 | 1,897 |
| C4 host full memory stalls, ms | 246 | 680 | 449 | 937 |

Pooled medians [min–max] across six timed runs per build:

| Metric | Control | Trial | Change |
|---|---:|---:|---:|
| Essay tok/s | 68.647 [68.021–68.824] | 67.369 [64.526–67.432] | −1.86% |
| Essay verification ms | 3,974.3 [3,963.7–4,010.2] | 4,057.7 [4,054.0–4,253.2] | +2.10% |
| C4 steady tok/s | 128.385 [127.521–129.855] | 125.935 [116.820–131.080] | −1.91% |

Sum verification time over depth buckets for each 300-output essay.
Every leg reported 151 cycles and 148/307 drafts accepted. Timed runs
had zero process major faults and storage reads; the largest host full
memory stall total was 4.67 ms. All 48 timed HTTP streams reached 400
tokens. C4 power and memory measurements include warm-ups, so the
effect of paging on timed C4 runs remains uncertain.

The essay regression rules out keeping this layout. The extra barrier,
LDS traffic and block residency limit are possible costs. This experiment
did not isolate them or measure the routed kernels separately.
