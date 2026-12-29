# Phase 13 dispatch and memory budget (GUNG-321)

Phase 12 release binaries (`fae8f02`, Release, ROCm Clang 22.0.0,
gfx1151 on map9959). The Qwen4 library SHA-256 is
`e64fabc1de58526fb32f87f3e46f60bb182c4fd63f792df8aa62f20aeffa74a6`.
Original Qwen4-35B-A3B-UD-Q4_K_XL shards, FP16 KV, full target head,
no repack, default memory limits. No kernel or policy changes.

## Fixed prompts and route replay

Run `scripts/run_gpu.sh --bench -- build/gungnir-verify-width "$MODEL" 48`.
The [fixed prompts and protocol](phase12-controls.md#fixed-width-verification)
include proposal, target and rollback. Four predictors, 16 available rows,
12 snapshots. Within each width the engine checked all greedy prefixes and
per-slot commit sequences. All 21 sequences also matched the archived capture.
Replaying the [captured IDs](phase12-controls.md#route-replay) offline
(`158291d4d0b3f59b887c7b571be51e05611a007b448faf8172ede988db6e6314`,
SHA-256) reproduced the group counts. This pairs current timing with historical
routes; matching commits alone cannot establish identical expert IDs.

| Rows | Commits / 48 cycles | Warm ms/cycle | Committed tokens/ms | Group fill | Live groups / launched | Main GB | Ideal ms at 230–210 GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 18.70 / 19.29 | .05348 / .05184 | fused | — | 2.95 | 12.81–14.03 |
| 2 | 82 | 24.23 / 24.11 | .07051 / .07085 | 32.7% | 76.5% | 3.30 | 14.35–15.72 |
| 3 | 104 | 30.72 / 28.26 | .07054 / .07667 | 37.8% | 66.1% | 3.60 | 15.66–17.16 |
| 4 | 109 | 32.61 / 32.50 | .06964 / .06988 | 41.5% | 60.3% | 3.89 | 16.91–18.52 |
| 8 | 325 | 44.15 / 52.87 | .15337 / .12807 | 49.7% | 50.3% | 4.70 | 20.44–22.39 |
| 12 | 395 | 64.35 / 69.05 | .12789 / .11918 | 54.4% | 46.0% | 5.36 | 23.32–25.54 |
| 16 | 441 | 69.51 / 66.64 | .13217 / .13788 | 58.3% | 42.9% | 5.88 | 25.57–28.00 |

All 14 warm repetitions had zero major faults and storage reads. System
full memory pressure still increased 12.63 ms during the slower eight-row
sample and 17.12 / 34.32 ms at twelve. Keep those samples in the range.

A second process reproduced every commit sequence, also with zero major
faults and reads in all 14 warm samples. In table order, the pairs in
tokens/ms were .04451/.05365, .07094/.07093, .07598/.07666,
.06949/.06995, .15319/.15427, .14646/.14769 and .13671/.13713.
At eight rows the four-sample median was .15328, vs .13742 at twelve
and .13692 at sixteen. Keep eight as the four-slot control.

For W rows and G mean four-entry groups per layer, fill is `8W/(4G)`;
`G/(8W)` measures the fraction of grid Y with work. At eight rows the
32.21 groups average 1.99 useful rows, just 12.4% of a 16-row tile if
assigned one tile each. Even perfect regrouping to 29.01 experts fills
only 13.8%. Measure unpacking and early returns alongside WMMA speed.
The [streaming model](../09-10-baselines/phase10-profile.md#logical-streaming-budget) uses
`2.278 + 0.08356 × mean distinct experts` GB per target, with uniform
expert reuse across layer types. This assumes one read per unique matrix,
excludes drafts, KV and activations, and allows no cross-pass cache hits.

Three intermediate buffers alone cost the following per target if each
element is written and read once. For each row, expert activations use
`40 × 8 × (512 + 16 × 4)` bytes including scales. Grouped down writes
`40 × 8 × 2048 × 4` bytes before combine (absent at width one). The head
writes `248320 × 4` bytes before argmax. Including reads gives 2.36 MB
at one row, 22.79 MB at three and 60.78 MB at eight. Even if the grouped
down buffer entirely missed cache, removing both transfers at eight rows
would save only 0.18–0.20 ms at the assumed streaming rates. Dispatch
counts alone cannot establish off-chip traffic.

The archived ID stream also gives the group-size distribution directly.
For each expert with `c` assignments count `floor(c/4)` full groups and
one tail if `c % 4` is nonzero. Over 1,920 layer observations at width
eight, mean counts for one through four live entries were 15.37, 7.68,
3.35 and 5.80. At width three they were 10.05, 3.46, 2.34 and zero.

## Resource limits

Rechecking the Phase 12 300-token essay trace gives 151 timed targets:
1/33/77/40 at widths 1/2/3/4. Width three took 26.44 ms summed kernels
(9.72 routed, 7.18 dense outside shared, 3.11 HC, 1.80 head). In the
same release's untraced `mode-mtp` run, all three timed repetitions had
zero major faults and storage reads, 69.37–69.41 tok/s. The first timed
repetition spent 1,997.07 ms verifying 77 width-three passes, **25.94 ms
per target including gaps**. The trace's 24.49 ms median gap cannot be
treated as available launch savings.

Width-three dispatch metadata and static disassembly of that release:

| Kernel | Calls | Threads | VGPR | LDS bytes | Global/buffer load sites | VM wait sites |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K gate/up | 24 | 256 | 88 | 512 | 72 | 68 |
| Q5_K gate/up | 16 | 256 | 96 | 512 | 76 | 74 |
| Q5_K down | 16 | 128 | 72 | 0 | 54 | 60 |
| Q6_K down | 24 | 128 | 88 | 0 | 78 | 68 |
| Q8 GEMV including shared | 170 | 128 | 40 | 0 | 9 | 8 |
| Q6_K head | 1 | 128 | 56 | 0 | 17 | 10 |

Count `s_waitcnt` with `vmcnt` and load instructions in `llvm-objdump
-d --demangle` on the extracted gfx1151 image. Static sites say nothing
about cycles stalled. These six specializations contain no `v_wmma` or
scratch loads/stores. All 814 dispatches report zero scratch. Using
64 KiB/CU and 32 wave32 slots, LDS alone permits 128 gate/up blocks,
whereas wave slots permit only four before register constraints. The
512-thread GDN recurrence uses 8,704 bytes (seven by LDS, two by waves);
the 256-thread split-KV first pass uses 16,384 (four by either limit).
At 40 CUs the recurrence's 32 blocks cannot cover every CU simultaneously.

## Integrated traces

Use `scripts/run_gpu.sh --bench -- rocprofv3 --hip-trace --kernel-trace
--stats --output-format csv -d "$OUT" -- ...` with separate directories.
The default runtime produced no AR CSV; select the ROCm 7.2.1 HIP/HSA
libraries. For HTTP add `--disable-signal-handlers true` and use the
[four-stream protocol](phase12-controls.md#four-stream-trace) with the
Phase 12 server and client. Native `gungnir-bench` uses one warm-up,
`--memory-stats --spec-stats --warmup 1 --reps 1` and either M3 or M4
(depth 3, draft vocab 65536). Use the printing-press essay with 64
outputs for short runs. The four-predictor control is the batch driver;
native runs exercise the single-stream policy.

Sort dispatches by start time. After the last prompt, start at target
`embed_init_kernel<true>` (grid Y = live rows), require 40 router
projections and end at the batched stage-two argmax. Join correlation
IDs to `hipGraphLaunch` in the HIP CSV. The wider interval from the
first target start to last target end includes intervening drafts and
rollback but omits initial proposals and final cleanup.

| Workload | Width:pass count | Rows | Target dispatches / graph launches | Wider interval: dispatches / in graphs / graphs |
|---|---|---:|---:|---:|
| AR | 1:63 | 63 | 48,762 / 63 | 49,134 / 48,762 / 63 |
| MTP | 1:1, 2:9, 3:18, 4:7 | 101 | 28,450 / 35 | 31,433 / 31,038 / 80 |
| C4 | 1:1, 4:6, 7:1, 8:235, 9:1 | 1,921 | 279,799 / 244 | 307,894 / 288,546 / 878 |
| Sparse MTP | 2:4, 3:7, 4:1 | 33 | 10,368 / 12 | 11,381 / 11,250 / 28 |

Every target dispatch mapped to a graph, one replay per pass. Median
milliseconds per target by width (independent medians; gap = span minus
dispatch sum, includes profiler overhead):

| Workload / rows | Calls | Sum | Gap | Routed | Dense | Shared | Router | HC | GDN | Head |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AR 1 | 774 | 19.19 | 27.86 | 4.10 | 7.25 | .90 | 1.08 | 2.79 | .56 | 1.77 |
| MTP 2 | 814 | 23.38 | 26.29 | 7.21 | 7.22 | 1.47 | 1.16 | 2.93 | .69 | 1.79 |
| MTP 3 | 814 | 26.42 | 24.48 | 9.69 | 7.15 | 1.64 | 1.18 | 3.12 | .84 | 1.80 |
| MTP 4 | 814 | 29.01 | 22.92 | 11.59 | 7.29 | 1.77 | 1.18 | 3.30 | 1.01 | 1.82 |
| C4 8 | 1,158 | 43.92 | 26.58 | 20.90 | 7.93 | 1.82 | 1.56 | 4.13 | 2.63 | 3.26 |
| Sparse 2 | 864 | 24.97 | 26.26 | 7.18 | 7.20 | 1.41 | 1.16 | 2.90 | .70 | 1.79 |
| Sparse 3 | 864 | 27.99 | 24.59 | 9.55 | 7.18 | 1.54 | 1.16 | 3.06 | .81 | 1.80 |

Sparse M4 used `--prompt-file doc_32000.txt --ctx 33792 --max-tokens 24`
(33,370 prompt tokens). Width three adds 50 dispatches over short MTP.
Across ten attention layers, median selection was .714 ms, sparse split-KV
first pass .687 ms, scoring .264 ms and reduction .081 ms. The first pass
uses 64 VGPRs and 16 KiB LDS, selection 24 and 1,536 bytes. Neither spills
according to scratch metadata. Selection and the consumer deserve comparable
attention in a future sparse decode experiment.

At eight rows 250 wide Q8 kernels, 81 HC up kernels and the head use
WMMA (14.80 ms combined median, 34% of summed time). Q8 and head use
96 VGPRs and 8 KiB LDS; HC up uses 72 and 10 KiB. The target reports
zero scratch. The 240 GDN dispatches already share one target replay.
Prioritize routed gate/up over reducing host launch count; a GDN change
must save device work or improve occupancy to warrant another trial.

## Counter cross-check

Use matching ROCm 7.2.1 AQL with the profiling runtime. Run the same M4
essay shortened to eight outputs once per `--pmc` set: `FETCH_SIZE`,
`WRITE_SIZE`, `OccupancyPercent`, `SQ_WAVES,SQ_INSTS_VALU`. Join on
dispatch ID, discard warm-up, keep zeros. All four runs executed widths
3, 2, 3, 1. Decimal MB per target (counter KiB × 1,024):

| Width | Fetch | Write | GDN recurrence write | Grouped gate/up + down fetch |
|---:|---:|---:|---:|---:|
| 3 | 1,969.81 | 78.88 | 71.28 | 696.70 |
| 2 | 1,764.04 | 44.55 | 39.70 | 499.92 |
| 3 | 1,939.88 | 78.85 | 71.29 | 666.45 |
| 1 | 1,588.53 | 9.57 | 8.07 | fused |

GDN dominates reported writes. Each extra rejectable prefix logically
stores `30 × 32 × 128 × 128 × 4` = 62.91 MB of FP32 state. Four slots
of two rows already require 251.66 MB of snapshots per eight-row pass.
Sharing a projection grid leaves that cost intact. Counter writes rise
by only ~31.6 MB per prefix. The 417.18 MB head also reports ~210 MB
fetched. At 26.42 ms the two width-three traffic sums imply ~77 GB/s
at the counter boundary versus ~136 GB/s for the modeled weights alone.
Neither is a calibrated DRAM rate; see the [counter caveat](../09-10-baselines/phase10-profile.md#measurement-boundaries).

The two width-three passes averaged 122,880 waves for gate/up and 491,520
for down, with 2,380 and 344 VALU instructions per wave respectively.
Q8 GEMV averaged 449 and the head 734. Mean per-dispatch `OccupancyPercent`
was 108.3/102.2/59.6/94.9% respectively. Values above 100% invalidate
absolute occupancy comparisons; use the resource bounds above. This
gfx1151 `rocprofv3 --list-avail` exposes neither a VMEM stall-cycle nor
a WMMA utilization counter. The instruction sites and WMMA kernel time
share cannot measure those hardware quantities.

## Profiler cost

AR reached 21.22 tok/s traced versus 54.269–54.272 untraced. The timed
trace read 16 KiB without major faults. Both untraced repetitions had
zero major faults and storage reads.

The short MTP essay ran at 33.14 tok/s traced and 65.19–65.35 untraced
(two repetitions with the same HIP runtime). Both paths took 35 cycles
and recorded zero timed major faults and storage reads.

C4 reached 81.90 traced and 125.79 tok/s untraced. Both runs delivered
400/400 events on each stream through three warm-ups and one timed panel.
The untraced run used the system runtime and median sampled power was
85.03 W. Across warm-ups plus timing, traced/untraced server major fault
deltas were 70,373/69,361, reads 1.733/1.583 GB, and system full memory
pressure 559/75 ms. HTTP prompts vary by nonce. Use these as indicative
rates only; the fixed-width runs isolate fault-free verification.

The sparse trace reached 34.16 decode tok/s and 2,194 prefill tok/s.
Warm-up TTFT was 213.16 s (62,360 major faults, 9.33 GB reads, 29.62 s
full memory pressure). Timed TTFT was 15.21 s (844 major faults, 5.92 MB
reads). The warm-up demonstrates that the long first-request stall persists
under tracing; keep prefill and decode results separate.

With profiling disabled the same sparse workload reached 65.87–66.01
decode tok/s, again with 12 cycles, and 1,969–2,185 prefill tok/s.
Warm-up TTFT was 18.33 s (15,263 major faults, 4.03 GB reads), then
16.94 and 15.27 s with zero major faults but 2.05 and 1.41 MB read.
The large difference in warm-up reads prevents attributing the first
request delta to profiler overhead alone.
