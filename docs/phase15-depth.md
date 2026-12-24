# GUNG-361: cumulative confidence and wide MTP verification

Trial `e217ffd` on `d9c0c92`, Qwen4-35B-A3B-UD-Q4_K_XL, gfx1151,
Release, HIP Clang 22 and host GCC 16.2. The Phase 14 rocprofv3 essay
trace showed partial or complete rejection on 29 of 40 depth-three
cycles. The first two routed GU kernel variants accounted for 21.78%
of kernel time. Test whether fewer speculative rows can save enough
draft and target work to cover the per-round host synchronization.

At `--mtp-min-prob 0.85`, multiply the shortlist probabilities of
successive greedy drafts. Stop extending the prefix when the product
falls below the floor. With four streams, try a second draft round
only when all four are eligible and clear the floor. The scheduler
allows at most two drafts per stream and counts a first-draft hit as
enough to recover depth. The synchronous replay also probes three drafts.
Full target verification, PLE and rollback arithmetic are unchanged.

## Gates and replay

`qwen4-kernels` and `qwen4-depth` passed. Frozen printing-press essay:
300/300 greedy, top-k KLD and max absolute difference zero. The trial
set the batch test's MTP confidence to 0.85. `--mtp --long` passed four
sparse pooled block rollbacks and eight rejected spans with zero AR KLD;
`--mtp --four` passed with six rejected spans and zero AR KLD.

`gungnir-verify-width MODEL 96 .85` under `--bench`, one warmup and two
measured runs. All greedy prefix and repeat checks passed. No measured
major faults or storage reads. Width is a ceiling before early stops.

| Width | Streams | Committed | ms/cycle (mean) | tok/s (range) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 96 | 17.816 | 56.10–56.16 |
| 2 | 1 | 163 | 22.025 | 77.02–77.17 |
| 3 | 1 | 187 | 23.995 | 81.17–81.19 |
| 4 | 1 | 195 | 24.574 | 82.65–82.67 |
| 8 | 4 | 645 | 38.180 | 175.98–175.98 |
| 12 | 4 | 682 | 40.260 | 176.44–176.48 |
| 16 | 4 | 686 | 40.165 | 177.90–177.92 |

W12 delivered just 0.27% over W8. Each width advances to a different
token position in 96 cycles, so these rates alone cannot establish a
request-level improvement.

## Paired requests and decision

Warm ABBA under `--bench`, two measured repetitions per leg. Both arms
used the trial binary to hold the host compiler constant. A used the
unchanged zero-floor path, B used 0.85. M4 depth 3, shortlist 65,536,
original weights. Median [min, max] across four samples per arm:

| Workload | A tok/s | B tok/s | Change |
|---|---:|---:|---:|
| Native printing-press essay, 300 tokens, one warmup | 78.295 [78.219, 78.351] | 76.897 [76.865, 76.962] | −1.79% |
| HTTP C4 changing lighthouse prompts, overlap | 161.73 [155.07, 162.44] | 157.97 [154.84, 161.55] | −2.32% |

Native drafted 301 → 293, accepted 150 → 145, and required 149 → 154
verification cycles. The extra target passes outweighed the savings.
HTTP used `pressure10.sh c4 none q4` with four predictors, context 1024,
default client warmups and fresh timestamps. All eight measured passes
returned 400 tokens and 400 events per stream. Server storage reads
increased by 62–87 MB per leg including warmups. HTTP ranges overlap
and prompts vary, so the HTTP result shows no clear win.

Revert the trial, including the test override. Keep the existing
single-stream depth policy and four-stream one-draft cap. No target
arithmetic or default changes; the Phase 13 FP32 panel was not rerun.
