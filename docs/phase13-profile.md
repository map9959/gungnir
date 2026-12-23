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

For W rows and G mean four-entry groups per layer, fill is `8W/(4G)`;
`G/(8W)` measures the fraction of grid Y with work. At eight rows the
32.21 groups average 1.99 useful rows, just 12.4% of a 16-row tile if
assigned one tile each. Even perfect regrouping to 29.01 experts fills
only 13.8%. Measure unpacking and early returns alongside WMMA speed.
The [streaming model](phase10-profile.md#logical-streaming-budget) uses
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
