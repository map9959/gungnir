# Phase 24: Qwen4 performance, residency and accuracy (GUNG-499)

Start from [Phase 23](phase23.md) at `e003093`, production `8c12c2b`.
Keep Q4_K_XL, FP16 KV, M4 depth three, 65,536 draft rows, default
screening and the exact Q6_K target. Use four predictors for C4.
Adaptive drafting remains a separate opt-in experiment.

## Targets and controls

| Workload | Prior paired tok/s | Checkpoint | Improvement needed |
|---|---:|---:|---:|
| Native solo | 96.028 | 100 | 4.14% |
| Changing-prompt HTTP C4 | 214.567 | 230 | 7.19% |
| Native 8K prefill | 3,213.636 | 3,500 | 8.91% |
| Native 32K prefill | 2,926.452 | 3,100 | 5.93% |

For 8,143 and 33,370 tokens those targets require about 207 and
638 ms less TTFT. Compare the standard six HTTP workloads to the
same-device Loom 0.3.0 panel independently. The previous HTTP prefill
gaps were 177 and 685 ms. C4 ranges overlapped. Use both orders for
paired C4, retaining faults, cache counts, timing ranges and power.
Do not infer speed from the 3.03 GiB difference in peak device usage.

For the separate [document-only diagnostic](phase23.md#effect-of-the-32k-prompt-on-decode),
use `gungnir-concurrent LABEL 1 --url ENDPOINT --loom 32k-doc DATA_DIR`
on fresh server instances. This preserves the document bytes without
the essay instruction. Keep the same 128-output limit, warmup and
cache rejection rule as `32k`. A repeat reusing most of the prompt
does not establish a cold-request median. The standard panel continues
to use the pinned client and `32k` essay request.

## Parallel investigations

Device time from Phase 23 traces sizes each opportunity. A faster
operator must still improve the unprofiled workload.

| Ticket | Investigation | Constraint or baseline |
|---|---|---|
| GUNG-500 | Routed prefill GEMM | 2,455 ms at 32K. Preserve expert locality and avoid duplicate descriptor scans. |
| GUNG-501 | Integration and qualification | Compare the combined build with `e003093`. |
| GUNG-502 | HC residual and projections | Deferred and routed passes together took 1,174 ms at 32K. Include both output layouts. |
| GUNG-503 | Decode projections | Width-eight gate/up and down took 10.72 ms per pass. Check actual route distributions. |
| GUNG-504 | Solo speculation | Measure commits and cost per cycle on held-out prompts. |
| GUNG-505 | [Loom residency and architecture](phase24-505.md) | At 32K the allocation difference comprises 1.80 GiB of parameters and 1.43 GiB of other storage. |
| GUNG-506 | Concurrent speculation and scheduling | Compare changing prompts, mixed tails, graph reuse and rollback. |
| GUNG-507 | Sparse KV prefill | 1,615 ms at 32K. Preserve masks, query order within reductions and causal boundaries. |
| GUNG-508 | Packed dense WMMA | 2,190 ms at 32K. Check generated load order and real chunk sizes. |
| GUNG-509 | FP32 and CPU reference differences | 438/2,112 corrected FP32 positions above 0.001 nats. Preserve fixtures and thresholds. |
| GUNG-510 | Chunk and batch divergence | Reproduce boundary and slot differences before proposing fixes. |
| GUNG-511 | GDN convolution and scan | 220 and 642 ms at 32K. Preserve history, state and C16 boundaries. |
| GUNG-512 | [Larger single-stream prefill chunks](phase24-512.md) | Test whether fewer weight passes justify extra workspace. |

The 8K trace attributes 32.60 + 1.98 ms to Q8 weight packing and
3.96 ms to HC weight expansion. Even removing these calls entirely
would cover less than a fifth of the native checkpoint gap. Include
consumer throughput and residency when evaluating a cached layout.

The 33,370-token trace ends with 602 rows costing 317.24 ms, including
101.59 ms of routed GEMMs. The eight full chunks spent 285–300 ms each
on routed GEMMs. Test three alternatives: 4,352 rows to absorb the
short tail at 32K, 6,144 to preserve 2,048-row attention boundaries
with moderate extra scratch, and 8,192 to process the 8K document in
one pass. The last shape uses all 65,536 possible routing indices;
only nonempty tile starts fit in 16 bits. Keep larger shapes isolated
until exact continuation and memory checks pass.

## Rejection log

Start with the [Phase 23 findings](phase23.md#rejection-log). Record
the workload, control, measured change, correctness gates and specific
condition for retesting. Keep unmeasured hypotheses and invalid runs
separate from measured losses. Preserve reports even for branches
that contribute no production code.

* [Concurrent scheduling](phase24-506.md): pruning a single row
  increased replay time from 28.82 to 31.14 ms. Revisit after
  six- and seven-row dispatches beat width eight. A second candidate
  gave at most 7.023 vs 6.547 commits per cycle before accounting for
  verification cost. Rejected drafts contributed only 15 unique
  forecasts in 558 misses. Keep the existing scheduler.

## Qualification

Gate candidate timing on operator tests and frozen oracles. For the
combined build, check all CTests, 1,016 frozen greedy IDs, per-slot
tokens and counts, mixed-width replay, swapped histories, pooled
rollback, cancellation, stalled readers, slot reuse, and the packed
3,840-row continuation. Compare corrected FP32 reports per workload.
Any intentional accuracy change needs separate evidence and review.
Keep the 32 GiB cap and 2 GiB reserve.
