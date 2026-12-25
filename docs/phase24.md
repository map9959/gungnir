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
| GUNG-502 | [HC residual and projections](phase24-502.md) | Deferred and routed passes together took 1,174 ms at 32K. Include both output layouts. |
| GUNG-503 | Decode projections | Width-eight gate/up and down took 10.72 ms per pass. Check actual route distributions. |
| GUNG-504 | Solo speculation | Measure commits and cost per cycle on held-out prompts. |
| GUNG-505 | [Loom residency and architecture](phase24-505.md) | At 32K the allocation difference comprises 1.80 GiB of parameters and 1.43 GiB of other storage. |
| GUNG-506 | Concurrent speculation and scheduling | Compare changing prompts, mixed tails, graph reuse and rollback. |
| GUNG-507 | [Sparse KV prefill](phase24-507.md) | 1,615 ms at 32K. Preserve masks, query order within reductions and causal boundaries. |
| GUNG-508 | [Packed dense WMMA](phase24-508.md) | 2,190 ms at 32K. Check generated load order and real chunk sizes. |
| GUNG-509 | [FP32 and CPU reference differences](phase24-509.md) | 438/2,112 corrected FP32 positions above 0.001 nats. Preserve fixtures and thresholds. |
| GUNG-510 | [Chunk and batch divergence](phase24-510.md) | Short continuations now match grouped prefill. Longer scans and Qwen3.6 M3 differences remain open. |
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

## Retained performance changes

* [Longer chunks](phase24-512.md): single-stream FP16 KV prefill
  merges pairs of 4,096-row chunks when the second has at least 3,840
  rows and memory allows. The 8K production candidate improved 3.74%;
  the 32K experimental build improved 2.74%. This costs 0.55 GiB
  for eligible contexts. Tight-cap fallback matched the 8K oracle.
* [HC prefill](phase24-502.md): combine K128 packing with a vectorized
  gate and a separate partial tile. Both 8K pairs improved, saving
  18.31 ms (+0.73%). K128 on its own lost in Phase 23. Keep the
  3,840-row threshold and both packed and row-major output paths.
* [Dense WMMA](phase24-508.md): register prefetch at 3,840–4,096
  rows saved 27.57 ms at 8K (+1.10%) without additional GPU allocation.
  This test used the original 4,096 + 4,047 split.
* [Sparse KV prefill](phase24-507.md): separate score storage removes
  two barriers, and eight lanes compute the softmax corrections together.
  All five mask replays matched. Both 32K pairs improved, saving
  111.9 ms on average (+1.01% throughput). Control TTFT varied by 81 ms.

## Correctness changes

`cf8017d` keeps BF16 prefill projections for one- to four-token
continuations ending within the first 64 rows. The 32+1 rain lesson
matched solo across all 256 C4 outputs. The same dispatch on 32+1 and
32+4 cost about 18 ms extra per affected call in the broader trial.
Initial tiny prompts keep the decode shortcut. Extending this change
past 64 rows worsened some long-scan comparisons, so those tails
retain the original dispatch.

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
* [Intermediate chunk sizes](phase24-512.md): both 4,352 and 6,144
  rows pushed the second 8K chunk below 3,840 and regressed. Revisit
  once partial attention spans and medium-size projections improve.
* [Router diagnosis](phase24-509.md): sorting each backend's own
  scores recovered all ordered expert IDs across 1,342 prose and code
  rows per backend. A common double-precision projection preserved
  the first disagreements. Supplying earlier FP32 scores restored the
  story step-20 winner, but even matching all router scores left step
  13 above threshold. Investigate that step with matched inputs.
* [Sparse attention](phase24-507.md): three-plane staging used the
  entire 64 KiB LDS budget but lost to separate scores. Packing V to
  save space spilled 80 private bytes per thread. Retest when more
  metadata can be staged without disrupting coalesced loads.

## Qualification

Gate candidate timing on operator tests and frozen oracles. For the
combined build, check all CTests, 1,016 frozen greedy IDs, per-slot
tokens and counts, mixed-width replay, swapped histories, pooled
rollback, cancellation, stalled readers, slot reuse, and the packed
3,840-row continuation. Compare corrected FP32 reports per workload.
Any intentional accuracy change needs separate evidence and review.
Keep the 32 GiB cap and 2 GiB reserve.
