# Phase 13: Qwen4 cooperative megakernels and floating-point WMMA

**GUNG-319 · In progress.** Start at [Phase 12](phase12.md) `6a29c53`
(production build `fae8f02`). The first decision is whether FP16 matrix
instructions can reduce routed verification time while preserving target
quality. Independently test how much a resident grid can save by carrying
work across dispatch boundaries. Keep both changes independently selectable
during evaluation.

## Scorecard

Use the original Qwen4-35B-A3B-UD-Q4_K_XL shards, FP16 KV, full 248,320-row
target head, MTP depth three and 65,536 draft rows. Hold four predictors,
16 available verification rows and 12 snapshots fixed for kernel comparisons.

| Workload | Phase 12 | Phase 13 milestone | Local Loom 0.3.0 |
|---|---:|---:|---:|
| Warm native essay, tok/s | 69.41 | 78 | — |
| HTTP short decode, tok/s | 69.35–69.38 | 78 | 98.00 |
| HTTP four streams (C4), aggregate tok/s | 126.94–128.34 | 155 | 218.77 |
| HTTP 8K prefill, tok/s | 2,430–2,443 | 2,700 | 3,463 |
| HTTP 32K prefill, tok/s | 2,162 | 2,350 | 3,080 |
| Unrelated 32K first text, seconds | 145.56 first panel; 80.02 repeat panel | ≤30 each | — |

Decode is primary. Carry forward the missed prefill milestones and measure
shared-kernel effects; defer dedicated attention and scan rewrites. At fixed
acceptance the essay needs about 11% less time per token and C4 needs 17–18%.
Loom rates provide context; templates, cache hits and draft policies differ.
There is no matched Loom versus Gungnir accuracy ranking yet.

### Local Loom repeat (GUNG-329)

The Loom column uses fresh runs of the [same presets](phase11.md#local-loom-control)
and client SHA-256 `adfbbde837823c066cfbdcacb0777cbc49d191568de405803290e83eb4dfc412`.
All three sessions passed the smoke check, with median sampled device power
84.985–84.997 W and maximum sampled VRAM plus GTT 29.38 GiB. Three trials
per row gave 101.28 tok/s for 2K decode and 3,262/3,125/3,397 tok/s for
1K/2K/16K prefill. The 32K decode workload had 33,400 prompt tokens and
128 outputs. With no prefix reuse the first request achieved 88.47 tok/s
and 10.92 s TTFT. The two repeats reused 1,024 tokens each and delivered
92.11/92.20 tok/s with 10.57 s TTFT. All three C4 passes were valid.

## First decisions: run these controls in parallel

**GUNG-320 — Freeze numerical controls before tuning.**

* Keep the [external CPU replay](qwen4-reference.md) and frozen Phase 12
  fixtures unchanged. Run `check` and `check-cached` on prose, code and long
  input. Record full-vocabulary KL(reference || candidate) in nats, mean,
  p95, maximum, rows above 0.001, forced argmax agreement and free greedy
  prefix. CPU parity requires every row ≤0.001 and greedy agreement.
  Phase 12 already fails; a reduction alone cannot establish parity.
* Separately freeze an independent FP32 evaluation of the **same decoded
  GGUF weights** outside the engine. Validate operand unpacking against
  [matched-input replays](phase11-parity.md). Archive hashes, reference
  revision, precision, token IDs, prefix schedule and logits. Use disjoint
  tuning and held-out prose, code and long-context prompts, at least 2,048
  held-out positions. Score Phase 12 and candidates on identical forced
  prefixes without drafting. Include Loom only if equivalent full logits
  can be captured. Keep CPU and FP32 results separate.
* Proposed promotion rule for changed arithmetic: per held-out workload,
  mean and p95 FP32 KL no higher than Phase 12 and forced top-1 agreement
  no lower. Inspect worst rows and router changes. Publish CPU failures
  separately. Keep candidates experimental if the reference is unavailable
  or quality regresses. Preserve the old default and fixtures pending
  explicit review of any unresolved CPU failures.
* Before timing, check finite outputs, SNR, relative L2 and maximum absolute
  error against independently unpacked operands accumulated in double.
  Freeze per-operator tolerances from reference rounding tests. Separate
  input rounding from accumulator error. Test widths 1–5, 8, 12, 15–17,
  tails, zero inputs, near ties and repeated experts. Require identical
  greedy decisions for candidate AR and speculative verification on the
  same prefixes, including rejection and rollback. Retain matched-schedule
  checks and report chunk changes across 4/5 and 64/65 separately.

**GUNG-321 — Establish the dispatch and memory budget.** Recollect integrated
AR, MTP, C4 and sparse 32K traces. The [43.80 ms eight-row trace](phase12-controls.md)
is from Phase 11. Count actual launches, graph replays, live rows, gaps and
intermediate bytes per pass. Use ROCm counters for bandwidth, VMEM waits,
WMMA utilization, spills, VGPRs and LDS occupancy. Check the payload floor
at 210–230 GB/s. Compare traced and untraced timings; a dispatch boundary
does not imply a DRAM round trip. Replay captured routes with
`gungnir-verify-width` and record committed tokens per millisecond.

## Kernel experiments after both controls

1. **GUNG-322 — Routed experts first.** Phase 12 MTP spent 9.76 ms here
   versus 6.90 ms in Loom. Test two-wave gate/up, FP16 WMMA with FP32
   accumulation, ordered SwiGLU and down projection. Start with fixed
   four-row groups, then vary inline deduplication and work lists for up
   to 16 live rows per expert. Measure useful tile occupancy, redundant
   loads and routing cost. Grouping alone could remove only 9.92% of
   width-eight groups. Screen for ≤8 ms MTP and ≤18 ms at width eight.
2. **GUNG-323 — Cooperative hyperconnections, parallel with 322.** Hold
   arithmetic fixed. Fuse residual combine and normalization, down/inject
   and up/mix into one cooperative launch per eligible block. Preserve
   stream order, PLE exceptions, attention outputs and draft taps. Compare
   with the [already fused narrow up epilogue](phase10-megakernel.md).
   The down projection needs all four streams; a block barrier is insufficient.
   Size the grid from actual resident blocks with 64 KiB LDS/CU; use grid-wide
   synchronization and fall back before launch if unsupported. Test graph
   replay and repeated epochs. Target ≤2.6 ms from 3.12 ms MTP. Reject
   fusion if synchronization or lost occupancy consumes the savings.
3. **GUNG-324 — Batch recurrent updates across spans.** [Phase 10](phase10-batching.md)
   cut 240 launches to 60 without a reliable end-to-end win. First test a
   shared grid for QKV/gate and beta/alpha projections reading the same
   inputs. Revisit packed convolution and recurrence only if 321 identifies
   a new bottleneck. Give each span independent state, offsets and snapshots.
   Check unequal lengths, partial commits, cancellation and immediate slot
   reuse. Require lower C4 time without a single-stream regression.
4. **GUNG-325 — Dense Q8 and shared FFN.** Agree on activation ownership
   with 322–324. Compare existing layout, split scales with unchanged math,
   then BF16 WMMA with FP32 accumulation and scaling. Include producer
   conversions, remaining Q8 consumers, repack time and peak allocations.
   Remove redundant quantization only after the last consumer migrates.
5. **GUNG-326 — Full Q6_K head.** Reuse the activation interface from 325.
   Test BF16 codes and inputs with FP32 block scaling across widths 1–16.
   Compare all logits and winners to the corresponding scalar reference.
   Keep full target evaluation; exclude approximate screening. Stop if the
   [isolated speedup again fails to transfer](phase12-head.md).

**GUNG-327 — Integrate one winner at a time.** Reprofile each combination.
For grouped rows, fuse expert down and weighted combine only with explicit
ownership of all contributions and deterministic reduction. Single-row decode already
does this. Also measure top-eight selection plus grouping in one block at
widths 2–8, preserving ties and rank order. Expand the resident grid
across stages only where dispatch savings exceed synchronization, scratch
traffic and occupancy loss. Retest wider speculation only if measured
committed tokens/ms beats width eight at actual acceptance. At Phase 12
control acceptance, widths 12/16 needed cycles below 53.4/59.6 ms.

**GUNG-328 — Independent residency track after 321.** Trace PLE page misses,
then test bounded asynchronous staging of known prompt rows with explicit
completion and cancellation. Compare equal memory budgets against the
[reverted caches](phase12-ple.md). Run unrelated 2K and 32K first requests
and immediate repeats in both orders. Record every timeout, worst TTFT,
reads, major faults, memory pressure and peak VRAM plus GTT. Require all
first requests ≤30 s and no repeat regression to call the stall resolved.

## GUNG-329: release decision

Use separate specialist branches off `phase13-qwen4`, native C++/HIP and
one hypothesis per branch. Serialize builds with `scripts/run_build.sh`
and GPU tests, profiles and timings with `scripts/run_gpu.sh` (plain,
`--profile`, `--bench`). Hold nominal 100 W, 32 GiB cap and 2 GiB reserve.

* Run CTest and the [Phase 12 qualification](phase12.md#correctness)
  including 29 frozen comparisons on the legacy path, nine rollback cases,
  both models, slot isolation and 1–16 clients. Test changed arithmetic
  against 320, then compare fused and unfused versions at identical math.
  Keep MQ4, Q8 KV and hybrid drafting separate.
* Run warm interleaved ABBA and reverse-order repeats on real text. Report
  revisions, compiler, medians, ranges, accepted tokens per cycle, power
  and fault-free timings alongside all attempts. Prefer ≥3% end-to-end
  gains in both orders; require strong repeatability and low complexity
  for smaller gains. Revert regressions and document negative results.
* Repeat the same HTTP client and [local Loom controls](phase12.md#same-hardware-loom-repeat-gung-318).
  Report uncached and reused prompts separately. Publish the scorecard,
  numerical failures and unresolved stalls even if decode targets pass.
