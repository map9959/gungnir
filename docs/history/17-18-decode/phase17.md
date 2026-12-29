# Phase 17: Qwen4 throughput experiments (GUNG-386)

Start at [Phase 16](../14-16-kernels/phase16.md) `eac7ac4` on `gfx1151`. Use original
Qwen4-35B-A3B UD-Q4_K_XL weights, FP16 KV, full Q6_K target, MTP depth
three, draft prefix 65,536 plus special tokens and zero confidence floor.
Keep the 32 GiB cap and 2 GiB reserve. The intermediate HTTP goals are
90 tok/s short decode, 200 tok/s changing-prompt C4 and 3,100 tok/s 8K
prefill. Establish the control on the same build and machine as the trial.

## Experiment order

Each row lists four consecutive Punctual tickets from left to right.
Record an independent result or a concrete constraint for each design.
When a candidate misses, use the limiting resource or regression shape
to choose the next experiment in that area.

| GUNG | Area | First | Second | Third | Fourth |
|---|---|---|---|---|---|
| 387–390 | Routed gate/up | Packed activation reuse | Common fanouts | Cross-wave weight reuse | Reduce idle groups |
| 391–394 | Routed down | Q5_K/Q6_K streaming | Weighted combine fusion | Narrow output tiling | Wide write order |
| 395–398 | Dense decode | Q8 weight reuse | GDN projection fusion | Wide WMMA staging | Remove repeated quantization |
| 399–402 | Hyperconnections | Residual and norm fusion | Projection into post-processing | Prefill intermediates | Multi-row reductions |
| 403–406 | Target head | Greedy reduction fusion | Q6_K row reuse | Conservative bounds | Survivor compaction |
| 407–410 | Router and shared expert | BF16 input reuse | Router top-k fusion | Shared down and combine | Shared prefill gate/up |
| 411–414 | Sparse attention | Pooled key reuse | Partial selection | Consumer occupancy | KV union staging |
| 415–418 | Dense prefill and GDN | BF16 tile shape | Q8 dequantization pipeline | Convolution and norm | Scan output transfers |
| 419–422 | Speculation | Marginal C4 yield | Solo depth | Batched catch-up | Proposal readbacks |

## Budgets and gates

* At 299 decoded tokens in 149 cycles, 90 tok/s requires at most 22.30 ms
  per cycle. The selective native essay at 78.88 tok/s implies 25.44 ms.
  This 3.14 ms difference guides experiments; HTTP must be measured separately.
* At 6.60 tokens per four-stream cycle, 200 tok/s needs 33.0 ms per cycle.
  At 39 ms it needs 7.8 tokens per cycle. Report both factors and actual
  verified rows. Keep fixed-width replay separate from HTTP overlap.
* At 8,143 tokens the 3,100 tok/s budget is 2.627 s. Separate cold PLE
  waits from warm prefill. Recheck 32K for sparse attention changes.
* Start with the [component traces](../14-16-kernels/phase15-audit.md) and Phase 16 results.
  Use focused `rocprofv3` captures through `scripts/run_gpu.sh --profile`
  to compare waves, instructions, waits, LDS and register pressure where
  available. Distinguish logical traffic from measured memory bandwidth.
* Require operator checks, frozen greedy/KL checks and affected rollback
  paths before paired `--bench` ABBA. Preserve integer target arithmetic and
  FP32 residuals. Keep screening opt-in. Apply [per-workload quality
  gates](../11-13-verification/phase13-quality.md) before considering arithmetic changes.
* Rebuild the combined branch, run CTest, replay widths and corrected FP32
  controls, then compare the full HTTP panel. Report variation, unresolved
  accuracy failures and regressions separately.

## HTTP control

Three repetitions per primary target on `eac7ac4` with the Phase 15
HTTP client and the default runtime. Each row ran under its own benchmark
lock. All three had zero process major faults.

| Workload | Control tok/s | Goal tok/s | Required gain | Median W |
|---|---:|---:|---:|---:|
| Short essay | 79.14 | 90 | 13.7% | 85.09 |
| Changing-prompt C4 | 170.13 | 200 | 17.6% | 84.99 |
| 8K prefill | 2,721.77 | 3,100 | 13.9% | 86.58 |

The other six control rows also had zero process major faults. The
2K prefill control lasted only 16 power samples (0.2 s interval);
its reported upper median was 102.74 W, with a 35.84–115.50 W range.
Treat that row as a short burst. The nominal power setting remained
unchanged. At 32K, control decode rose from 68.92 tok/s on the first
request to 71.83 and 71.80 on the repeats.

## Solo baseline

The 40-token printing-press essay took 19 cycles with 20 of 38 proposals
accepted. Exclude dispatches through the first Q6_K head (prompt). The
remaining 15,154 dispatches sum to 25.27 ms/cycle. The trace itself slowed
decode to 42.66 tok/s. Use unprofiled runs for throughput.

The profiling build of HIP/HSA and matching AQL profiling library (7.2.1)
were used only for `rocprofv3`. The system runtime completed without
registering dispatches, and mixing profiling runtimes aborted during
queue creation. Check the `kernels` and `counters_collection` views of
the resulting SQLite databases. The separate counter pass recorded both
`SQ_WAVES` and `SQ_INSTS_VALU` for 16,624 dispatches including prefill.
For each specialization, divide total VALU instructions by total waves.

| Selected kernels | ms/cycle | VGPRs | VALU instructions/wave |
|---|---:|---:|---:|
| Streaming Q4_K gate/up | 2.450 | 152 | 1,716 |
| Streaming Q5_K gate/up | 2.043 | 176 | 1,996 |
| Grouped Q5_K down | 1.357 | 72 | 350 |
| Grouped Q6_K down | 1.888 | 88 | 318 |
| Width-three GDN Q8 GEMV | 2.027 | 40 | 468 |
| Width-three other Q8 GEMV | 1.845 | 40 | 466 |
| HC down split-K | 1.228 | 32 | 569 |
| Width-three full Q6_K head | 0.949 | 56 | 734 |

Each time is amortized over all 19 cycles, including cycles where the
specialization did not run. For example the width-three head ran ten
times, costing about 1.80 ms per actual call.

## Decisions by area

These measurements isolate one change at a time against the control.
Use combined results for overall throughput; the individual percentages
cover different widths, prompt lengths and benchmark windows.

* [387–390: routed gate/up](phase17-387.md). Extend four-row register
  reuse to widths 5–7 (`50efa89`). Two-slot verification cycle times
  fell 1.71%, 2.80% and 2.58%, respectively. Solo throughput was flat.
* [391–394: routed down](phase17-391.md). Keep Q5_K/Q6_K register
  streaming (`9865c19`). The native essay gained 2.64%, and grouped
  verification cycle times fell 2.21–5.87%.
* [395–398: dense decode](phase17-395.md). Keep two-plane native Q8
  WMMA through eight rows (`0c8baf4`). Width eight saved 0.31 ms/cycle.
  Width 16 took the original path and measured 0.24% slower.
* [399–402: hyperconnections](phase17-399.md). Keep fixed-width Q8
  reductions, including two eight-row tiles at width 16, and fused
  prefill for 48–64 rows. At 64 rows TTFT fell 1.12%.
* [403–406: target head](phase17-403.md). Keep dense verification by
  default. `GUNGNIR_EXPERIMENTAL_TARGET_SCREEN=compact` (`9dec5c5`)
  improved native essay decode by 0.33% against the opt-in mask (`1`).
  Both options leave exported logits and wide verification dense.
* [407–410: router and shared expert](phase17-407.md). Keep corrected
  router tests and narrow shared-down fusion (`459672f`). Essay decode
  gained 0.43%; 4K decode gained 0.40% while total latency rose 0.46%.
* [411–414: sparse attention](phase17-411.md). Keep prefill radix
  selection with fused emission (`7021279`): +0.18% at 8K and +0.36%
  at 32K across both benchmark orders.
* [415–418: dense prefill and GDN](phase17-415.md). Keep the 64-row
  KV tile for short prompts (`4b4cfde`) and early Q8 conversion for
  8,192-output projections (`29a5cfa`). Independent TTFT reductions were
  0.61% at 256 tokens and 0.23% at 8K. Keep the original GDN scan.
* [419–422: speculative execution](phase17-419.md). Keep baseline.
  None of the five implementations showed a repeatable throughput gain.

## Integration checks

At `99f9475` the combined routed down, Q8 WMMA, hyperconnection,
shared-down and sparse selection changes passed 42/42 CTests, six-slot
prefill and cancellation/reuse on both models, mixed sparse contexts,
four sparse rollbacks and wide MTP. Five frozen controls matched 716/716
greedy tokens with zero prompt-final top-k KL and maximum logit error.
All 21 width replays (seven widths, three repetitions of 96 cycles)
preserved verified row counts and per-cycle commit sequences. The
corrected FP32 reports matched byte for byte. The existing 438 of 2,112
predictions over 0.001 nats remain unresolved.

After integrating both dense prefill changes and compact screening,
`a825074` passed the same suite, including all three byte comparisons
and 21 width replays. The model suite used the default dense head.
See the target head report for separate compact-mode checks. The earlier
prefill-only run reached the wrapper time limit during reference replay;
the completed run used a 900-second limit.

Final build `fa9b864` passed all 42 CTests, 716/716 frozen tokens,
the batch and rollback suite and all three corrected FP32 comparisons.
The standard and two-slot replays matched the control commit sequences
in 30 runs of 96 cycles. The standard replay also matched verified row
counts. Below are means of two warm repetitions, excluding the first.
Widths 5–7 use the two-slot probe from GUNG-387; the other rows use
the standard Phase 16 replay. These separate qualification runs were
not interleaved or locked for benchmarking.

| Width | Slots | Committed / 96 cycles | Control ms/cycle | Phase 17 ms/cycle |
|---:|---:|---:|---:|---:|
| 1 | 1 | 96 | 17.775 | 17.796 |
| 2 | 1 | 163 | 22.014 | 21.355 |
| 3 | 1 | 193 | 25.414 | 24.431 |
| 4 | 1 | 202 | 28.617 | 27.268 |
| 5 | 2 | 349 | 31.370 | 29.626 |
| 6 | 2 | 379 | 33.234 | 30.972 |
| 7 | 2 | 394 | 36.492 | 33.774 |
| 8 | 4 | 645 | 37.224 | 35.144 |
| 12 | 4 | 756 | 45.680 | 43.084 |
| 16 | 4 | 841 | 53.494 | 49.785 |

At width eight, 645 commits from 768 verified rows yield 6.72 tokens
per cycle. At that yield the 200 tok/s target needs 33.59 ms/cycle.
Width 16 improved yield to 8.76 but required 49.79 ms. Keep the
four-stream width-eight cap. HTTP uses changing prompts and measures
overlap across four streams, so the native ratio is only diagnostic.

## HTTP results

Rates in tokens/s, median of three repetitions with the same client
and presets as the control. Solo and prefill used `a825074`; C4 used
`fa9b864`. The only subsequent production change selected a different
gate/up kernel at verification widths 5–7, outside solo depth three.
The [Loom 0.3.0 measurements](../11-13-verification/phase13.md#local-loom-repeat-gung-329)
are from earlier sessions on the same machine and model. The last
column is the increase required from Phase 17 to match Loom.

| Workload | Phase 16 | Phase 17 [range] | Change | Loom | Needed |
|---|---:|---:|---:|---:|---:|
| Short decode | 79.14 | 82.03 [81.34–82.05] | +3.65% | 98.00 | 19.47% |
| 2K decode | 82.035 | 85.16 [84.32–85.39] | +3.81% | 101.28 | 18.93% |
| 32K decode | 71.80 | 74.56 [73.35–74.58] | +3.84% | 92.11 | 23.54% |
| C4 overlap | 170.13 | 182.73 [179.88–185.79] | +7.41% | 218.77 | 19.72% |
| 1K prefill | 2,718.66 | 2,753.68 [2,724.69–2,755.03] | +1.29% | 3,262 | 18.46% |
| 2K prefill | 2,930.44 | 2,927.04 [2,914.70–2,940.61] | −0.12% | 3,125 | 6.76% |
| 8K prefill | 2,721.77 | 2,717.96 [2,702.47–2,791.46] | −0.14% | 3,463 | 27.41% |
| 16K prefill | 2,524.73 | 2,531.14 [2,530.15–2,533.34] | +0.25% | 3,397 | 34.21% |
| 32K prefill | 2,362.79 | 2,374.36 [2,371.31–2,378.35] | +0.49% | 3,080 | 29.72% |

All decode trials were valid. C4 used changing prompts, four streams
of 400 tokens each and a peak of eight verification rows. Its three
overlap rates exceeded the control range (167.76–170.33). The 32K
decode median includes warm repeats; Loom reused 1,024 prefix tokens
on its repeats. All Phase 17 rows had zero process major faults and
zero measured full memory pressure. The decode medians drew 84.99–85.06 W.
Short prefill sessions varied more (78.19 W at 1K, 102.02 W at 2K).

The three intermediate targets remain open. Short decode needs another
9.7% and C4 needs 9.4%. The HTTP 8K prompt includes 8,181 tokens after
formatting. Achieving 3,100 tok/s requires cutting median TTFT from
3.010 to 2.639 seconds. The 2K and 8K prefill declines were smaller
than the spread within each row. These runs show no clear 8K HTTP win.

## Interleaved confirmation

One quiet benchmark lock, Phase 16 A and final `fa9b864` B. Each leg
ran the native essay and 8,143-token document (one warmup, three timed
repetitions each), then changing-prompt HTTP C4 (two valid repetitions).
Rates in tok/s; change compares means of the two leg medians per build.

| Workload | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| Native essay | 78.922 | 82.029 | 82.017 | 78.987 | +3.89% |
| Native 8K prefill | 2,718.853 | 2,730.339 | 2,729.797 | 2,708.417 | +0.61% |
| HTTP C4 | 171.315 | 183.147 | 181.448 | 170.727 | +6.59% |

All four essay legs used 149 cycles and accepted 150 of 301 drafts.
Reported verification time fell from 23.46 to 22.51 ms/cycle across
894 timed cycles per build. This accounts for nearly the entire
decode improvement. Native prefill improved in both pairs; the separate
HTTP panel used a different prompt length and did not reproduce that gain.

The [forced-MTP Loom essay](../../audits/loom-audit-spec.md) took 146 cycles for
299 decoded tokens in 3,050 ms, or 20.89 ms/cycle. At 82.02 tok/s the
Phase 17 essay took about 24.47 ms/cycle. Matching the cycle count alone
at the same average cost would yield about 83.7 tok/s. The remaining
3.57 ms/cycle difference includes all decode work; the benchmark does
not attribute it to a particular kernel or establish matching logits.
