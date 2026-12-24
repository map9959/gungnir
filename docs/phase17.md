# Phase 17: Qwen4 throughput experiments (GUNG-386)

Start at [Phase 16](phase16.md) `eac7ac4` on `gfx1151`. Use original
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
* Start with the [component traces](phase15-audit.md) and Phase 16 results.
  Use focused `rocprofv3` captures through `scripts/run_gpu.sh --profile`
  to compare waves, instructions, waits, LDS and register pressure where
  available. Distinguish logical traffic from measured memory bandwidth.
* Require operator checks, frozen greedy/KL checks and affected rollback
  paths before paired `--bench` ABBA. Preserve integer target arithmetic and
  FP32 residuals. Keep screening opt-in. Apply [per-workload quality
  gates](phase13-quality.md) before considering arithmetic changes.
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
