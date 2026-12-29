# Phase 21: Qwen4 performance parity with Loom 0.3.0

Baseline [Phase 20](phase20.md), production `824a833`, qualified at
`0a85101`. Original Q4_K_XL, FP16 KV, dense full-vocabulary target,
M4 depth three, 65,536 draft prefix, four predictors, 16 verification
rows. Use the original model and runtime defaults as the control.

## Performance objective and intermediate checkpoints

Target Loom throughput on each workload using the same hardware and
model. Earlier Loom rates are planning references in tok/s: HTTP
short/2K/32K **98.00 / 101.28 / 92.11**, changing-prompt HTTP C4
**218.77**, and 8K/32K prefill **3,463 / 3,080**. Use fresh matched
runs for qualification. The following checkpoints guide experiments;
reaching them alone leaves the parity objective open.

* Changing-prompt HTTP C4: 188.206 → 200 tok/s requires 5.90% less
  time per committed token at constant yield. That is about 2.0 ms
  on a 34 ms cycle. Measure yield and latency together in the HTTP
  workload before attributing the gap to kernels or scheduling.
* Native 8K: 8,143 tokens at 2,867.425 → 3,100 tok/s requires about
  213 ms less prefill time. Track conversion, packing and final stores
  in every comparison.
* Protect native solo (92.211 tok/s), HTTP short/2K/32K and the memory
  reserve. Keep compact screening separate.

The integrated 96-cycle synchronous replay gives these medians across
three repetitions. This correctness run includes the first repetition
and uses four fixed essay prompts; it is a sizing estimate for experiments.

| Rows | Commits | ms/cycle | tok/s | ms/cycle to tie width 8 at this yield |
|---:|---:|---:|---:|---:|
| 8 | 645 | 34.138 | 196.81 | 34.14 |
| 12 | 756 | 42.304 | 186.15 | 40.01 |
| 16 | 841 | 48.507 | 180.60 | 44.51 |

Keep width eight as the four-stream default. Widths 12 and 16 would
have to save 2.29 and 4.00 ms just to tie today's width eight at these
commit counts. Recompute this after any width-eight win. Different
widths advance through different token positions.

## Phase 21 Loom control (GUNG-469)

Repeated the [local Loom 0.3.0 panel](../11-13-verification/phase11.md#local-loom-control)
with the same two target GGUF shards, automatic drafter, greedy requests
and pinned `adfbbde8…` HTTP client. All three sessions passed the Paris
smoke check. Median power was 84.983–84.988 W and peak sampled VRAM
plus GTT was 29.233 GiB.

| HTTP workload | Median tok/s | Three timed runs, min–max |
|---|---:|---:|
| Short decode | 97.70 | 94.87–97.72 |
| 2K decode | 100.89 | 98.20–101.01 |
| 32K decode | 92.13 | 88.30–92.25 |
| Changing-prompt C4 | 220.08 | 218.01–223.51 |
| 8K prefill (8,192 tokens) | 3,461.47 | 3,454.87–3,465.51 |
| 32K prefill (33,420 tokens) | 3,081.76 | 3,080.28–3,083.10 |

For 32K decode, the first uncached request delivered 88.30 tok/s with
10.878 s TTFT. The repeats reused 1,024 of 33,400 prompt tokens each.
Compare the first request separately. Prefill uses prompt tokens divided
by time to first text, excluding the warmup. Templates differ by engine.

The Phase 20 HTTP control used the same client and documents, one
warmup and two timed nonce-prefixed requests per size. Gungnir counted
11 fewer prompt tokens in each case. No server major faults occurred.

| HTTP prefill | Prompt tokens | Timed tok/s | Median tok/s | Median power | Speedup needed |
|---|---:|---:|---:|---:|---:|
| 8K | 8,181 | 2,910 / 2,864 | 2,887.10 | 91.08 W | 19.9% |
| 32K | 33,409 | 2,482 / 2,491 | 2,486.45 | 85.02 W | 23.9% |

The 8K power sample exceeds Loom's session median. The sampling
windows differ, so these runs cannot establish equal-power efficiency.
At Gungnir's prompt lengths, matching Loom's rates would require about
0.47 s and 2.60 s less HTTP time to first text respectively. Keep these
budgets separate from single-output native measurements.

All twelve timed C4 streams reached 400 outputs. Across the **whole**
client session including warmups, Loom reported 9,583 decode tokens in
1,270 traversals (7.55 per traversal), 4,768 accepted inputs out of
9,543 proposals and 45.748 s model duration. These totals include joins,
tails and prefill work. They do not give steady-window verification
latency. At the live Gungnir sample's 6.553 commits per full cycle,
220.08 tok/s would require 29.78 ms per cycle at constant yield.

## Fresh measurements

Separate rocprofv3 kernel traces and `FETCH_SIZE` passes, on the same
gfx1151. All dispatch IDs and names matched across runs: 90,669 wide,
2,966 at 8K, 12,490 at 32K. Fetch figures use raw reported KiB × 1,024;
they are useful for comparing variants, not a count of physical DRAM
bytes. See [counter calibration](../17-18-decode/phase18.md#calibration-on-the-same-gpu-and-runtime).

### Verification

Run `gungnir-verify-width MODEL 2` with its three repetitions. Attach the
matching `FETCH_SIZE` database as `fetch_db` in the kernel trace database
and run [`scripts/qwen4_wide.sql`](../../../scripts/qwen4_wide.sql). For each
`embed_init_kernel<true>` at grid Y 8, 12 or 16, sum device durations
through the following `qwen4_q6k_wmma_kernel` inclusive. Six passes per
width, 240 gate/up and 240 down calls each. This isolates the target
from prompt processing, drafts, argmax and rollback. The short replay
samples only two positions per repetition. It does not estimate HTTP
latency or the distribution of routes over a long request.

| ms per target pass | 8 | 12 | 16 |
|---|---:|---:|---:|
| All target kernels in interval | 28.007 | 33.938 | 38.101 |
| Routed gate/up | 8.387 | 10.496 | 13.298 |
| Routed down | 3.916 | 5.125 | 6.331 |
| Dense wide WMMA | 7.176 | 8.087 | 7.705 |
| GDN recurrence | 1.834 | 2.094 | 2.246 |
| Q6_K head | 1.905 | 1.952 | 1.981 |
| Routed raw fetch MB/pass | 1,084 | 1,483 | 1,966 |

Routed kernels explain 7.326 of the 10.094 ms target increase from
eight to sixteen rows. At width eight, Q4_K and Q5_K gate/up cost
4.546 and 3.841 ms. The two staged kernels allocate 96/104 VGPRs,
16,896 bytes LDS and zero scratch. Q6_K and Q5_K down cost 2.326
and 1.589 ms. A 10% routed win at width eight would save 1.23 ms;
reaching 2 ms from routed work alone would require about 16%.

The four-slot draft already shares a head launch across slots. Between
the preceding non-draft stage-two argmax and the next target embedding,
generic `project_kernel<13, false, false>` occurs 10/20/30 times per
pass at 8/12/16, totaling 0.387/0.695/1.466 ms. The interval may include
catch-up from the preceding pass. The width-eight upper bound is small.

### Prefill

Run `gungnir-bench` with `--mode m4 --depth 3 --draft-vocab 65536
--max-tokens 1 --warmup 0 --reps 1` on `doc_8000.txt` / `doc_32000.txt`
at contexts 9,216 / 34,816. Sum all dispatch durations by symbol across
the single request. The packed projection row includes both packers
and only the packed-weight WMMA specialization. Rows are selected costs.

| Device ms | 8,143 tokens | 33,370 tokens |
|---|---:|---:|
| All dispatches | 2,728.2 | 13,010.9 |
| Routed `moe_bf16_regstream` | 569.4 | 2,426.3 |
| Packed dense projection and both packers | 542.3 | 2,257.8 |
| `hc_combine_norm_quant_kernel` | 290.8 | 1,256.7 |
| `scan_and_gate_v128_c16` + `conv_norm_parallel` | 255.3 | 1,075.3 |
| `qsa_shared_kv_prefill` | 208.7 | 1,953.3 |
| `qsa_score_blocks_kernel` | 31.2 | 610.4 |
| `qsa_select_topk_kernel` | 4.2 | 84.8 |
| Shared `gated_prefill<8, false, ...>` | 86.7 | 354.1 |
| `combine_bf16_vec_kernel` | 80.2 | 327.1 |

Two separate unprofiled 32K runs without warmup measured 2,530.62
and 2,556.94 tok/s (13.119 s mean TTFT), 24.646 GiB, no major faults
or storage reads. Establish a paired control for promotion. With 4.10×
the input, KV time grew 9.36× and score time 19.57×. KV plus scoring
account for 19.7% of the 32K trace and 8.8% at 8K. Saving 10% on
both would recover about 256 ms at 32K but only 24 ms at 8K.

## Individual experiment results

These comparisons use separate builds against Phase 20. The fixed
replays exclude HTTP admission and streaming. Do not sum their gains.

| Investigation | Decision |
|---|---|
| [Live routes](phase21-461.md) | Preserve grouping. Splitting consumers cost 3.06 ms; removing idle blocks saved only 0.082 ms before setup. |
| [Wide gate/up](phase21-462.md) | Keep adjacent register streaming for Q4_K and Q5_K at eight rows. Fixed replay 33.042 → 31.211 ms/cycle. |
| [Wide down](phase21-463.md) | Keep 32-row stripes in the combined build. Both replay orders saved ~0.05 ms; sparse synthetic cases regressed. |
| [Sparse KV](phase21-464.md) | Keep empty-row skips and delayed V staging. Four pairs improved 32K prefill by 0.36% overall. |
| [Sparse scoring](phase21-465.md) | Keep exact eight-lane reduction. 32K TTFT fell 312.3 ms. |
| [HC tiling](phase21-466.md) | Reject. Both 8K pairs regressed despite faster isolated kernels; TTFT rose 12.83 ms. |
| [Shared expert packing](phase21-467.md) | Keep paired Q8 packing in retired scratch. 8K TTFT fell 29.76 ms. Leave routed tile scheduling unchanged. |
| [Four-slot draft](phase21-468.md) | Keep fixed Q5_K projections and HC fusion. Width-eight replay 198.07 → 199.78 tok/s. |
| [Speculative scheduling](phase21-470.md) | Keep width eight. History and confidence policies lost throughput; independent commit reversed sign across pairs. |
| [Lossless layouts](phase21-471.md) | Keep native weights. Both tiled readers lost to native adjacent streaming at width eight. |
| [Prefill dataflow](phase21-472.md) | Keep compact tiled GDN and packed projection handoffs. 8K TTFT fell 102.5 ms. |

The first combined build (`8a8e4fc`) passed mixed-span continuation
with post-prefill speculation at 3,840 rows. The GDN beta/alpha path
uses the unpaired packer; only the shared gate/up pair interleaves rows.

## Integrated qualification — GUNG-469

Production `77879fc` against Phase 20. All 43 CTests passed. The five
frozen fixtures matched 300/128/128/128/32 greedy tokens (716/716),
zero prompt-final top-k KL and zero maximum logit error. Corrected
story, source and ledger FP32 reports were byte-identical to Phase 20.
This preserves the [existing accuracy limitations](phase20.md), including
438 of 2,112 positions above 0.001 nats against the corrected reference.
The independent CPU baseline still has known failures. No thresholds
or reference data changed.

The final build also passed the extended two-slot 3,840-row continuation
test and the separate 8K document oracle (300/300 tokens with zero
top-k KL and maximum error).

All 21 standard and nine mixed-width 96-cycle runs matched Phase 20's
verified row totals and per-cycle commit counts. Long and mixed MTP,
four sparse block rollbacks, stalled readers, cancellation, slot reuse,
and the Qwen3.6 dispatch and scheduler controls passed. The 96-cycle
**correctness** replay medians below include the first repetition and
are separate from paired benchmarks.

| Width | Commits | Phase 20 ms/cycle | Phase 21 ms/cycle | Phase 21 tok/s |
|---|---:|---:|---:|---:|
| 8 | 645 | 34.138 | 31.686 | 212.04 |
| 12 | 756 | 42.304 | 41.591 | 189.34 |
| 16 | 841 | 48.507 | 47.866 | 183.02 |

### Combined dispatch profile

Repeat the two-position [verification trace](#verification) with six
target passes per width. Device ms/pass, Phase 20 → Phase 21:

| Rows | Before target embedding¹ | Target | Routed gate/up | Routed down |
|---|---:|---:|---:|---:|
| 8 | 1.467 → 1.125 | 28.007 → 26.780 | 8.387 → 7.193 | 3.916 → 3.824 |
| 12 | 2.623 → 2.125 | 33.938 → 33.676 | 10.496 → 10.399 | 5.125 → 5.003 |
| 16 | 4.427 → 3.494 | 38.101 → 38.503 | 13.298 → 13.350 | 6.331 → 6.415 |

¹ From the preceding non-draft stage-two argmax, exclusive, including
catch-up and setup. Generic Q5_K projection calls in this interval fell
from 60/120/180 to zero across the six passes. Width-eight routed raw
fetch rose from 1,084 to 1,115 MB despite lower duration. The target
changes in routed dispatch apply only at width eight; the other widths
illustrate trace variation. Width-eight wide WMMA still takes 7.183 ms,
recurrence 1.840 ms and the dense head 1.907 ms.

### Paired production results

Unprofiled, same GPU, original weights. A = Phase 20, B = Phase 21.
Native legs use one warmup and three measured requests, reporting
leg medians. Use the 300-output printing-press essay and the 8,143-token
document with one output. C4 uses two measured changing-prompt windows
per leg with four streams, plus a reverse-order BAAB block. Report
arithmetic means of leg rates. All rates below are tok/s.

| Workload | A1 | B1 | B2 | A2 | Phase 20 → Phase 21 |
|---|---:|---:|---:|---:|---:|
| Solo | 92.208 | 92.174 | 92.223 | 92.139 | 92.174 → 92.199 (flat) |
| Native 8K | 2,873.26 | 3,037.85 | 3,038.23 | 2,865.38 | 2,869.32 → 3,038.04 (+5.88%) |
| HTTP C4 | 186.12 | 201.69 | 201.49 | 186.90 | 186.65 → 201.71 (+8.07%, both orders) |

Reverse C4: B3/A3/A4/B4 = 202.02/188.03/185.54/201.64. All 16 timed
windows were valid. Median sampled power per leg was 84.99–85.01 W.
All four pairs favored Phase 21 and every B leg cleared 200. The bundle
includes the 32-row down stripe; this comparison cannot isolate its
individual HTTP contribution. Matching Loom's 220.08 still requires
9.11% more throughput.

Solo retained 149 cycles and 150/301 accepted drafts throughout.
Reported allocations fell from 24.007 to 23.989 GiB on the essay and
24.025 to 24.008 GiB at 8K. Neither native workload incurred timed
major faults. Mean 8K TTFT fell 2,837.96 → 2,680.35 ms. Reaching
3,100 tok/s requires another 53.6 ms reduction at that length.

Native 32K (33,370 tokens, one output, one warmup and one timed
request per leg) delivered 2,515.58 / 2,712.90 / 2,717.35 / 2,518.32
tok/s in ABBA order. Mean 2,516.95 → 2,715.12 (+7.87%), TTFT
13,258.10 → 12,290.42 ms, allocation 24.646 → 24.629 GiB, no timed
major faults or storage reads.

### HTTP comparison and remaining gaps

Three timed repetitions per engine using the same client and target
shards. Medians in tok/s. Required gain is Loom / Gungnir − 1.

| HTTP workload | Gungnir [min–max] | Loom | Required gain |
|---|---:|---:|---:|
| Short decode | 92.10 [91.83–92.12] | 97.70 | 6.1% |
| 2K decode | 95.18 [92.42–95.19] | 100.89 | 6.0% |
| 32K decode | 82.72 [79.11–82.76] | 92.13 | 11.4% |
| Changing-prompt C4 | 203.39 [200.83–204.61] | 220.08 | 8.2% |
| 8K prefill | 3,003.94 [3,002.74–3,089.92] | 3,461.47 | 15.2% |
| 32K prefill | 2,689.26 [2,687.40–2,690.73] | 3,081.76 | 14.6% |

All twelve timed C4 streams completed 400 outputs. This standalone
panel is separate from the paired C4 mean above. Gungnir's 32K decode
first request delivered 79.11 tok/s with 12.327 s TTFT versus Loom's
88.30 with 10.878 s. Gungnir did not report cached counts. Loom reused
1,024 tokens on repeats. Templates, draft policies and streaming event
granularity differ. No server major faults in the Gungnir panel; median
sampled power was 85.00–85.08 W except 8K prefill at 87.42 W.

**Parity remains open.** Reprofile the integrated prefill path before
choosing the next change. At these prompt lengths, matching Loom still
requires roughly 360 ms less HTTP TTFT at 8K and 1.58 s less at 32K.
For C4, measure the remaining 7.18 ms of width-eight dense projections
and 11.02 ms of routed work on fresh live inputs. For solo, separate
long-context attention time from changes in speculative yield. No
accuracy ranking follows from this throughput panel.

## Original execution plan — GUNG-460

Start with the control captures below. Then develop the three priority
tracks independently; serialize GPU runs. Estimates are screening
targets, not forecasts. Do not add savings from overlapping changes.

### 1. Four-stream routed verification

* **GUNG-461 — measure live routes.** Record time and commits per cycle,
  per-slot proposal and acceptance counts, active rows, expert counts,
  consumers per expert and splits beyond four consumers. Use changing
  lighthouse prompts and steady overlap only. Compare with fixed prompts
  at equal widths. Distinguish expert weight rereads from wasted blocks
  in the `8 × rows` upper-bound grid and from host gaps. Use these
  captures to choose the dominant cases for the next two tests.
* **GUNG-462 — gate/up first.** In `qwen4_moe_gu_silu_quant_kernel`,
  compare direct register loads for singleton groups, staging just the
  active planes for small fanout, and adjacent Q5_K rows in the staged
  layout. If separate kernels are needed, include partition and dispatch
  costs. Check scalar and vector instruction counts, LDS stalls and
  register pressure per fanout. Aim for ≥0.8 ms off width eight before
  HTTP testing. [Narrow Q5_K](phase20-452.md) does not establish a
  wide win; keep Q4_K and Q5_K decisions independent.
* **GUNG-463 — down.** `stream_down` already reuses weights within a
  group of up to four slots. Count duplicate stripes across groups for
  the same expert. Only test paired groups if the measured duplicate
  bytes warrant the extra registers. Otherwise compare stripe length,
  sparse singleton mapping and precomputed slot offsets. Aim for
  0.3–0.4 ms. Check each expert output before rank-ordered combine.

### 2. Long-context sparse attention

* **GUNG-464 — KV consumer first.** `qsa_shared_kv_prefill` uses 512
  threads, 256 VGPRs and 49,920 bytes LDS, zero scratch. Raw fetch grew
  from 7.39 to 105.21 GB. Measure selected versus loaded columns and
  fully masked subtiles. Keep the original 16-query union and 32-column
  online softmax order. Compare staging V after K expires, splitting
  head ownership with smaller tiles, and bypassing empty work only
  where masks prove it contributes nothing. Check occupancy on compiled
  code; ≤32 KiB LDS is necessary but insufficient for two blocks per CU.
  Aim for 10% off this kernel (~195 ms at 32K). [Overlay alone and
  split Q](../17-18-decode/phase17-411.md) lost; four-query regrouping changed tokens.
* **GUNG-465 — scorer.** The 32K scorer uses 40 VGPRs, no LDS and
  5.21 GB raw fetch in 610 ms. Check VALU, shuffle and wait counters
  before assuming bandwidth limits. Compare a tile sharing converted
  pooled keys across multiple query waves, a causal grid that omits
  future blocks, and interleaved independent scores. Preserve the
  four-term nested FMAs, XOR order, ReLU, head sum and ascending tie
  order. Validate selected IDs, masks and tails, then seek ≥60 ms at
  32K. [WMMA scoring](../14-16-kernels/phase14-qualification.md) broke the frozen prefix.
  Leave the 85 ms selection stage alone initially.

### 3. 8K activation locality

* **GUNG-466 — HC producer and consumers.** One 4,096-row batch has
  128 MiB of FP32 residuals and 64 MiB of normalized BF16 activations.
  `q8_projection` and `gated_prefill` both consume the latter. Compare
  512/1,024-row producer–consumer tiles inside the full chunk, a packed
  normalization store matched to both readers, and inverse-RMS replay
  with identical BF16 rounding. Measure the entire chain. Expand weights
  once per original chunk; shrinking the engine chunk would disable
  [Phase 20 packing](phase20-457.md) below 3,840 rows. Keep GDN state
  boundaries intact. Screen for ≥30 ms at 8K.
* **GUNG-467 — routed prefill plus combine.** Count useful rows per
  128-row expert tile and measure gate/up and down separately. Compare
  64-row tails for sparse experts, grouping tiles by fill, and writing
  down results in the layout consumed by `combine_bf16_vec_kernel`.
  Measure the complete path including route construction, shared
  down and combine. Preserve BF16 expert outputs, rank order and FP32
  accumulation. A 10% win on routed plus combine would save ~65 ms.
  If tile waste is small, prioritize the 542 ms packed dense path:
  fuse activation packing into the producer and measure the extra
  indexing cost. Both packers together cost just 44.6 ms at 8K.

### 4. Architectural investigations — required in this phase

Start alongside the kernel experiments once the relevant inputs are
captured. Compare each design with the same control, then test interactions
with retained kernel changes before integrating.

* **GUNG-470 — speculative yield across slots.** Use GUNG-461 to separate
  cycle latency from useful tokens committed per cycle. Compare acceptance
  by depth, verified rows per commit, rollback cost and slot idle time
  against Loom where observable. At fixed yield, 188.206 → 218.77 tok/s
  requires about 14% less cycle time. Test allocating extra rows by
  measured marginal cost, batching compatible draft steps across slots,
  and overlapping independent work during catch-up. Compare with fixed
  width eight and the [failed recent-hit policy](../14-16-kernels/phase16-spec.md).
  Require exact target verification and slot isolation. Report changing-
  prompt C4, per-slot latency, fairness, cancellation and solo results.
* **GUNG-471 — lossless weight layouts.** Coordinate with GUNG-462/463.
  Compare separated Q8 scales and codes, interleaved K-quant headers and
  payloads, and adjacent expert rows tiled for wave32. Require byte-exact
  reconstruction of native blocks, identical arithmetic and exact operator
  outputs. Measure load time, peak conversion memory, resident bytes and
  dispatch costs across solo, wide and prefill consumers. Replace native
  storage only when all readers support the layout. Use the native path
  for unsupported shapes or insufficient memory; avoid retaining a second
  model copy. Enforce the GPU cap and reserve during conversion too.
* **GUNG-472 — prefill dataflow across stages.** Extend GUNG-464–467
  beyond individual kernels. Map buffer lifetimes and bytes read and
  written from HC through projections, GDN or attention, and MoE back
  to HC. Compare scheduling dependent stages by token tile, emitting
  packed activations directly to the next consumer, and reusing scratch
  after its last read. Preserve FP32 residuals, BF16 rounding points,
  attention order and GDN chunk boundaries. Measure full 8K and 32K
  TTFT, traffic and peak memory, including packing and synchronization.
  Test mixed spans, partial tiles and continuation at the 3,840-row
  packing threshold.

### Follow-up and integration

* **GUNG-468 — conditional.** Attribute the remaining generic draft calls
  to matrix shapes. Try fixed four-row Q5_K projections, joined QKV and
  gate/up, preserving independent slot histories. Revisit the 1.905 ms
  wide head only with a proof that discarded rows cannot win and measured
  fallback cost. [Previous wide load changes](../17-18-decode/phase18-428.md) recovered
  only ~20 µs at eight. Keep exported logits dense. Do not skip verification
  rows based on predicted rejection.
* **GUNG-469 — integration.** Use the gates below. Reprofile after the
  first retained changes. Even 10% off HC combine, routed plus combine,
  packed dense and sparse KV plus scoring would cover only ~172 of the
  required 213 ms at 8K. If still short, inspect GDN scan and convolution
  together, preserving C16 recurrence and existing short-tail dispatch.
  Include results or measured rejection reasons for GUNG-470–472.
  After paired Phase 20 comparisons, rerun both engines with matched
  prompts, token counts, cache state, concurrency and timing boundaries.
  Record versions, settings, power and run ranges. Report each workload's
  gap separately; flag unmatched cases and keep unresolved gaps open.
  Keep native and HTTP results separate. Throughput comparisons cannot
  establish accuracy parity without equivalent forced-ID Loom logits.

## Experiment rules

1. Capture real inputs in a diagnostic build. For MoE, use the
   [fixed-route replay](../17-18-decode/phase18-gate.md) with four independent prompts;
   also record expert IDs, masks and down inputs. For attention, capture
   union lengths and masks by layer and context bucket. Measure capture
   overhead separately. Never time the instrumented build as production.
2. Screen each approach against the current kernel, including any
   extra packing and dispatches. Check disassembly, allocated registers,
   scratch, LDS and counters. Use native wave32, at most 64 KiB LDS/CU,
   the 32 GiB GPU cap and 2 GiB reserve. Do not infer occupancy from
   LDS alone.
3. Require exact integer dots, ordered FP32 reductions, unchanged
   expert selection, FP32 residuals and BF16 rounding boundaries.
   Check finite outputs, operator comparisons, frozen greedy and logit
   fixtures, all three corrected FP32 reports and mixed-width rollback.
   Preserve the independent 0.001-nat threshold; existing failures are
   tracked separately. Include sparse cutoff, partial final tiles,
   multi-span prefill and continuation.
4. Run builds through `scripts/run_build.sh`, tests through
   `scripts/run_gpu.sh`, counters through `--profile` and unprofiled
   comparisons under `--bench`. Use paired ABBA on the affected workload;
   reverse order for noisy or conflicting results. Reject regressions.
   Qualify the combined branch against Phase 20 on the same model and
   hardware. Report observed gains separately from the sizing estimates.
