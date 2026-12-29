# Phase 22: Qwen4 throughput and kernel fusion (GUNG-473)

The [integrated results](#integrated-qualification-gung-485) compare
`68e875a` to [Phase 21](../19-21-projections/phase21.md) at `224b015`, production `77879fc`.
Keep the original Q4_K_XL, FP16 KV, exact Q6_K target, M4 depth three,
65,536 draft prefix and four predictors. Aim to match the same-device
Loom 0.3.0 panel per workload. At the start of Phase 22, native 8K
needed another 54 ms to reach 3,100 tok/s. The initial HTTP gaps were
roughly 360 ms at 8K, 1.58 s at 32K and 8.2% more C4 throughput.

## Baseline and fusion audit (GUNG-474)

Repeat the [single-output prefill](../19-21-projections/phase21.md#prefill) traces with
`rocprofv3` and separate `FETCH_SIZE` passes. All 4,530 and 18,836
dispatch IDs, names and three grid dimensions matched. Selected device sums in ms:

| Family | 8,143 tokens | 33,370 tokens |
|---|---:|---:|
| All kernels | 2,568.04 | 12,004.56 |
| Routed gate/up and down | 573.26 | 2,439.40 |
| Packed dense WMMA, plain output | 515.76 | 2,148.06 |
| HC residual combine and normalization | 289.80 | 1,253.93 |
| Sparse KV consumer | 207.05 | 1,864.46 |
| GDN scan and gate | 181.99 | 749.62 |
| Routed and shared output combine | 82.47 | 336.75 |
| GDN convolution and normalization | 53.34 | 220.33 |
| Activation packing | 18.66 | 73.14 |
| Sparse scoring | 14.73 | 278.21 |
| Attention KV preparation | 13.79 | 69.75 |
| HC down postprocessing | 2.53 | 12.13 |
| Sparse group union | 0.84 | 9.22 |

The 40-output printing-press trace has 19 cycles and 20/38 accepts.
Using `scripts/qwen4_solo.sql`, device ms/cycle: dense 6.156,
routed gate/up 4.341, routed down 2.535, HC 2.418, target head 1.819,
draft/catch-up 1.449, GDN 1.039. Use these to rank opportunities.
Profiled kernel durations exclude host gaps and cannot establish gains.

### Which boundaries are worth removing?

Run `scripts/qwen4_handoffs.sql` on the timing database with the counter
database attached as `fetch_db`. The script rejects mismatched captures.
It reports adjacent dispatches; a consumer can also be the next producer,
so rows overlap. Raw fetch counters undercount streaming reads on this
runtime and do not directly measure DRAM traffic.

* `run_ffn_prefill` writes a combined FP32 block, then
  `hc_combine_norm_quant_kernel` reads it for four residual streams.
  These 80/360 pairs take 227.04/958.34 ms at 8K/32K. This excludes
  the other HC calls following attention. The pinned Loom program's
  `flash_next_hc_combine_moe_mix` combines routed accumulation, residual
  update and inverse RMS before down projection.
  One 4,096-row block is 32 MiB. Test consuming the expert outputs once
  across the four streams. Recomputing eight routed contributions four
  times would erase much of the benefit. Preserve rank order, PLE and
  final-layer behavior.
* GDN input projection still writes QKV for a separate convolution.
  The pinned Loom tree (`da364845`, `kernel/gdn_fusion.loom`) provides
  a design precedent for publishing convolved output with boundary
  history handled separately. Gungnir must preserve FP32 semantics,
  span boundaries and C16 scan order. Large packed beta/alpha already
  writes separate planes; the fallback split costs just 0.042 ms at 32K.
* Loom's `qsa_attention.loom` conditionally joins Q projection with
  normalization and RoPE, and K/V projection with cache append. Check
  whether a full head fits the producing block without excessive LDS.
  Its larger-context score filtering has separate sample and filter
  launches. At 32K our selection costs 85.61 ms and reports 11.42 GB
  raw fetch. Preserve FP32 scoring, tie order and the existing union.
  Separately, 20/80 sparse KV calls immediately precede activation
  packing (5.36/19.39 ms for packing alone). Direct packed output must
  account for the full span stride when attention runs in chunks.
* In the Phase 21 width-eight trace, BF16 routing and shared gate/up
  run separately 40 times each (0.625 + 0.638 ms/pass). Test a single
  grid with independent arrival counters, as at widths two to four.
  Shared down and routed combine are also separate at eight rows.
  Measure both approaches against production before combining them.
* Wide HC postprocessing takes 0.140 ms across 81 calls. Fusing into
  up may repeat quantization per output tile. Vocabulary argmax stages
  take only 0.039 ms after a 1.907 ms projection. A larger win there
  requires reducing projection work or traffic. Retain full exported
  logits and prove that any skipped target cannot win.

### Joined width-eight router and shared gate/up

**Keep.** At eight rows use one 193-block grid: 129 BF16 router blocks
followed by 64 Q8 shared blocks. Both branches use their existing
independent arrival counters. No grid wait, extra allocation or change
to the narrow dispatch. The router test compares logits, top eight,
grouping, shared Q8 codes, scales and counter resets for both input sets.
`qwen4-kernels` passed, as did the 300-token frozen essay with zero
top-k KL and maximum logit error.

Isolate the change against `224b015`, using the same four prompts as
[GUNG-476](phase22-476.md), 48 cycles, one warmup and two timed runs
per leg. All counts and per-slot token IDs matched. No major faults
or storage reads. Warm ms/cycle:

| A1 | B1 | B2 | A2 |
|---:|---:|---:|---:|
| 30.8043 | 30.5878 | 30.5539 | 30.8210 |
| 30.9661 | 30.6743 | 30.6146 | 30.9349 |

Median 30.8780 → 30.6012 ms, 220.627 → 222.622 tok/s (+0.90%).
ROCm Clang 22 reports 72 VGPRs and no private scratch at width eight.
Measure combined changes independently on changing-prompt HTTP C4.

### Shared down and ordered combine at width eight

**Keep.** Run the shared down projection after routed down, then have
the projection's output lanes read the eight routed values in rank
order. Keep the original sum tree, sigmoid and final FMA. This removes
40 standalone combines and 5 MiB of FP32 stores and reloads per pass.

An initial scratch test miswired its reference and left the candidate
output poisoned. Discard that failure. With the corrected test, adding
the epilogue to Phase 21's four-plane WMMA reduced warm median ms/cycle
from 30.877 to 30.765. Repeat using [GUNG-476](phase22-476.md)'s
two-plane kernel against `0be7646` with the joined router. The two
warm repetitions in A1/B1/B2/A2 order:

| A1 | B1 | B2 | A2 |
|---:|---:|---:|---:|
| 30.2260 | 30.1072 | 30.0928 | 30.2596 |
| 30.2802 | 30.1558 | 30.1519 | 30.3152 |

Median 30.270 → 30.130 ms/cycle. Both M4 and Qwen4 kernel tests passed,
including an exact comparison against separate projection and combine.
The frozen essay matched 300/300 with zero top-k KL and maximum error.
All per-slot token IDs and counts matched, with no timed major faults
or storage reads.

## Matched Loom control

Repeat [Phase 21](../19-21-projections/phase21.md#phase-21-loom-control-gung-469) with Loom
0.3.0, `da364845`, both original GGUF shards, automatic drafting and
the same pinned `adfbbde8…` client. All three sessions passed the Paris
smoke check. Median sampled power 84.975–84.992 W, peak sampled VRAM
plus GTT 29.233 GiB. The long panel initially declined to start while
the first session's memory was being released. Reran it separately
with the original admission guard.

| HTTP workload | Loom median tok/s | Timed range |
|---|---:|---:|
| Short decode | 98.20 | 96.37–98.24 |
| 2K decode | 101.50 | 99.15–101.53 |
| 32K decode | 92.09 | 87.57–92.12 |
| Changing-prompt C4 | 219.71 | 209.83–220.18 |
| 8K prefill | 3,468.45 | 3,451.42–3,470.67 |
| 32K prefill | 3,082.51 | 3,082.49–3,082.73 |

The first 33,400-token decode had no cached prefix, 10.872 s TTFT and
87.57 tok/s. Both repeats reused 1,024 tokens. C4 whole-session deltas
including warmup and tails: 9,583 decode tokens over 1,328 traversals
(7.22 per traversal), 4,559 accepted inputs from 9,503 proposals.
These counters cover a different interval from the four-way steady window.

## Parallel investigations

| Ticket | Experiment | Primary measurement |
|---|---|---|
| [GUNG-475](phase22-475.md) | Narrow Q8 integer dot reuse and output handoffs | Solo decode |
| [GUNG-476](phase22-476.md) | Width-eight WMMA, alignment and shared activations | Fixed width eight and HTTP C4 |
| [GUNG-477](phase22-477.md) | Exact vocabulary selection and conservative screening | Solo, fallback and residency |
| [GUNG-478](phase22-478.md) | Sparse decode scoring, selection and KV reuse | Cycle latency and yield by context |
| [GUNG-479](phase22-479.md) | Dense prefill WMMA tiles and projection epilogues | Native 8K |
| [GUNG-480](phase22-480.md) | Routed prefill projections and ordered accumulation | Native 8K |
| [GUNG-481](phase22-481.md) | Sparse prefill KV sharing and score handoffs | Native 32K |
| [GUNG-482](phase22-482.md) | Predictor input, draft coverage and copy opportunities | Commits and time per cycle |
| [GUNG-483](phase22-483.md) | Selective weight metadata expansion | Conversion, memory and decode |
| [GUNG-484](phase22-484.md) | Expert combine into HC residual and normalization | Full 8K chain |
| GUNG-485 | Combined qualification | Paired native and HTTP panel |

Check exact operator outputs, finite values, compiled occupancy, LDS
and scratch before engine promotion. Use a 32 GiB cap with 2 GiB reserve.
Keep the existing numerical gates, fixtures and FP32 reports. Run GPU
work under the shared lock, with isolated unprofiled ABBA comparisons
after correctness. Reject regressions even if dispatch count falls.
Compare the combined build with `224b015` and report unresolved gaps.

## Integrated qualification (GUNG-485)

Production `68e875a` on `phase22-qwen4`, compared with `224b015`.
The original Q6_K target is always authoritative. Eligible single-slot
greedy verification now screens with conservative bounds and scores
every survivor with Q6_K. Full logits and wide verification stay dense.
This costs 0.209 GiB when there is space; a synthetic all-survivor
case took 1.188 ms longer at width three. Set
`GUNGNIR_EXPERIMENTAL_TARGET_SCREEN=0` for the dense control.
The 24-token prompt-copy rule only changes proposed tokens. The draft
prefix stays at 65,536. There is no change to the HTTP client, target
weights, KV precision or power configuration.

### Correctness

* 43/43 CTests. Frozen essay, code, reasoning, JSON and long document
  matched 300/128/128/128/32 greedy IDs; a separate 8K document matched
  300/300. All six prompt-final top-k KL and maximum error values were
  zero. This does not measure full-vocabulary KL at every generated step.
* All 21 standard and nine mixed-width 96-cycle replays matched Phase 21
  verified rows and commit counts. Width 8/12/16: 645/756/841 commits
  at median 30.958/41.513/47.754 ms per cycle. These synchronous replay
  rates include warmup and are separate from HTTP results.
* Long and wide MTP, four sparse pooled rollbacks, mixed-span continuation,
  invalid-batch retry, stalled readers, cancellation, slot reuse and the
  Qwen3.6 controls passed. `gungnir-batch-test MODEL --mtp --prefill-bounds
  --long` compared two concurrent 1,920-row spans at the packing threshold
  with serial chunks and checked post-prefill speculation.
* Corrected FP32 story/source/ledger reports matched Phase 21 byte for byte:
  690/704, 700/704 and 700/704 forced matches. **438/2,112** positions
  still exceed 0.001 nats. The independent CPU discrepancies from
  [Phase 21](../19-21-projections/phase21.md) remain unresolved. No accuracy ranking against
  Loom is possible without matching forced-ID logits.

### Combined dispatch profile

Repeat the baseline traces with separate `FETCH_SIZE` replays. Timing
and counter captures matched by dispatch ID, name and grid for 13,997
solo, 4,425 8K and 18,373 32K launches. Use the unprofiled results
below for end-to-end comparisons.

* Solo: 19 cycles with 20/38 accepts. Target head 1.819 → 1.163 ms
  per cycle, including one dense step and 18 screened steps. At width
  three the filter and exact gather reported 111.33 and 8.45 MB raw
  fetch per call. Dense projections plus GDN 7.196 → 7.084 ms; count
  the fused convolution only once. Routed gate/up and down still take
  4.400 and 2.536 ms.
* Six passes per width. Width-eight target 26.780 → 25.753 ms,
  including 7.088 gate/up, 3.806 down, 6.809 wide WMMA (now including
  shared combine), 1.652 recurrence and 1.906 head. Widths 12 and 16
  took 33.643 and 38.366 ms.
* 8K: 76 fused routed HC calls took 189.84 ms and four fallback pairs
  took 9.32 ms, versus 227.04 ms originally. At 32K, 304 fused calls
  and 56 fallback pairs took 841.63 ms versus 958.34 ms. The narrow
  BF16 router and indexer consumed 52.54 and 16.23 ms at 8K.
* 32K: sparse scoring plus selection 363.82 → 339.21 ms. Shared KV
  still takes 1,838 ms, down from 1,864 ms. Even eliminating the entire
  score and selection cost would leave most of the HTTP prefill gap.

### Paired native results

Unprofiled ABBA with one warmup per process. A = Phase 21, B = Phase 22.
Use leg medians of three requests for solo and 8K and one timed request
per leg at 32K. Rates in tok/s; compare arithmetic means of leg medians.

| Workload | A1 | B1 | B2 | A2 | A → B | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Solo, 300 outputs | 92.186 | 95.321 | 95.337 | 92.203 | 92.195 → 95.329 | 3.40% |
| 8,143 tokens | 3,038.942 | 3,099.864 | 3,098.198 | 3,034.436 | 3,036.689 → 3,099.031 | 2.05% |
| 33,370 tokens | 2,717.912 | 2,792.761 | 2,792.443 | 2,716.380 | 2,717.146 → 2,792.602 | 2.78% |

Solo retained 149 cycles and 150/301 accepts. Mean prefill TTFT fell
53.94 ms at 8K and 331.84 ms at 32K. Native 8K missed 3,100 tok/s by
0.97 tok/s (0.82 ms), within the observed variation. Allocations for
solo, 8K and 32K rose from 23.989/24.008/24.629 to 24.198/24.217/24.838 GiB.
These engine allocations and the Loom telemetry samples measure different
things.

### Paired changing-prompt HTTP C4

Two measured four-stream windows per leg, all 16 valid. Same client
and server settings, switching only the build. Leg rates in tok/s:

| Order | First | Second | Third | Fourth |
|---|---:|---:|---:|---:|
| ABBA | 200.084 | 206.309 | 205.524 | 201.317 |
| BAAB | 205.908 | 202.730 | 200.932 | 204.967 |

Mean **201.266 → 205.677 (+2.19%)**, all four adjacent pairs improved.
Median power per leg was 84.997–85.016 W. The separate three-window
HTTP panel below includes two slower windows; use that panel for the
matched Loom comparison and the paired block for change attribution.

### HTTP comparison

Three timed requests or windows per workload, after warmup. At 2K each
repetition reports the median of four requests. Required gain is
`Loom / Gungnir - 1`, computed before rounding. All rates in tok/s.

| Workload | Gungnir median | Gungnir range | Loom median | Required gain |
|---|---:|---:|---:|---:|
| Short | 95.27 | 95.08–95.30 | 98.20 | 3.08% |
| 2K | 100.38 | 96.26–100.38 | 101.50 | 1.12% |
| 32K | 87.01 | 79.69–87.05 | 92.09 | 5.84% |
| C4 | 201.07 | 200.99–207.63 | 219.71 | 9.27% |
| 8K prefill | 3,081.68 | 3,045.51–3,171.81 | 3,468.45 | 12.55% |
| 32K prefill | 2,759.44 | 2,756.47–2,763.28 | 3,082.51 | 11.71% |

**Loom leads all six medians.** At Gungnir's 8,181 and 33,409 prompt
tokens, matching prefill rates requires about 296 ms and 1.27 s less
TTFT respectively. Gungnir sampled 88.00 W at 8K and 84.88–85.19 W
elsewhere. No server major faults were reported. First 32K decode:
79.69 tok/s, 11.954 s TTFT, versus Loom's 87.57 and 10.872 s. Gungnir
reported no cache count. The templates differ by 11 prompt tokens and
Loom's automatic draft policy can choose different proposals.
