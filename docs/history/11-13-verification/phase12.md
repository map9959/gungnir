# Phase 12: reducing target verification and prefill time

Baseline: [Phase 11](phase11.md), `050f239`, original Qwen4-35B-A3B-UD-Q4_K_XL,
FP16 KV, full target vocabulary.

## Integrated qualification (GUNG-318)

**Warm native throughput improved 0.92% on essay decode and 2.94% on
8K prefill.** The CPU accuracy gate still fails. The HTTP panel also
exposed long stalls, including a timeout on the original 2K workload.

Release build `fae8f02`, gfx1151, ROCm Clang 22, nominal 100 W profile,
32 GiB limit and 2 GiB reserve. Checked the four changed production files
and unchanged scheduler against the tested sources by SHA-256.
Follow the [Phase 11 protocol](phase11.md#integrated-qualification).
For native ABBA use one warm-up and three timed calls per leg, original
weights, MTP depth three, 65,536 draft rows, FP16 KV and `--memory-stats`.
Run the 300-token essay and then one output on the 8,143-token document
at context 9,216 on each leg. Pool six timed observations per build.

| Native tok/s | Phase 11 median (range) | Phase 12 median (range) |
|---|---:|---:|
| Essay | 68.78 (67.68–68.85) | 69.41 (69.27–69.44) |
| 8K prefill | 2,361 (2,251–2,368) | 2,430 (2,382–2,433) |

Excluding all runs with major faults or storage reads leaves four
control essays (68.79 median), five control documents (2,362) and
every candidate run. The separate native essay comparison reached
53.95 tok/s AR, 69.39 MTP, 68.14 hybrid and 70.19 MTP with Q8 KV.
Those modes allocated 23.83, 23.85, 24.42 and 23.76 GiB respectively.

### Correctness

36/36 CTests passed. All 29 frozen comparisons matched 4,188/4,188
greedy tokens, with zero prompt top-64 KL and maximum logit difference.
The checks included Qwen3.6, original and MQ4 layouts, draft vocabulary
sizes and hybrid verification. Nine sparse pooled rollbacks passed
across original/MQ4 and FP16/Q8 KV. Matched-schedule isolation passed;
Qwen3.6 depth-three transition KL was 0.00013409 with a greedy match.
The different-boundary diagnostics remain Qwen4 A 0/9 and Qwen3.6 B 4/5.

The independent CPU reference still exceeds **0.001** on all three
texts. These results match [Phase 11](phase11-parity.md).

| Input | Max full KL | Steps above limit | Forced matches | Free greedy prefix |
|---|---:|---:|---:|---:|
| Prose | 0.165742 | 51/64 | 60/64 | 34/64 |
| Code | 0.017095 | 20/64 | 64/64 | 64/64 |
| Long | 0.002388 | 1/4 | 4/4 | 4/4 |

### Concurrency

Both models passed the four-slot MTP `--scheduler` stalled-reader,
cancellation and slot-reuse tests. All 344 timed burst and sustained
requests completed. Aggregate tok/s
for 1/2/4/8/16 clients and three turns with 16 clients:

| Model | 1 | 2 | 4 | 8 | 16 | Sustained |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | 53.75 | 79.60 | 126.26 | 168.64 | 226.49 | 229.22 |
| Qwen3.6 | 80.93 | 93.30 | 142.80 | 181.70 | 235.09 | 234.90 |

### HTTP measurements

The first original-weight 2K panel timed out after 40 tokens on its
second stream. The first 32K decode took 145.56 s to first token, then
15.24 and 15.39 s on repeats. Across that session the server incurred
77,691 major faults and 10,900 MiB of reads; host full memory pressure
increased 41.65 s. Median power was 34 W for that session versus 85 W
on C4 and the 16K/32K prefill panels. At 8K the three timed prefill
rates were 1,953, 2,036 and 2,424 tok/s with 5,289 MiB read across the
session. These measurements include paging and request variation.

First panel medians in tok/s. Use the median of three per-pass rates,
with four samples per 2K decode pass. MQ4 changes target weights;
hybrid uses the separate DFlash2 draft and original target. The client
SHA-256 was `adfbbde837823c066cfbdcacb0777cbc49d191568de405803290e83eb4dfc412`.

| Workload | Original | MQ4 | Hybrid | Local Loom |
|---|---:|---:|---:|---:|
| Short decode | 65.45 | 74.63 | 68.29 | 98.11 |
| 2K decode | timeout | 78.50 | 69.51 | 101.42 |
| 32K decode | 69.76 | 65.74 | 69.57 | 92.35 |
| Four streams | 124.34 | 143.42 | — | 217.68 |
| 1K prefill | 2,227 | 1,933 | — | 3,287 |
| 2K prefill | 2,584 | 2,032 | — | 3,127 |
| 8K prefill | 2,036 | 1,995 | — | 3,453 |
| 16K prefill | 2,291 | 1,909 | — | 3,379 |
| 32K prefill | 2,162 | 1,824 | — | 3,075 |

MQ4 first 32K decode took 168.68 s (15,280 MiB read and 81,541
major faults across the session). Hybrid took 28.17 s (9,863 MiB,
84,994 faults). Different residency and memory pressure prevent
attributing the first-use difference to the draft method.

Repeat the affected original-weight rows in new processes. A is Phase 11
and B is Phase 12. Each cell is the median of three rates in tok/s.
At 32K only one pair was run. Keep the first panel above separate.

| HTTP repeat | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 2K decode | 58.39 | 60.84 | 68.25 | 65.90 |
| 8K prefill | 2,366 | 2,430 | 2,443 | 2,307 |
| Four streams | 126.50 | 126.94 | 128.34 | 128.30 |
| Short decode | 68.66 | 69.38 | 69.35 | 67.54 |
| 32K decode | 69.24 | 68.57 | — | — |

All 48 repeat 2K requests finished. Maximum TTFT by leg was
70.76/29.73/4.83/10.81 s. First 32K TTFT was 163.09 s on A1 and
80.02 s on B1. The 8K trial legs read 0.09 and 1.74 GB versus 3.19
and 4.00 GB on the controls. The native results provide a cleaner
estimate of compute gains. Four-stream rates overlapped; the first
panel's decrease from the prior 130 tok/s was not reproduced as a
consistent regression in the paired comparison.

**Outcome:** none of the four throughput milestones was met. First-use
latency and independent CPU accuracy also remain open. Prioritize
reducing routed verification time and investigating storage stalls
before increasing draft depth. Preserve the matched-schedule checks
and the independent 0.001 threshold.

### Combined profile

The timed essay still used 151 verifications, with the same width
histogram as the original profile. Median target GPU time fell from
26.60 to 26.49 ms. HC fell from 3.42 to 3.12 ms while routed
projections rose from 9.59 to 9.76 ms. The profiled generation incurred
64 major faults and 203 MB of reads. Use native ABBA for throughput.

The first combined 8K profile recorded reads in all three timed runs.
Repeat with two warm-ups. All three timed calls then had zero major
faults and zero storage reads. Summed GPU times were 3,306/3,489/3,304
ms; GDN accounted for 268/466/268 ms. The slow call coincided with
40 ms of system full memory pressure. Compare the median-total call
with the [initial profile](#real-8k-prefill) using identical categories.

| 8K GPU ms | Phase 11 | Phase 12 | Screening goal |
|---|---:|---:|---:|
| Routed | 930 | 909 | 800 |
| HC | 619 | 626 | 520 |
| Attention and selection | 383 | 349 | 300 |
| GDN | 299 | 268 | 230 |
| Dense Q8 | 797 | 805 | — |
| Remaining | 349 | 349 | — |
| **Total** | **3,377** | **3,306** | — |

Routed projections remain the largest individual category. The retained
HC change targets narrow decode; wide prefill HC remains expensive.

## Kernel decisions

The combined build is `fae8f02`. Four changes survived isolated tests.
The small gains below are individual comparisons with Phase 11; use
the integrated measurements for total improvement.

| Experiment | Decision and evidence |
|---|---|
| [Verification controls](phase12-controls.md) | Keep the manual width benchmark. All 2,119,680 captured IDs replayed exactly. The clean C4 profile confirmed 43.80 ms of GPU work at eight rows. |
| [Routed verification](phase12-expert.md) | Revert split gate/up waves. Essay and C4 slowed by 1.86% and 1.91%. |
| [Hyperconnections](phase12-hc.md) | Keep narrow normalization replay and grouped reduction. HC took 3.11 ms versus 3.42; all four prompts favored the trial in both rounds. |
| [Wide Q8](phase12-wide.md) | Revert. Large 16-row projections took 423 µs versus 135. |
| [Routed prefill](phase12-moe.md) | Keep disjoint weight loads. 8K gained 0.80% and 0.89% in opposite timing orders. |
| [Sparse attention](phase12-qsa.md) | Keep query reuse, paired V staging and metadata prefetch. 32K gained 3.33%; the longer 2K repeat lost 0.20%. |
| [GDN](phase12-gdn.md) | Keep ordered decay products and register-based solve. 8K TTFT fell 25.64 ms, with no overlap across six runs per build. |
| [PLE residency](phase12-ple.md) | Revert both caches. The device trial improved the first-use median but missed the 30 s goal and worsened the slowest repeat. |
| [Scheduling](phase12-schedule.md) | Revert both wider policies. Keep four predictors, 16 available rows and 12 snapshots. |
| [Exact head](phase12-head.md) | Revert. Faster isolated projection did not consistently improve C4. Retain full target verification. |

## Same-hardware Loom repeat (GUNG-318)

Use the [Phase 11 presets](phase11.md#local-loom-control), installed
Loom 0.3.0 and the same client (`adfbbde8…`). All three sessions passed
the smoke request. Session median device power was 84.99–85.00 W;
peak sampled VRAM plus GTT was 29.38 GiB. The 32K decode requests had
33,400 prompt tokens and 128 outputs each. The first reused zero tokens
and reached 86.21 tok/s with 10.89 s TTFT; the next two reused 1,024
each and reached 92.47 and 92.35 tok/s. Four-stream timed rates were
217.68, 218.84 and 215.10 tok/s; all twelve completions reached 400.
Template, cache and draft policy differences remain relevant.

| Local Loom | Short | 1K | 2K | 8K | 16K | 32K | Four streams |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decode tok/s | 98.11 | — | 101.42 | — | — | 92.35 | 217.68 |
| Prefill tok/s | — | 3,287 | 3,127 | 3,453 | 3,379 | 3,075 | — |

## Initial priorities

**Start with routed experts and hyperconnections.** In the MTP essay
comparison Loom verified just five fewer groups, but its median target
GPU time was 6.93 ms lower per group. At four streams, Loom's main
verification path ran a wider cohort in less GPU time. The largest
8K prefill difference was also in routed projections.

## Execution plan (GUNG-307)

Proposed milestones: warm essay **78 tok/s**, C4 **155 tok/s**, HTTP
8K/32K prefill **2,700/2,350 tok/s**. At 151 passes, 78 tok/s requires
about 25.4 ms per full cycle versus 28.8 ms today. With unchanged draft
cost, verification has to save about 3.4 ms per pass. The 8K target
requires roughly 450 ms less prompt work. These are intermediate goals.

1. **GUNG-308: establish matched controls.** Repeat Gungnir C4 with
   clean trace finalization. Replay captured route IDs and live rows at
   widths 1/2/3/4/8/12/16. Measure the number of distinct experts,
   shared FFN and router cost, committed tokens/ms and fault-free paired
   timings. Preserve real text as the final test.
2. **First kernel experiments:** GUNG-309 and 310. In parallel investigate
   memory residency (315) using separate benchmark sessions. Reprofile
   the combined winners before scheduling work.
3. **Second kernel experiments:** GUNG-311 through 314. Reorder these if
   the matched traces change their expected gains. Test one hypothesis
   per branch; limit concurrent GPU work to one serialized experiment.
4. **Conditional experiments:** GUNG-316 after measuring cheaper verification;
   GUNG-317 after the wide Q8 and exact head controls. Drop a route if its
   measured maximum savings cannot justify the implementation.
5. **GUNG-318: integrated qualification** against `050f239` and local Loom.

| Ticket | First experiment | Screening target |
|---|---|---|
| 309 | Use compact per-expert work lists for wide batches and inline duplicate detection for narrow ones. Test two-wave gate/up and pipelined down loads. | Routed ≤8 ms MTP and ≤18 ms at width eight |
| 310 | Fuse HC residual, normalization and projection work to avoid writing and rereading intermediates. Preserve four-stream ordering and draft taps. | HC ≤2.8 ms MTP and ≤520 ms at 8K |
| 311 | Load contiguous Q8 weights once per wave for 5–16 rows, sharing scale work. Measure shared FFN and routing separately. | Dense ≤8.5 ms at width eight |
| 312 | Stream routed prefill weights in half-wave fragments, skip inactive rows and publish hidden values directly. | Routed ≤800 ms at 8K |
| 313 | Test packed four-query sparse unions and earlier V loads during softmax; isolate index and selection cost. | Attention ≤300 ms at 8K; no long-context regression |
| 314 | Replay GDN at matched states, try aligned 32-token scans and retain short tails. Check chunk boundaries and CPU arithmetic. | GDN ≤230 ms at 8K |
| 315 | Compare equal-budget host and GPU PLE caches with coalesced misses, bounded spill and layer-zero overlap. | No observed first TTFT above 30 s on the unrelated 2K/32K panel; report worst case |
| 316 | Tune four-stream MTP widths using measured marginal costs. Defer batched DFlash2 unless structured prompts show a repeatable advantage. | 16 rows, 12 snapshots, ≥155 C4, no burst loss |
| 317 | Improve exact wide Q6_K reuse. Keep screening diagnostic unless every excluded score has a safe upper bound with exact fallback. | No missed target winners; full-vocabulary control |

The pinned package's `kernel/qwen4_moe_gate_0ulp.loom` and
`kernel/qwen4_moe_s4_0ulp.loom` describe F16 WMMA and different task
layouts for narrow and wide experts. Gungnir's decode arithmetic differs.
Test layout and scheduling independently of precision changes. Loom's
`ple_cache_layout.loom` specifies 131,072 eight-way sets with 72 bytes of
payload and an eight-byte tag per entry (80 MiB before spill and mappings).
Only publish completed fills. Test cancellation, replacement and stale
generation handling. Measure unrelated prompts as well as immediate
repeats; a cache cannot guarantee cold storage performance.

Use native C++/HIP, isolated branches, locked builds and GPU runs, nominal
100 W, 32 GiB cap with 2 GiB reserve. Check operator errors, finiteness,
frozen greedy and KL before ABBA. Prefer repeatable gains above 3%;
keep smaller ones only with strong evidence and low complexity. For
release repeat the [Phase 11 checks](phase11.md#integrated-qualification),
Qwen3.6, original/MQ4 and FP16/Q8 separately, MTP/hybrid, slot reuse,
cancellation, rollback and 1–16 clients. Report all independent CPU KL
failures against 0.001 and both chunk-boundary diagnostics, even if
internal references pass. Include power, TTFT, reads, pressure and faults.

## Target verification

Median summed GPU dispatch time per target pass (ms). Compare columns
within each workload. Family medians need not sum to the median total.

| Family | Gungnir MTP | Loom MTP | Loom auto | Gungnir C4 | Loom C4 |
|---|---:|---:|---:|---:|---:|
| Routed gate/up and down | 9.59 | 6.90 | 6.96 | 20.83 | 15.93 |
| Dense Q8 projections | 7.52 | 6.76 | 7.06 | 9.68 | 7.64 |
| Hyperconnections | 3.42 | 2.21 | 2.38 | 4.12 | 2.78 |
| GDN | 0.84 | 0.81 | 0.81 | 2.63 | 2.07 |
| Target head projection/screen | 1.80 | 0.80 | 0.86 | 3.24 | 1.93 |
| Remaining work | 3.43 | 1.98 | 2.07 | 3.27 | 2.64 |
| **Total** | **26.60** | **19.67** | **20.26** | **43.73** | **32.87** |
| Passes sampled | 151 | 146 | 139 | 232 | 200 |

Gungnir: `scripts/run_gpu.sh --profile` with `rocprofv3 --kernel-trace
--stats`, Phase 11 release binary, essay with depth 3, 65,536 draft
rows, one warm-up then 300 outputs. Count the target embedding through
the batched stage-two argmax inclusive. Widths 1/2/3/4 occurred
1/33/77/40 times. At widths 2/3/4, routed work took 7.11/9.57/11.86 ms
and total target time 23.51/26.54/29.56 ms. Gungnir's last timed C4
pass had 232 eight-row verifications out of 249; use these 232 for the
dominant path. The server wrapper timed out during profiler teardown.
The CSV contains all four completed client passes with 1,264,107
dispatches and a final copy. Treat C4 as diagnostic only.

Loom: pair the layer-zero prefix with its suffix in submission order.
Forced MTP has 146 pairs, 153 accepted of 287 proposals. Auto has 139
actual DFlash2 proposals and 139 target pairs. For C4 take only the
200 paired wide verifications from the timed pass after three warm-ups;
there were 200 multi-stream DFlash2 proposals. The trace showed an
ordinary Q6_K head on that path. The four-stream policy allows four
target rows per stream including the anchor, using the 16-row target
capacity. A dispatch's capacity does not prove every row was active.
In particular, Gungnir's 8-row path and Loom's 16-row-capacity path
are different amounts of work. Do not divide the two kernel times to
predict the speedup of a port.

Gungnir dense counts Q8 GEMV or wide WMMA; Loom dense counts `q8_dec*`.
Expert timing excludes routing and final combine. Remaining work includes
attention, shared experts, routing and differing commit boundaries.
Loom fuses some operations that Gungnir records separately. Profiler
overhead is significant: Gungnir essay decode fell to 35.26 tok/s,
including two expert dispatches over 50 ms. Use medians for attribution,
never the instrumented wall rates as release results. The comparable
[unprofiled C4 rates](phase11.md#release-http-results) are 130.00 and
216.56 tok/s.

## Real 8K prefill

| Approximate family | Gungnir ms | Loom ms | Difference ms |
|---|---:|---:|---:|
| Routed gate/up and down | 930 | 655 | 275 |
| Hyperconnections | 619 | 408 | 211 |
| Attention and selection | 383 | 183 | 200 |
| GDN excluding input projection | 299 | 115 | 184 |
| Dense Q8 including GDN input | 797 | 721 | 76 |
| Remaining work | 349 | 187 | 162 |
| **Summed GPU time** | **3,377** | **2,270** | **1,107** |

Gungnir: `doc_8000.txt`, 8,143 tokens, two chunks, context 9,216,
one output. A first diagnostic contained a single 1,010 ms HC dispatch.
Repeat with one warm-up and three timed generations. All had zero timed
major faults; TTFT 3,336/3,434/3,450 ms. Report the middle run, which
read zero bytes. Loom: 8,192 tokens including template and nonce, four
chunks, same base document. Count `gdn_fused_projection` in dense;
Gungnir HC includes packed projection and gated up, excluding the shared
expert. Treat differences as priorities for measurement. Chunk sizes,
arithmetic, template, and fusion boundaries differ. In particular, the
GDN split and QSA grouping require matched-input replay before assigning
the entire delta to implementation.

## Measuring Loom

Use the [pinned local package](../09-10-baselines/phase10-loom.md#inputs-and-storage), runtime
0.3.0, commit `e2c41a720363911c04606ce0f4417e2d55630352`. Reuse the
[Phase 11 presets](phase11.md#local-loom-control) under the exclusive GPU
and build locks. The ROCm profiler loaded but produced no kernel CSV for
Loom's native AMDGPU backend. Instead pass the following to `loom-serve`
in a separate diagnostic run:

```sh
--device_profiling_mode=dispatch-events \
--device_profiling_flush_interval_ms=10 \
--device_profiling_output=run.irpf
```

Stop the server gracefully. Read the [IRPF v2 records](https://github.com/ROCm/hrx-system/blob/e2c41a720363911c04606ce0f4417e2d55630352/runtime/src/iree/hal/utils/profile_file.h)
using the matching [HAL schema](https://github.com/ROCm/hrx-system/blob/e2c41a720363911c04606ce0f4417e2d55630352/runtime/src/iree/hal/profile_schema.h).
Join dispatch events to function names by executable ID and function
ordinal. Sort by device start tick, convert elapsed ticks at the device
record's 99.81 MHz and sum by family. Reject missing session ends, dropped
records and incomplete cycles. Without periodic flushing only the first
4,096 events survived. Use `/metrics` before and after each request to
cross-check traversals and draft counts. These are device timings;
neither achieved bandwidth nor occupancy follows from them.

The complete single-slot trace had 145,408 dispatches with no reported
drops. After a smoke request, run the 8K prefill panel (warm-up then one
timed request), then the short essay without the client's extra warm-up.
Use the second set of four 2,048-token chunks through prompt processing
for prefill. For decode, start at the essay's first proposal after the
40-token prefill and include all 139 cycles. Count layer zero and the
39-layer suffix together. Verify by counting 139 proposal groups,
139 layer-zero groups, 139 suffixes and 139 cache updates. The timed
prefill span was 2,282 ms; summed dispatches were 2,270 ms. The essay
decode span was 3,270 ms; summed dispatches were 3,125 ms. Use the
unprofiled Phase 11 medians for user-visible rates.

Additional clean IRPF traces: 384,633 events for forced MTP then off;
1,021,602 events at C4 with a 2 ms flush interval. SHA-256 fingerprints
of the local diagnostic artifacts (single, forced, C4):

```text
7550bdedc0770d0c17d82edbe140a928357a487e132c0a49ffc265775227c41d
ee45117c4666b3ed9cabedf395a51f00377f3c8e54c2a97765283564df8b3356
056c184c2cf5a1e67fc2e59a922af79c4906639c2191b55003cd5af4a45816ec
```

## What screening and drafting buy

Use an isolated program copy with shared weights. For A, use the
shipped verification-head policy. For B, have `head_screen_route` in
`prepare.loom` always return false, binding the ordinary target head.
This changes both the route and its prepared storage. Leave proposal
heads alone. Use 4,096 context, max output capacity 1,024, prefill 2,048,
one row, and the same 28.5 GiB pool with 64/16 MiB slabs. Restart for
each leg. Within a leg request `auto`, `mtp`, then `off`, each with one
warm-up and three timed, nonstreaming, greedy 300-token printing-press
essays. Report wall time including prompt work. No profiler attached.

| Drafter | A1 ms | B1 ms | B2 ms | A2 ms | Screening time saved | Decode passes | Accepted/proposed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Auto | 3,114 | 3,253 | 3,255 | 3,119 | 4.2% | 139 | 160/312 |
| MTP | 3,127 | 3,269 | 3,269 | 3,128 | 4.3% | 146 | 153/287 |
| Off | 4,815 | 5,192 | 5,178 | 4,812 | 7.2% | 299 | 0/0 |

Leg medians, savings relative to B using unrounded means. All 48 output
texts matched (`jq -r .choices[0].message.content` SHA-256 prefix
`4d98622306e2`). This does not establish general argmax equivalence.
Device power medians were 84.99–85.04 W, sampled system VRAM + GTT peaks
28.80 GiB for A and 29.63 GiB for B. The ordinary head is a cost control,
not a claim of identical arithmetic across engines.

The 299 decoded tokens equal accepted inputs plus traversals minus one
prefill. Against Gungnir's 151 passes on its own essay, Loom auto needs
12 fewer. At Gungnir's unchanged average cost this saves about 345 ms
of 4,345 ms. Loom's screening advantage in auto was about 138 ms.
Neither alone explains the roughly 1.3 s warm decode gap. On this
prompt forced MTP finished within 0.4% of auto under screening. Keep
these comparisons separate: templates differ by 11 tokens, continuations
can differ across engines, and verification widths affect pass cost.

### Does four-stream throughput depend on DFlash2?

Repeat the unprofiled C4 panel in ABBA order. Change only the preset's
`options.drafter` between `auto` and `mtp`, retaining the same installed
draft weights, four slots, 1,024 context, 256 prefill, depth cap seven
and 28 GiB pool. Each fresh server ran three warm-ups and three timed
passes. All 48 timed streams reached 400 tokens. Counters include warm-ups.

| Policy | Median steady tok/s | Accepted/proposed | Traversals |
|---|---:|---:|---:|
| Auto 1 | 212.77 | 4,623/9,609 | 1,323 |
| MTP 1 | 219.73 | 4,461/8,052 | 1,328 |
| MTP 2 | 217.58 | 4,485/7,990 | 1,328 |
| Auto 2 | 215.83 | 4,637/9,220 | 1,297 |

Mean leg medians were 214.30 auto and 218.66 MTP. Timed ranges overlap
and the client varies timestamps. The evidence establishes that Loom
can exceed 210 tok/s with MTP alone on this workload. It does not establish
that MTP always wins. Prioritize the existing four predictors. If a later
structured workload justifies DFlash2, separate trained proposal block
length from the prefix verified: an anchor plus three proposals per
stream fits the existing 16 target rows and 12 snapshots.
