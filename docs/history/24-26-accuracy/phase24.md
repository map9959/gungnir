# Phase 24: Qwen4 performance, residency and accuracy (GUNG-499)

**[Integrated results](#integrated-qualification-gung-501):** native
prefill improved 8.02% at 8K and 7.28% at 32K. Both HTTP prefill
medians reached Loom's rates on this panel. Default solo and C4
throughput were flat against Phase 23. Overall parity remains open.

Start from [Phase 23](../22-23-fusion/phase23.md) at `e003093`, production `8c12c2b`.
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

For the separate [document-only diagnostic](../22-23-fusion/phase23.md#effect-of-the-32k-prompt-on-decode),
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
| GUNG-500 | [Routed prefill GEMM](phase24-500.md) | 2,455 ms at 32K. Preserve expert locality and avoid duplicate descriptor scans. |
| GUNG-501 | Integration and qualification | Compare the combined build with `e003093`. |
| GUNG-502 | [HC residual and projections](phase24-502.md) | Deferred and routed passes together took 1,174 ms at 32K. Include both output layouts. |
| GUNG-503 | [Decode projections](phase24-503.md) | Width-eight gate/up and down took 10.72 ms per pass. Check actual route distributions. |
| GUNG-504 | [Solo speculation](phase24-504.md) | Measure commits and cost per cycle on held-out prompts. |
| GUNG-505 | [Loom residency and architecture](phase24-505.md) | At 32K the allocation difference comprises 1.80 GiB of parameters and 1.43 GiB of other storage. |
| GUNG-506 | Concurrent speculation and scheduling | Compare changing prompts, mixed tails, graph reuse and rollback. |
| GUNG-507 | [Sparse KV prefill](phase24-507.md) | 1,615 ms at 32K. Preserve masks, query order within reductions and causal boundaries. |
| GUNG-508 | [Packed dense WMMA](phase24-508.md) | 2,190 ms at 32K. Check generated load order and real chunk sizes. |
| GUNG-509 | [FP32 and CPU reference differences](phase24-509.md) | 438/2,112 corrected FP32 positions above 0.001 nats. Preserve fixtures and thresholds. |
| GUNG-510 | [Chunk and batch divergence](phase24-510.md) | Short continuations now match grouped prefill. Longer scans and Qwen3.6 M3 differences remain open. |
| GUNG-511 | [GDN convolution and scan](phase24-511.md) | 220 and 642 ms at 32K. Preserve history, state and C16 boundaries. |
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

* [GDN scan](phase24-511.md): transpose the state accumulator and
  compute V convolution in the scan. This saved 9.2% at 4,096 rows
  and 13.95 ms per 8K request (+0.55%). Replay matched both gates
  and both tested convolution widths, including state and history.
* [Solo drafting](phase24-504.md): opt in with `GUNGNIR_BUDGET_DRAFT=1`.
  The 32K essay took 63 instead of 66 cycles (+5.01% native throughput).
  All 1,152 qualification IDs matched. One earlier story lost 1.10%
  and multilingual results were mixed. Leave the default unchanged.
* [Routed prefill](phase24-500.md): parallel routing and Q4/Q5
  packing improved both 8K pairs (+0.39%, 9.79 ms saved). The
  maximum-size regression covers a final singleton at index 65,535
  with the larger chunk limit.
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
  This test used the original 4,096 + 4,047 split. With the larger
  chunk enabled in both builds, prefetch saved 23.37 ms (+0.97%).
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

Start with the [Phase 23 findings](../22-23-fusion/phase23.md#rejection-log). Record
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
* [Routed GEMM](phase24-500.md): the combined decoder failed exact
  replay twice. Keep Q6_K unchanged. Channel-first scheduling lost
  on both projections; fewer LDS stores in down scatter did not
  compensate for extra instructions.
* [Decode projections](phase24-503.md): twelve routed and five dense
  alternatives passed corrected operator checks. Two-step unrolling
  saved 8.6 µs across 30 GDN inputs, just 0.03% of a cycle and within
  round variation. Retest if the gain repeats without higher VGPR use.
* [Expanded weights](phase24-508.md#independent-cache-only-engine):
  caching 2,400 MiB during prefill added 5.21 ms at 8K but saved
  125.15 ms at 32K with 4,096-row chunks. The larger chunks leave
  too few conversions to amortize a scoped cache reliably. Revisit
  on longer prompts or with less storage.
* [GDN convolution](phase24-511.md): specializing away the V branch
  in Q/K normalization changed FP32 results. Keep the conditional
  arithmetic even though only Q/K heads launch on the compact path.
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

## Integrated qualification (GUNG-501)

Production `097ebdc`, compared with `e003093`. Original weights,
32 GiB cap and 2 GiB reserve. All 43 CTests passed.

* The six frozen oracles matched 1,016/1,016 greedy IDs: essay 300,
  code 128, reasoning 128, JSON 128, long 32 and 8K document 300.
  The separate Phase 23 document-only 32K oracle matched 128/128
  with both default and budgeted drafting. Prompt-final top-64 KL
  and maximum error were zero for every check.
* All 8,736 IDs and counts matched in the 21 standard replay records.
  Nine mixed-width records matched verified rows and commit counts.
  The 96-cycle replays at widths 8/12/16 committed 645/756/841 tokens
  with median times 30.232/41.463/47.618 ms per cycle. No major
  faults; 42.88 MiB read in repetition zero and none in later repeats.
* Invalid batch retry, cancellation, stalled readers, reuse, threshold
  transitions, sparse rollback, swapped histories, eight predictors,
  16 verification rows and two 1,920-row spans passed. Short prefill
  tails had zero continuation KL and maximum error. All four rain
  slots matched the 64-token solo continuation.
* Corrected story/source/ledger reports matched Phase 23 byte for
  byte: 690/704, 700/704 and 700/704 forced top-1 matches. The
  226/120/92 positions above 0.001 nats and independent CPU parity
  failures remain open. An accuracy ranking against Loom would
  require equivalent forced-ID logits.

### Paired production results

Unprofiled runs, A = Phase 23 and B = Phase 24. Each native process
ran one warmup then three timed requests for solo and 8K, one for 32K.
Leg medians and arithmetic means in tok/s. No timed major faults.

| Native workload | A1 | B1 | B2 | A2 | Mean A → B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Solo, 300 outputs | 96.027 | 96.099 | 96.037 | 96.038 | 96.033 → 96.068 | +0.04% |
| 8,143 tokens | 3,210.399 | 3,468.787 | 3,462.665 | 3,206.440 | 3,208.420 → 3,465.726 | +8.02% |
| 33,370 tokens | 2,925.663 | 3,135.277 | 3,141.057 | 2,924.548 | 2,925.106 → 3,138.167 | +7.28% |

Both pairs improved for each prefill length. Mean leg TTFT fell
188.43 ms at 8K and 774.53 ms at 32K. Both 32K legs cleared 3,100;
8K remains 34.27 tok/s below 3,500. Solo retained 149 cycles with
150/301 accepts in every leg. Engine allocation increased by 0.552
GiB for these context capacities, to 24.750/24.769/25.390 GiB for
solo/8K/32K respectively. See [memory admission](phase24-512.md#memory-admission).

Changing-prompt HTTP C4, two steady windows per leg, all 16 valid:

| Order | First | Second | Third | Fourth |
|---|---:|---:|---:|---:|
| ABBA | 213.598 | 210.927 | 214.172 | 215.057 |
| BAAB | 215.567 | 213.859 | 214.755 | 216.483 |

The two orders disagreed. Mean leg rates were **214.317 → 214.287
tok/s (−0.01%)**. No evidence of a change in default decode speed.

### Matched HTTP results

Gungnir vs Loom, medians in tok/s. Relative change uses Loom as
denominator. Compare default settings independently of the separate
draft policy experiment. Native checkpoints use different prompts.

| Workload | Gungnir | Loom | Relative change |
|---|---:|---:|---:|
| Short decode | 96.00 | 98.22 | −2.26% |
| 2K decode | 101.055 | 101.425 | −0.36% |
| 32K essay decode | 88.45 | 91.65 | −3.49% |
| Changing-prompt C4 | 212.34 | 215.90 | −1.65% |
| 8K prefill | 3,460.13 | 3,458.91 | +0.04% |
| 32K prefill | 3,104.40 | 3,091.87 | +0.41% |

The 8K ranges overlap. At 32K, Gungnir's three measured requests
ran at 3,105.17/3,104.40/3,103.69 tok/s. Treat the small differences
as prefill parity on this panel. Gungnir counted 8,181/33,409 prompt
tokens against Loom's 8,192/33,420. The same input text passes through
different server templates. C4 windows of 212.94/212.01/212.34
overlap Loom's wider range. Gungnir's first essay request reached
86.79 tok/s with 10.607 s TTFT; repeats reached 88.48 and 88.45.

Peak sampled device-wide VRAM plus GTT was 26.758 GiB for Gungnir
and 29.236 GiB for Loom, a 2.478 GiB difference. C4 peaks were
25.300 and 28.924 GiB. Gungnir median power was 89.31 W at 8K and
85.00–85.10 W elsewhere. No HTTP server major faults. Reads were
11.0/106.6/0.0 MiB for short/2K/32K decode, 128.8 MiB for C4 and
1.4/0.8 MiB for 8K/32K prefill.

With `GUNGNIR_BUDGET_DRAFT=1`, HTTP short/2K/32K medians were
93.35/100.76/92.24 tok/s. At 32K this gained 4.28% over default and
edged Loom by 0.64%, but the short and 2K medians fell. Keep opt-in.

### Loom control measurements

Same GPU, installed Loom 0.3.0, automatic drafting, original model
shards and pinned Phase 23 client. The three standard sessions sampled
84.97–84.99 W median, with peak device-wide VRAM plus GTT of 29.236
GiB overall and 28.924 GiB for C4. The C4 metrics delta includes
warmups: 9,583 decode tokens in 1,286 traversals, 4,693 accepted
inputs out of 9,427 proposed. Use the steady windows for throughput.

| Standard HTTP workload | Three measured rates (tok/s) | Median |
|---|---|---:|
| Short | 95.08, 98.22, 98.25 | 98.22 |
| 2K | 99.585, 101.540, 101.425 | 101.425 |
| 32K essay | 85.03, 91.67, 91.65 | 91.65 |
| C4 | 218.27, 215.90, 207.89 | 215.90 |
| 8K prefill | 3,458.91, 3,473.71, 3,408.72 | 3,458.91 |
| 32K prefill | 3,099.33, 3,091.75, 3,091.87 | 3,091.87 |

The first essay request had 33,400 prompt tokens, zero cached tokens
and 10.864 s TTFT. Repeats reused 1,024 tokens. Each 2K sample is a
median of four requests.

### Document-only 32K control

Use three fresh server processes so the [Phase 23 cache hits](../22-23-fusion/phase23.md#effect-of-the-32k-prompt-on-decode)
cannot invalidate repeat requests. The `32k-doc` client SHA-256 is
`132fc8293ed371e567bed15d460b6f2c99502f0d51f6c5bd0f828b21a5852b16`.
Loom reported 33,381 prompt tokens, zero cached tokens and 128
completion tokens in 52 events each time. Decode reached 112.12,
111.25 and 104.29 tok/s (median **111.25**). TTFT was 12.392,
10.958 and 11.020 s. This panel excludes the essay instruction.

Gungnir reported 33,370 prompt tokens, no cache count, 128 completion
tokens and 128 events each time. Rates were 107.72/108.19/108.13
tok/s (median **108.13**, 2.81% below Loom). TTFT was 10.590/10.556/
10.578 s. Gungnir returned first text sooner in all three samples.
The earlier native 109.51 tok/s observation does not establish a
decode lead on this document.

### Dispatch profiles

Separate `rocprofv3` traces and `FETCH_SIZE` replays. Compare kernel
durations in ms on the same documents, including the 602-row tail.
The packed dense family includes both the original packed WMMA and
the new register-prefetch kernel. GDN includes convolution, scan and
history update because V convolution moved into the scan. Durations
can overlap and do not substitute for the paired TTFT measurements.

| Family | Phase 23 8K | Phase 24 8K | Phase 23 32K | Phase 24 32K |
|---|---:|---:|---:|---:|
| Routed GEMMs | 581.26 | 529.51 | 2,455.11 | 2,221.27 |
| Packed dense | 526.92 | 513.22 | 2,189.95 | 2,103.71 |
| Sparse KV | 187.40 | 170.39 | 1,614.72 | 1,468.96 |
| Routed and deferred HC | 285.09 | 271.71 | 1,174.13 | 1,099.18 |
| GDN | 210.93 | 186.20 | 866.31 | 790.74 |
| Sparse selection | 18.48 | 18.21 | 340.26 | 337.38 |
| Q8 weight packing | 34.58 | 16.21 | 131.87 | 65.60 |
| Expert routing | 5.58 | 5.11 | 24.32 | 21.13 |

All 3,232 dispatches matched by ID, symbol and grid at 8K. At 32K
all 13,289 IDs and symbols matched, but dispatch 6,218 had one extra
128-thread block in the trace for `ple_cache_publish_kernel`. Its
grid depends on the number of cache misses. The strict handoff check
rejected this counter join. Use only trace durations at 32K; no
32K fetch estimate is reported.

The solo trace recorded 19 cycles at 19.528 ms of device work per
cycle. Dense projections took 6.114 ms, routed gate/up 3.942 ms and
down 2.339 ms. The width-eight target took 25.054 ms including a
1.427 ms head, versus 25.030/1.426 ms in Phase 23. Widths 12 and
16 took 33.638 and 38.480 ms. Most decode time remains in projections.
