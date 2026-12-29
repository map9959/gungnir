# Phase 23: Qwen4 throughput and rejected experiments (GUNG-486)

The [combined results](#integrated-qualification-gung-498) compare
`8c12c2b` with [Phase 22](phase22.md), `1102832`, production `68e875a`.
Keep native Q4_K_XL, FP16 KV, original Q6_K target arithmetic, M4
depth three and the 65,536 draft prefix as the control. Compare every
HTTP workload with Loom 0.3.0 on the same device and model.

## Work and measurement budgets

Phase 22 single-output kernel traces, summed device ms. The packed row
includes `dense_bf16_wmma_128x128<30, 0, true…>` only. The HC row counts
the fused FFN update only. Other projection and residual paths are
outside these rows.

| Family | 8,143 tokens | 33,370 tokens | Ticket |
|---|---:|---:|---|
| Routed expert GEMMs | 585.56 | 2,473.67 | [GUNG-487](phase23-487.md) |
| Packed dense WMMA | 528.95 | 2,184.89 | [GUNG-495](phase23-495.md) |
| Sparse KV attention | 206.60 | 1,838.00 | [GUNG-496](phase23-496.md) |
| Routed HC update | 189.84 | 796.11 | [GUNG-492](phase23-492.md) |
| GDN scan and gate | 184.64 | 757.60 | [GUNG-488](phase23-488.md) |

Matching the previous Loom HTTP rates requires about 296 ms less at
8K and 1,269 ms less at 32K. For scale, cutting both dominant GEMM
families' device times by 10% would save about 111 and 466 ms. These
are sizing estimates. Use unprofiled engine timings for decisions.

| Ticket | Other parallel work | Primary check |
|---|---|---|
| [GUNG-489](phase23-489.md) | Persistent execution, overlap and Loom dispatch audit | Critical path, safety and whole-request latency |
| [GUNG-490](phase23-490.md) | Context-specialized decode attention | Cycle time and yield at 8K and 32K |
| [GUNG-491](phase23-491.md) | Routed decode scheduling and lossless layouts | Live routes, width eight, memory cost |
| [GUNG-493](phase23-493.md) | Exact wide head screening | Winner, ties, worst-case rescoring and residency |
| [GUNG-494](phase23-494.md) | Concurrent draft proposals | Commits per cycle and changing-prompt C4 |
| [GUNG-497](phase23-497.md) | Adaptive vocabulary coverage | English, multilingual and mixed held-out prompts |
| GUNG-498 | Integration, profiling and matched qualification | Correctness, paired throughput and HTTP panel |

The width-eight target pass took 25.753 ms, of which 10.894 ms was
routed projection and 1.906 ms was the head. At unchanged yield,
closing the C4 HTTP gap requires 8.48% less time per token. Even a
free head would remove only 7.40% of the target pass. Track speculation
and dispatch overhead independently of the head.

For comparisons with screening, [wide dispatch accounting](../../../scripts/qwen4_wide.sql)
now includes both final argmax stages for every width. Reprocessing the
same Phase 22 traces gives 25.792/33.699/38.439 ms per pass at widths
8/12/16, including 1.944/2.016/2.049 ms for the complete dense head.

## Retained changes

* [Routed prefill](phase23-487.md): use 160 assignments per tile for
  chunks of at least 3,840 tokens. Both pairs improved, 3,095.37 →
  3,110.42 tok/s at 8K (+0.49%). Smaller chunks retain 128 assignments.
* [Deferred HC updates](phase23-492.md): keeping attention output and
  injection factors live across the FFN saved 41.58 ms at 8K (+1.61%).
  Both 300-token oracles and multi-span continuation passed.
* [GDN prefill](phase23-488.md): broadcasting identical pivots with a
  scalar read saved 24.06 ms at 8K. Both pairs improved, 3,135.50 →
  3,164.78 tok/s (+0.93%). This two-request test has a faster control
  than the three-request Phase 22 panel. Use combined timing to judge
  the 3,100 checkpoint.
* [GDN decode](phase23-488.md): parallel staging and a wider solo grid
  improved 144-output decode from 89.441 to 89.717 tok/s, with 77 cycles
  and 66/147 accepts in every leg.
* [Sparse prefill](phase23-496.md): scheduling longer groups first,
  staging masks and skipping empty PV halves saved 215.78 ms at 32K
  (+1.86%). The first pair was replaced after two control major faults.
  Both clean pairs improved.
* [Long decode](phase23-490.md): the new selector and split reduction
  improved 32K decode 108.51 → 109.51 tok/s (+0.92%). The four-row 2K
  selector took 1.15 µs longer; the reduction more than offset that
  cost in the operator test.
* [Wide screening](phase23-493.md): fixed width-eight throughput rose
  225.779 → 229.493 tok/s (+1.65%) with all slot IDs and counts exact.
  The optional cache adds 288,051,712 bytes. Exported logits stay dense.
* [Dispatch overlap](phase23-489.md): overlapping the first layer with
  PLE reads improved changing-prompt HTTP C4 205.55 → 209.29 tok/s.
  Overlapping the index projection with QKV saved 24.3 µs per solo
  verification (+0.11%). The second pair's request ranges overlapped.
* [Q5 gate/up](phase23-491.md): streaming one row at a time reduced
  width-eight replay latency from 30.1841 to 30.0348 ms per cycle.
  Both pairs improved and per-slot tokens and counts matched. Changing
  prompts require a separate HTTP comparison.

[Adaptive solo drafting](phase23-497.md) is opt-in with
`GUNGNIR_ADAPTIVE_DRAFT=1` and `--draft-vocab 65536`. Recent committed
IDs determine whether to widen the draft scan. The extension costs
200.5 MiB and falls back to the existing shortlist under memory pressure.
Four 96-output prompts gained 20.20–42.96% in paired trials; four others
had unchanged cycle counts. All 768 held-out IDs matched. Keep the
default for general workloads pending longer mixed-language and code tests.

## Effect of the 32K prompt on decode

Use the [GUNG-490](phase23-490.md) build, 34,048 capacity, a 2K document
warmup and 128 outputs. The native benchmark uses the 32K document as
the user message. The pinned HTTP client prepends `[seed p4 ctx32] Write
a long, detailed essay discussing this documentation.` and two newlines.
Reproduce that change alone in the native benchmark:

| User message | Prompt tokens | Accepted/drafted | Cycles | Decode tok/s |
|---|---:|---:|---:|---:|
| Document only, two candidate legs | 33,370 | 77/118 | 50 | 109.51 |
| With essay instruction, one diagnostic request | 33,389 | 61/125 | 66 | 80.57 |

The additional cycles alone explain much of the difference. Comparing
the native document-only rate to the HTTP essay rate mixes two workloads.
Keep the essay request for the standard HTTP panel.

For a separate document-only HTTP check, change only the client's
32K `render` branch to `return { large };` and use that same binary
for both servers. Keep the GUNG-490 library on Gungnir, 128 outputs,
and the same short warmup before each request.

| Server | Prompt tokens | First TTFT | First decode tok/s | Repeats tok/s |
|---|---:|---:|---:|---|
| Gungnir | 33,370 | 11.880 s | 102.94 | 109.97, 109.94 |
| Loom | 33,381 | 11.039 s | 106.76 | Both excluded: 32,768 cached tokens |

Loom reported zero cached tokens on the first request. Gungnir did
not report cache counts. The client excludes reuse above half the
prompt. There is only one eligible Loom sample, so the 109.94 Gungnir
median cannot establish a lead. Both servers decoded the document
alone faster than the essay request on their first runs.

## Rejection log

Record the control, shape, measurement and reason for each rejection.
Distinguish invalid experiments, correctness failures, regressions and
small or inconsistent gains. A failed scratch harness says nothing
about the kernel until corrected. Link operator evidence here even when
no production change survives. Revisit a design when its limiting
condition changes.

### Phase 23 findings

| Experiment | Evidence | Decision and retest condition |
|---|---|---|
| [GUNG-489: split graph, warm replay](phase23-489.md) | First use saved 0.572 ms/cycle but warm replay cost 0.025 ms/cycle more. | Accept this tradeoff for the measured changing-prompt gain. Recheck if repeated prompts dominate. |
| [GUNG-492: K128 HC layout](phase23-492.md) | The operator chain improved 6.656 → 6.438 ms, but the engine added 7.36 ms at 8K in the two-order comparison. | Revisit with compile-time layout selection and the actual mix of packed and row-major outputs. |
| [GUNG-487: explicit byte conversion](phase23-487.md) | Q6_K down dropped from 1,719 to 1,544 static vector instructions, but waits increased and latency rose 2.905 → 2.965 ms. | Revisit with independent work to hide the conversion dependency. |
| [GUNG-487: separate full tiles](phase23-487.md) | All four spill-free variants lost: gate/up 5.098–5.210 vs 4.862 ms, down 2.977–3.021 vs 2.885 ms. | Avoid scanning descriptors twice and preserve locality between each expert's full and partial tiles. |
| [GUNG-494: transfer a verification row between slots](phase23-494.md) | Commits rose 657 → 666 (+1.37%) while cycle cost rose 1.49%. Native throughput fell 0.12%. HTTP averaged +1.32% but the two pairs disagreed. | Keep one proposal per slot at C4. Revisit if the second draft round avoids synchronization or yields more hits on held-out requests. |
| [GUNG-493: three-bit wide screen](phase23-493.md) | WMMA retained 33,863 rows on average versus 139 for four bits. The dot4 version spilled 24 bytes per thread. | Revisit with tighter bounds. The four-bit probe still cost 1.468 ms extra when every score tied. |
| [GUNG-495: rotating stages and weight staging](phase23-495.md) | Rotating stages saved under 1 ms per 8K prompt on repeat. Staging weights saved only 1.46 ms (0.055%) in engine ABBA. | Keep current dispatch. Revisit if the engine reproduces the 237-VGPR probe's issue order and both chunk gains. |
| GUNG-495: Q8 weight packing alone | All nine variants produced exact packed weights. The best projected saving was 0.22 ms per 8K prompt, under 0.01% of native TTFT. | Keep existing packing. Revisit if a different layout also speeds up the projection that reads it. |
| GUNG-491: first routed gate/up replay | All five alternatives reproduced the captured outputs but took longer overall than the native 8.042 ms mean. | Reject these five variants. Require a win across the live route mix before testing a new reader in the engine. |
| [GUNG-495: 256×256 tiles](phase23-495.md) | Slower on all three shapes. Both staging layouts fit only one workgroup per CU. Removing spills still lost at N=8192. | Revisit if register and shared memory use can be reduced together. |
| GUNG-488: decoupled GDN solve | Reproduced the Phase 21 mismatch at packed output word 47,276. | Reject on correctness. Require exact output at this position and across scan tails before timing. |
| GUNG-490: KV prefetch in sparse decode | The 16-token pipeline spilled 80 bytes per thread and doubled reported fetch traffic. Only eight heads × eight tokens avoided spills, and that still lost at four rows. | Keep the original gather. Require a four-row latency win as well as zero spills. Evaluate selector changes independently. |
| GUNG-496: staggered K/V loads in sparse prefill | Both spill-free schedules lost to staged masks and a four-pair loader on all five captured masks. At call 147 they took 13.466/13.602 versus 13.018 ms. | Revisit if prefetch can avoid the extra barrier. Sorting groups within each head remains a separate candidate. |

### Prior findings that constrain this round

| Experiment | Finding | What would justify another test |
|---|---|---|
| [Full routed tiles](phase22-480.md) | Q4_K spilled 3,024 bytes/lane and exceeded 40 ms/layer versus 9.71 ms. K64 still spilled 208 bytes/lane. | Demonstrate bounded live registers and inspect compiled scratch first. |
| [Shared down + combine in prefill](phase22-480.md) | Exact variants took 1.633/1.766 versus 1.370 ms. | Reduce traffic across the complete chain, including the retained fused HC update. Width-eight decode is a different path. |
| [Expanded expert metadata](phase22-483.md) | Q5 gate/up changed 224.67 → 226.25 µs on 200 live routes. Byte expansion cut vector instructions 38% but raised latency 39%. | Show a lower fetch cost or new reuse pattern on live routes. |
| [Direct sparse output packing](phase22-481.md) | Lost both long full-span comparisons, despite eliminating a launch. | Change store coalescing or the next consumer and measure both together. |
| [Inverse RMS replay](phase22-484.md) | Exact no-buffer variants regressed at both row counts. | Avoid repeating normalization work per output tile. Check expert/normalized buffer lifetimes. |
| [Decode score + selection](phase22-478.md) | One workgroup per query lost at narrow widths. Prefill has enough parallel queries for fusion. | Preserve independent scoring waves or expose more independent queries. |
| [Local head argmax and two-bit screening](phase22-477.md) | Local reduction barely changed a weight-bound projection. Two bits retained 241,250 of 248,320 rows on average. | Measure the union of survivors across all queries, including flat inputs. |
| [Short prompt matches and Q6 draft reranking](phase22-482.md) | Five-token matches hurt extraction. Reranking gained three proposals and lost three. | Test unambiguous continuations and separate vocabulary exclusions from ranking errors. |
| [Uniform widening and confidence rounds](../19-21-projections/phase21-470.md) | More commits did not consistently offset extra verification and draft time. | Compare elapsed time per committed token on changing prompts, including slow slots. |

## Qualification rules

Use separate branches and isolated binaries. Serialize GPU work; keep
builds out of timed windows. Require finite operator results and exact
checks before engine oracles and unprofiled paired ABBA. Preserve the
32 GiB cap and 2 GiB reserve. Compare retained changes together against
Phase 22, including the 3,840-row continuation, rollback, slot reuse,
mixed widths and corrected FP32 reports. The existing 438/2,112
positions above 0.001 nats remain an independent correctness issue.

For the standard fixed-width comparison, build `gungnir-verify-width`
with the same benchmark source against each engine. Run
`gungnir-verify-width MODEL.gguf 96 --tokens` under the GPU lock.
The optional `tokens` arrays contain the prefill winner and subsequent
commits for each slot. Serialization happens after the timed interval.
Compare `[.rep,.width,.verified,.counts,.tokens]` across all 21 JSON
records. If an intentional proposal change alters the number of commits,
check the common per-slot prefixes and independently verify any extra
tokens before accepting it. Keep the separate mixed-width replay.

## Integrated qualification (GUNG-498)

### Correctness and memory

* 43/43 CTests. Frozen essay, code, reasoning, JSON, long and 8K
  document matched 300/128/128/128/32/300 greedy IDs. Prompt-final
  top-k KL and maximum error were zero on all six.
* All 8,736 IDs (including repeated runs and prefill winners) and counts
  matched the Phase 22 engine across 21 standard records. Nine mixed
  records matched verified rows and commit counts. The 96-cycle replay
  at widths 8/12/16 committed 645/756/841 tokens with median cycle
  times 30.213/41.408/47.583 ms. No standard replay major faults or reads.
* Invalid batch retry, stalled readers, cancellation, reuse, four pooled
  rollbacks, mixed-context transitions, 4×2 swapped histories, wide MTP
  and two 1,920-row spans at the 3,840-row boundary passed.
* Story/source/ledger FP32 reports matched Phase 22 byte for byte.
  Forced matches remain 690/704, 700/704 and 700/704. **438/2,112**
  positions exceed 0.001 nats. Independent CPU differences are still
  open. No equivalent forced-ID Loom logits were available.
* Width eight, four slots, capacity 1,024: engine allocations with the
  screen disabled/enabled were 25,330,051,328/25,618,103,040 bytes.
  A cap equal to dense allocation alone was too low for driver residency.
  `8c12c2b` allows the final batch check to release the optional screen
  and remeasure before rejecting a request. Setting the cap to the
  screened allocation returned to the dense allocation; all three
  modes matched slot IDs and counts in three short replays. The
  2 GiB reserve stayed in effect.

### Paired production results

Same GPU and weights, unprofiled. A = Phase 22, B = Phase 23.
One warmup per process. Use medians of three timed requests per leg
for native solo and 8K, one timed request at 32K. Rates in tok/s.

| Native workload | A1 | B1 | B2 | A2 | Mean A → B | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Solo, 300 outputs | 95.348 | 96.035 | 96.021 | 95.345 | 95.347 → 96.028 | 0.71% |
| 8,143 tokens | 3,097.641 | 3,212.911 | 3,214.360 | 3,093.919 | 3,095.780 → 3,213.636 | 3.81% |
| 33,370 tokens | 2,799.301 | 2,926.775 | 2,926.128 | 2,790.760 | 2,795.031 → 2,926.452 | 4.70% |

Both pairs improved on each workload. Solo retained 149 cycles and
150/301 accepts. Mean TTFT fell 96.47 ms and 536.19 ms at 8K and 32K.
**Native 8K cleared 3,100 in both legs.** Engine allocations remained
24.198/24.217/24.838 GiB for solo/8K/32K. Adaptive drafting was off.

Changing-prompt HTTP C4, two steady windows per leg, all 16 valid:

| Order | First | Second | Third | Fourth |
|---|---:|---:|---:|---:|
| ABBA | 206.012 | 212.417 | 217.424 | 204.599 |
| BAAB | 215.320 | 207.064 | 207.586 | 213.109 |

Mean leg rates **206.315 → 214.567 tok/s (+4.00%)**. All four adjacent
pairs improved. Use this block for the build comparison and the separate
three-window panel below for Loom.

### Matched HTTP panel

Loom 0.3.0, same installed program, automatic drafting, original GGUF
shards and pinned `adfbbde8…` client. Three timed samples or steady
windows after warmup. For 2K each sample is the median of four requests.
The short panel initially failed the memory guard during GPU teardown.
Allowing prior mappings to clear resolved it with the guard unchanged.
Rates in tok/s; required gain is `Loom / Gungnir − 1` before rounding.

| Workload | Gungnir | Loom | Gain needed |
|---|---:|---:|---:|
| Short decode | 95.99 | 98.27 | 2.38% |
| 2K decode | 101.05 | 101.42 | 0.37% |
| 32K essay decode | 88.44 | 92.22 | 4.27% |
| Changing-prompt C4 | 213.03 | 212.42 | −0.29% |
| 8K prefill | 3,199.97 | 3,438.28 | 7.45% |
| 32K prefill | 2,900.94 | 3,084.46 | 6.33% |

C4 ranges overlap (209.21–214.32 vs 212.33–220.18). Treat this as
a tie on this panel. Phase 22's Loom median was 219.71. The first
32K essay requests reached 86.76 vs 86.07 tok/s and TTFT 11.415 vs
10.868 s. Loom reused 1,024 tokens on repeats. Gungnir reported no
cache count. See the [document-only comparison](#effect-of-the-32k-prompt-on-decode).
At Gungnir's HTTP prompt lengths, parity still requires about 177 ms
less at 8K and 685 ms less at 32K.

Peak sampled VRAM plus GTT was 26.205 GiB for Gungnir and 29.236 GiB
for Loom. C4 peaks were 25.300 and 28.921 GiB. These device-wide
samples are distinct from engine allocation totals. Gungnir sampled
88.64 W median at 8K, 84.97–85.16 W elsewhere, with no HTTP server
major faults. Loom session medians were 84.96–84.99 W.

### Dispatch profiles

Separate trace and `FETCH_SIZE` runs, using the same dispatch ID, name
and grid checks as Phase 22. Device durations can overlap across streams.

* Six passes per width. Width-eight target 25.792 → 25.030 ms including
  the full head (1.944 → 1.426 ms). Gate/up and down still cost 6.906
  and 3.814 ms. Widths 12/16 took 33.645/38.741 ms.
* At 8K/32K, GDN scan and gate fell to 156.40/642.19 ms, sparse KV to
  187.40/1,614.72 ms. Routed GEMMs still consume 581.26/2,455.11 ms,
  packed dense 526.92/2,189.95 ms. The `routed_hc_prefill` name now
  includes the deferred attention pass as well as the routed FFN pass;
  its call count doubled. Comparing that symbol alone overstates cost.
