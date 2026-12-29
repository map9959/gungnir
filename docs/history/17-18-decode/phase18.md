# Phase 18: where the solo decode gap comes from (GUNG-423)

Baseline: [Phase 17](phase17.md), `cb864e1`, production code `fa9b864`.
Same `gfx1151` system, Qwen4 UD-Q4_K_XL, FP16 KV, depth three, 65,536
draft prefix plus special tokens. Compare with the recorded [Loom 0.3.0
forced-MTP essay](../../audits/loom-audit-spec.md), separate from its auto mode.

Follow-up: [isolating routed gate/up (GUNG-425)](phase18-gate.md).
Changing the weight loads raised default native solo throughput from
82.156 to 83.796 tok/s in a paired comparison. The baseline measurements
below precede that change.

## Combined result (GUNG-426)

Keep [word-aligned routed loads](phase18-432.md), [one Q/K/V grid](phase18-436.md)
and [router overlap](phase18-433.md). Compare `1d89102` (B) with `8ed2680`
(A) on the same gfx1151, ROCm Clang 22 Release. Both use the original
weights, dense head, FP16 KV, M4 depth three and 65,536 draft prefix.
The solo improvement held up in combination. Neither C4 nor prefill
showed a repeatable improvement.

| Unprofiled tok/s | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| Native essay | 83.677 | 85.148 | 85.171 | 83.589 | +1.83% |
| Native 8K prefill | 2730.77 | 2728.14 | 2719.51 | 2721.46 | −0.08% |
| Changing-prompt HTTP C4 | 182.10 | 181.72 | 182.01 | 184.32 | −0.73% |

One `--bench` lock, one native warmup then three timed requests per
leg. Compare means of leg medians. The 300-output essay retained 149
cycles, 150/301 accepts and 24.007 GiB. All six B timings (85.032–85.421)
exceeded the six A timings (83.435–83.755). Native prefill used 8,143
input tokens, context 9,216 and one output. Two timed C4 windows per
leg. Since both first-order C4 pairs lost, repeat C4 in reverse order:
B3/A3/A4/B4 = 180.92/181.73/180.68/182.83 (+0.37%). Across both orders
**182.207 → 181.869 tok/s (−0.19%)**, 16/16 valid windows. The main
width-eight verification path does not use the three new schedules.

| HTTP decode | Integrated median [range] | Earlier Loom 0.3.0 |
|---|---:|---:|
| Short | 84.99 [84.97–85.01] | 98.00 |
| 2K | 88.35 [87.07–88.43] | 101.28 |
| 32K | 77.06 [75.82–77.23] | 92.11 |

Same panel as [Phase 17](phase17.md), three repetitions per row, all
valid, zero additional storage reads and process major faults. The
Loom measurements are historical. With compact screening explicitly
enabled, B matched the 300-token oracle and measured **87.625**
[87.610–87.646] native essay tok/s, 149 cycles, 150 accepts, 24.275 GiB.
This separate run leaves the [adverse survivor caveat](phase18-430.md)
and dense default in place.

### Qualification

Build the default targets and explicitly build `gungnir-verify-width`.
All 43 CTests passed. Five frozen fixtures matched 716/716 tokens with
zero prompt-final top-k KL and maximum error. All 21 standard and nine
two-slot mixed-width 96-cycle replays matched verified rows and commit
counts. Scheduler cancellation, stalled-reader reuse, prefill bounds,
wide and long MTP, and four sparse rollbacks passed. The corrected
story/source/ledger FP32 reports were byte-identical to the controls.
This preserves the existing 438/2,112 positions above 0.001 nats.
Independent CPU parity and short GDN tails remain unresolved.

## Parallel investigations (GUNG-426)

Use `8ed2680` as the common control. Each investigation starts with
prior negative results and a measurable question. Keep experimental
precision and screening policies separate from default-path comparisons.

| Ticket | Question |
|---|---|
| [GUNG-427](phase18-427.md) | Can HC projections or fusion reduce the cost beyond dispatch savings? |
| [GUNG-428](phase18-428.md) | Where do residency, storage traffic or power limit sustained performance? |
| [GUNG-429](phase18-429.md) | What determines throughput with four changing prompts in flight? |
| [GUNG-430](phase18-430.md) | Does exact compact screening survive different prompts and high survivor counts? |
| [GUNG-431](phase18-431.md) | Which prefill matrix tiles and expert groups limit 8K throughput? |
| [GUNG-432](phase18-432.md) | Which routed weight-loading changes transfer to other projections? |
| [GUNG-433](phase18-433.md) | Which graph boundaries can be removed with guaranteed residency? |
| [GUNG-434](phase18-434.md) | Where does attention spend time as the KV history grows? |
| [GUNG-435](phase18-435.md) | Which GDN scan operations cause chunk sensitivity? |
| [GUNG-436](phase18-436.md) | Which dense projections can use the memory system more efficiently? |
| [GUNG-437](phase18-437.md) | Can speculation save verification cycles after charging for draft work? |
| [GUNG-438](phase18-438.md) | Where do independent CPU and FP32 comparisons first diverge? |
| [GUNG-439](phase18-439.md) | How much of the wide Q6 head's apparent excess traffic is avoidable? |
| [GUNG-440](phase18-440.md) | How much native error originates in the head when both references agree closely? |

For integration, check operator results, frozen tokens, mixed-width
replay, rollback and the three corrected FP32 reports. Compare the
combined build directly with the control under the same GPU lock.
Use native essay, changing-prompt HTTP C4 and native 8K prefill as
separate metrics. Recheck affected long-context and HTTP workloads.
Keep the earlier Loom measurements labeled by workload and interface.

### HTTP control at `8ed2680`

Fresh Release build, `qwen4-kernels` passed and 300/300 essay tokens
matched with zero prompt-final top-k KL and maximum error. Phase 17
short HTTP client, three warmup/measurement pairs on one server:
83.16, 83.95 and 83.96 tok/s (**83.95 median**). Each measured request
returned 300 events and 300 tokens. Median sampled power was 85.09 W,
with zero additional process storage reads or major faults after readiness.
The earlier Loom HTTP median was 98.00 tok/s. This leaves 16.7% throughput
to recover; the separate native control was 83.796 tok/s.

### Direct C4 participation check

In a scratch `batch.cpp` at the same revision, time the speculative
engine call through the verified-row sum with `steady_clock`. Log the
start time, duration, live slots, participating slots, verified rows
and committed tokens after the call. Run the changing-prompt HTTP client
under `--bench`, with three warmups and two measured windows. Each group
has one early single-slot call before the second prefill. Exclude it and
the tail after the first completion.

| Rep | Four-slot calls | Verified rows | Committed | Engine ms/call | Gap to next call µs | Client tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 235 | 1,879 | 1,571 | 37.064 | 17.0 | 180.40 |
| 2 | 233 | 1,863 | 1,545 | 36.428 | 13.3 | 182.09 |

All four slots participated throughout both windows. Of 468 calls,
466 verified eight rows and two verified seven. The early slot finished
first both times; subtract its initial solo call when reconstructing
cycles from `399 - accepted`. Client windows include one extra boundary
token each. The observed gaps include logging and publication, excluding
any waits inside the engine. Even removing them entirely would save
less than 0.05% of cycle time. This supports [keeping the scheduler](phase18-429.md).
The instrumented 181.24 tok/s is a diagnostic, separate from qualification.

## Cycle count and width

Both runs decoded 299 tokens after the first token. Gungnir spent
24.465 ms/cycle for 149 cycles at 82.023 tok/s. Loom spent 20.890 ms
for 146 cycles in 3,050 ms. Of the roughly 595 ms/request difference,
three extra cycles at Gungnir's cost explain 73 ms. The remaining
522 ms are 146 cycles × 3.575 ms. This decomposition uses the
unprofiled measurements, with rounding.

From the six timed Phase 17 B essays, sum `spec_by_depth` milliseconds
and divide by cycles within each depth:

| Verification rows | Gungnir cycles/essay | Loom cycles | Draft ms | Verify ms |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0.000 | 18.016 |
| 2 | 35 | 54 | 0.981 | 20.170 |
| 3 | 73 | 43 | 1.913 | 22.547 |
| 4 | 40 | 49 | 2.861 | 24.591 |

Weighting these draft + verify costs by the two histograms gives
24.442 and 24.240 ms/cycle. **Width mix explains about 0.20 ms** under
the assumption of unchanged within-width costs. This counterfactual
does not match token IDs, expert routes, prefix histories or arithmetic.
Actually setting `--mtp-min-prob 0.85` on Gungnir produced widths
1/57/47/49, 145 accepted of 298 drafts and 154 cycles. Median 80.074
tok/s [80.063–80.557], one warmup and three timed requests under
`--bench`. Retain the zero floor.

## Full essay device accounting

Run `scripts/run_gpu.sh --profile "$PWD/full" -- build/gungnir-bench`
with `--model MODEL --mode m4 --depth 3 --draft-vocab 65536 --prompt
'Write a detailed 300-word essay about the history of the printing press.'
--max-tokens 300 --stop-eos --spec-stats --warmup 0 --reps 1`. Use the
matching HIP/HSA and AQL profiling runtime from Phase 17. From the repo:

```sh
sqlite3 full/*/*results.db < scripts/qwen4_solo.sql
```

The query assumes one dense-head request. It skips prefill through
the first head's two argmax stages, identifies proposals by draft
embedding and target work by PLE planning, and checks layer counts.
The trace reproduced 149 cycles, 301 drafts, 150 accepts and all four
width counts. 113,262 post-prefill dispatches summed to 24.573 ms/cycle.
Tracing reduced wall throughput to 44.81 tok/s. Do not infer launch
overhead by subtracting device sums from unprofiled wall times.

| Family | Calls/cycle | GPU ms/cycle | At Loom widths | Earlier Loom GPU ms |
|---|---:|---:|---:|---:|
| Routed gate/up and down | 80 | 8.231 | 8.126 | 6.896 |
| Dense projections | 100 | 6.951 | 6.938 | 6.658 |
| Hyperconnections | 245 | 2.846 | 2.835 | 2.209 |
| Target head and argmax | 3 | 1.821 | 1.820 | 0.805 |
| Proposal and catch-up | 73.52 | 1.789 | — | — |
| Shared expert and combine | 80 | 0.917 | 0.912 | 0.895 |
| GDN convolution and recurrence | 60 | 0.892 | 0.881 | — |
| Router | 40 | 0.545 | 0.543 | 0.435 |
| Attention and index | 50 | 0.285 | 0.282 | 0.607 |
| PLE | 7 | 0.202 | 0.203 | 0.229 |
| GDN commit, copies, fills and embedding | 21.63 | 0.093 | — | — |

Loom columns are from the [routed](../../audits/loom-audit-moe.md) and
[dense](../../audits/loom-audit-dense.md) IRPF audits. The third numeric column
reweights Gungnir only. Family boundaries, timing tools and precision
differ. These are leads for experiments, not additive attribution of
the 3.575 ms. In particular Loom screens the target with a heuristic
margin and uses different routed and residual arithmetic.

## Reconciling the rest of the cycle

The four largest target families account for 19.849 of 24.573 traced
ms/cycle (80.78%). The other **4.724 ms** include proposal and catch-up
(1.789), shared expert and combine (0.917), GDN convolution and recurrence
(0.892), routing (0.545), attention and indexing (0.285), PLE (0.202)
and commit, copies, fills and embedding (0.093). Individual figures
are rounded. These are Gungnir costs; the other engine also pays for
these operations.

To compare complete traces use [Loom's forced-MTP request totals](../../audits/loom-audit-spec.md#41-short-decode-300-output-tokens--1-prefill--299-decoded-tokens)
divided by 146 and the full Gungnir sums divided by 149. Do not sum the
earlier table's component medians or mix them with reweighted means.
For example the Loom head median is 0.805 ms, but its request mean is
136.97 / 146 = 0.938 ms. This comparison keeps each run's own width mix.

| Traced GPU work (mean ms/cycle) | Gungnir | Loom | Gungnir minus Loom |
|---|---:|---:|---:|
| Target body including embedding | 20.873 | 18.879 | +1.994 |
| Target head and selection | 1.821 | 0.938 | +0.882 |
| Draft and catch-up | 1.789 | 2.089 | −0.300 |
| Commit and copies | 0.090 | 0.086 | +0.003 |
| **All dispatches** | **24.573** | **21.993** | **+2.580** |

The last two rows of work use approximate boundaries. Loom groups PLE
begin with warm-up and acceptance with commit. Gungnir groups all runtime
copy/fill kernels together regardless of phase. The sums include them
once. The traced difference is about 0.995 ms smaller than the unprofiled
3.575 ms difference. This discrepancy cannot identify a missing kernel or
a host stall. Loom's traced GPU sum alone exceeds its unprofiled wall time
by 1.103 ms/cycle; Gungnir's exceeds its own by 0.108 ms. The difference
between those two measurement shifts accounts for the discrepancy
arithmetically. Profiling, runtime choice and session variation are
confounded. No unprofiled Loom per-stage timings are available here.

### Independent unprofiled wall check

Across all 894 cycles in the six timed Phase 17 B requests, the mean of
`(total_ms - ttft_ms) / 149` is **24.4533 ms**. This uses arithmetic means
instead of converting throughput medians. The engine's existing wall
timers give 1.9354 ms drafting, 22.5069 ms verifying and 0.0108 ms
submitting commit work. The difference is about 0.0002 ms/cycle at the
precision of the logs. Deferred GPU work can fall into the following
draft interval. Waits, graph launches and CPU work inside these intervals
are already charged. A small remainder does not bound their cost.

For an architecture decision, isolate time **inside** verification:
capture the same routes, inputs and widths, compare a normal graph with
one replaying selected segments, and check the resulting device times
against uninstrumented wall time. Counting launches alone cannot show
how much time fusion would save.

## Traffic cross-check

Repeat the trace with 40 outputs; collect separate `--pmc FETCH_SIZE`
and `--pmc WRITE_SIZE` passes. All three had 19 cycles, 20/38 accepts.
All 14,432 post-prefill IDs and kernel names matched across captures.
Sum `counters_collection.value` by dispatch family, multiply by 1,024
and divide by 19 million for counter-reported decimal MB/cycle.

| Family | GPU ms | Fetch MB | Write MB |
|---|---:|---:|---:|
| Dense | 6.945 | 683.64 | 2.68 |
| Routed gate/up | 5.332 | 419.43 | 0.23 |
| Routed down | 2.672 | 248.06 | 3.26 |
| HC | 2.856 | 194.94 | 0.00 |
| Target head | 1.819 | 212.20 | 1.48 |
| Draft and catch-up | 1.771 | 133.42 | 0.07 |
| GDN convolution, recurrence and commit | 0.935 | 42.84 | 4.44 |

The 417.18 MB Q6_K matrix alone exceeds the entire head's reported
212.20 MB fetch. This reproduces the [counter discrepancy](../11-13-verification/phase13-profile.md#counter-cross-check).
Do not double counts blindly or convert these totals into DRAM utilization.
A zero reported write does not imply there were no stores.

## Controlled intervention: target head

Compare default dense A and `GUNGNIR_EXPERIMENTAL_TARGET_SCREEN=compact`
B on the integrated build under one quiet `--bench` lock. Same 300-output
essay, one warmup and three timed repetitions per leg.

| Leg | Median tok/s [range] | GPU GiB |
|---|---:|---:|
| A1 | 82.269 [82.040–82.549] | 24.007 |
| B1 | 84.181 [84.142–84.184] | 24.275 |
| B2 | 84.204 [84.200–84.209] | 24.275 |
| A2 | 82.080 [81.943–82.350] | 24.007 |

Mean leg medians 82.1745 → 84.1925 tok/s (+2.46%), or 24.420 →
23.835 ms/cycle. **The measured saving is 0.585 ms/cycle**, smaller
than the cross-profiler head difference. Every leg reported 149 cycles,
301 drafts and 150 accepts. Compact mode matched 300/300 frozen essay
tokens and had zero prompt-final top-k KL and maximum difference.
This is a dense-versus-compact test; [Phase 17](phase17-403.md) compared
the mask to compact. Keep the default dense until the extra 0.268 GiB,
high survivor counts and end-to-end performance are checked across
other workloads. Wide verification still uses the dense head.

## First architectural tests

1. **Routed gate/up.** At widths 2/3/4 this costs 4.369/5.495/6.505 ms;
   down costs 2.113/2.754/3.324 ms. At width three Q4_K alone costs
   3.052 ms. Compare the same captured expert IDs and weights with
   a two-wave workgroup that stages activations once, pipelines weight
   headers and payload separately, and preserves integer dot and scale
   order. Measure one- versus multi-consumer groups separately. Saving
   10% across gate/up would recover about 0.55 ms per cycle. Previous
   [wide pairing](phase17-387.md) increased instruction count; it is
   not evidence for combining more consumers per workgroup.
2. **Hyperconnections.** Split-K down, post/up and normalization cost
   1.002, 1.256 and 0.589 ms. Removing all normalization work for free
   would still fall short of the 0.626 ms standardized difference.
   A fusion must improve projection time too. Compare a resident
   cooperative tile with pre-barrier weight loads against split dispatch;
   preserve FP32 residuals and guarantee grid residency.

## Dispatch and traffic experiments (GUNG-424)

### How much time is inside the target graph?

On a scratch copy of `fa9b864`, record one HIP event on the execution
stream just before `hipGraphLaunch` in `decode_batch`, one just after,
then read elapsed time after `read_tokens` has synchronized. No extra
fence. Reuse the existing `verify_start` to `commit_start` interval.
The instrumented library passed the 300-token oracle with zero prompt
KL and maximum error. Under `--bench` the same essay ran at 82.169
tok/s [82.123–82.490] with 149 cycles and 150 accepts. Exclude warmup.

| Width | Warm cycles | Graph ms | Entire verify ms | Outside graph µs |
|---:|---:|---:|---:|---:|
| 1 | 3 | 17.831 | 17.956 | 125.2 |
| 2 | 105 | 20.065 | 20.116 | 50.8 |
| 3 | 219 | 22.443 | 22.495 | 51.6 |
| 4 | 120 | 24.479 | 24.530 | 51.0 |
| All | 447 | 22.400 | 22.452 | 51.7 |

Only about 0.23% of warm verification lies outside the event interval.
That interval can include GPU idle time while the host submits work.
The result limits the opportunity in setup and readback around the
graph for this workload. It does not bound cold PLE stalls or HTTP batching.

### Synthetic controls

Build the optional `gungnir-graph-cost` target. `graph` accepts six
whitespace-separated integers per line: grid thread counts x/y/z then
workgroup dimensions x/y/z. On the full trace the first width 2/3/4
target embeddings were dispatches 2277/1560/3851 respectively. Use the
embedding through stage-two argmax inclusive. Example for width three:

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-graph-cost
sqlite3 -separator ' ' full/*/*results.db \
  'SELECT grid_x,grid_y,grid_z,workgroup_x,workgroup_y,workgroup_z
   FROM kernels WHERE dispatch_id BETWEEN 1560 AND 2223 ORDER BY dispatch_id' > shapes
scripts/run_gpu.sh --bench -- bash -c 'build/gungnir-graph-cost graph < shapes'
scripts/run_gpu.sh --bench -- build/gungnir-graph-cost copy
```

Each test uses one warmup, then 11 event samples. Capture a sequential
graph of empty kernels, replacing even the runtime copy dispatch with
an empty grid. This reproduces dispatch dimensions only. It omits
real kernel arguments, resource requirements, dependencies on memory
and different code objects. Node counts are checked after capture.

| Input width | One empty wave ms | 664 one-wave nodes ms | 664 original grids ms |
|---:|---:|---:|---:|
| 2 | 0.0080 | 1.131 | 1.359 |
| 3 | 0.0080 | 1.129 | 1.390 |
| 4 | 0.0080 | 1.129 | 1.426 |

The one-wave slope is about 1.69 µs/node. The 1.390 ms synthetic
result must not be subtracted from the 22.443 ms live graph: dispatch
can overlap execution and inherited memory waits can change after fusion.

### Marginal cost inside the live graph

Use the same scratch library with event markers for both arms. In B
insert one empty wave at four points in each layer: entry, after the
attention HC mix, before the FFN HC mix and after it. A skips all 160
insertions. The extra kernels neither read nor write model buffers.
The B path matched the frozen essay 300/300 with zero initial KL and
logit error. Each ABBA leg had 447 warm measured cycles, 150 accepts
per essay and the usual 149 cycles/request.

| Leg | Mean graph ms | Mean verify ms | Median tok/s [range] |
|---|---:|---:|---:|
| A1 | 22.4273 | 22.4804 | 82.061 [82.023–82.359] |
| B1 | 22.6648 | 22.7171 | 81.333 [81.314–81.504] |
| B2 | 22.6976 | 22.7505 | 81.251 [81.146–81.380] |
| A2 | 22.3966 | 22.4486 | 82.219 [82.215–82.386] |

The graph increased by 0.2375 and 0.3010 ms, averaging **1.68 µs
per inserted dispatch**. Both arms spent about 53 µs outside the graph.
The live incremental cost agrees with the empty-graph slope. If a fused
HC kernel removed two nodes at each of 78 interior boundaries, the
equivalent dispatch budget would be about 0.26 ms. That would explain
only part of the 0.626 ms HC comparison. Measure any fusion directly:
register pressure, synchronization and data movement can erase the saving.

### Calibration on the same GPU and runtime

`copy` streams `uint4` arrays using either a full copy or a read with
one 32-bit checksum per wave. Check the last output in both modes.
Run `--profile` separately with `--pmc FETCH_SIZE` and `--pmc WRITE_SIZE`;
select `stream_copy` and `stream_read` only. Unprofiled median event
times and mean counters over all 12 dispatches per size:

| Input MiB | Copy ms | Read ms | Fetch MiB (both) | Copy write MiB | Checksum write MiB |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.581 | 0.284 | 32 | 31.55 | 0.242 |
| 128 | 1.157 | 0.559 | 64 | 63.56 | 0.492 |
| 256 | 2.310 | 1.109 | 128 | 127.56 | 0.992 |
| 512 | 4.613 | 2.204 | 256 | 255.56 | 1.992 |

Fetch was exactly half the known input every time. The copy write
slope was also one half, with a roughly 0.44 MiB deficit. The 512 MiB
case sustained 232.7 GB/s counting both copy directions and 243.5 GB/s
counting only the read input. These are achieved payload rates on these
grids. They do not establish sustained bandwidth on arbitrary gathers.

For a streaming estimate, multiply the raw traffic sums by two and
divide by device time from the separate trace. From SQLite on the
40-token timing database, attach matching counter databases:

```sql
ATTACH 'fetch-results.db' AS fetch_db;
ATTACH 'write-results.db' AS write_db;
.read scripts/qwen4_solo.sql
.read scripts/qwen4_traffic.sql
```

The query checks counter types, dispatch count, IDs and names. These
rates are diagnostic: counter and timing passes are separate and the
scaling on cache hits, tiny stores or non-streaming work is uncertain.

| Estimated GB/s | Width 2 (3 cycles) | Width 3 (10) | Width 4 (5) |
|---|---:|---:|---:|
| Full head | 236.3 | 234.9 | 233.5 |
| Dense | 200.1 | 197.7 | 197.3 |
| Routed down | 186.1 | 190.4 | 189.2 |
| Routed gate/up | 138.6 | 157.8 | 163.3 |
| HC including normalization | 140.2 | 136.9 | 134.0 |

At width three the dense head reads 417.18 MB in about 1.82 ms,
already 229 GB/s by logical weight bytes alone. Saving material time
requires reading fewer bytes, consistent with the compact ABBA. By
contrast, routed gate/up moved an estimated 856 MB in 5.423 ms. At
190 GB/s that would take 4.51 ms, a **0.92 ms opportunity** if traffic
stays constant and down-like efficiency is achievable. The kernels
perform different math; this is a target for a controlled trial.
Q4_K at width two was particularly weak (122.6 GB/s vs Q5_K 164.5).
At width three HC down reached 185.2 GB/s, post/up 152.4 and combine/norm
only 21.7. A single bandwidth number for the whole block hides this split.
