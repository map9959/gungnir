# Phase 18: where the solo decode gap comes from (GUNG-423)

Baseline: [Phase 17](phase17.md), `cb864e1`, production code `fa9b864`.
Same `gfx1151` system, Qwen4 UD-Q4_K_XL, FP16 KV, depth three, 65,536
draft prefix plus special tokens. Compare with the recorded [Loom 0.3.0
forced-MTP essay](loom-audit-spec.md), separate from its auto mode.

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

Loom columns are from the [routed](loom-audit-moe.md) and
[dense](loom-audit-dense.md) IRPF audits. The third numeric column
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

To compare complete traces use [Loom's forced-MTP request totals](loom-audit-spec.md#41-short-decode-300-output-tokens--1-prefill--299-decoded-tokens)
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
212.20 MB fetch. This reproduces the [counter discrepancy](phase13-profile.md#counter-cross-check).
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
