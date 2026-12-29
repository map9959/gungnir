# Phase 12 verification controls (GUNG-308)

## Four-stream trace

The Phase 11 release (`050f239`) completed three warm-ups and one timed
pass with four streams of 400 tokens each. All 16 streams produced 400
completion events. Use the original weights, FP16 KV, 1,024 context,
256 prefill chunk, four predictors, depth three and 65,536 draft rows.
Under `scripts/run_gpu.sh --bench`, launch the server with `rocprofv3
--disable-signal-handlers true --output-format csv --kernel-trace --stats`.
Send SIGTERM after the client finishes and check the server exit status.
The profiler's default handler repeatedly caught its own chained signal
in an earlier run. With the application's handler, the server exited
successfully and the profiler finalized in 1.76 s with 1,273,554 dispatches.

Sort by start timestamp. After the final prompt prefill, count from target
embedding through stage-two argmax and require 40 router projections per
pass. Of 245 passes, 241 used eight rows; the rest used 1, 3, 3 and 6 rows.
Median dispatch sums in ms for the 241 eight-row passes:

| Routed projections | Other dense Q8 | Shared FFN | Routing | HC | GDN | Head | Other | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20.849 | 7.950 | 1.816 | 1.570 | 4.124 | 2.627 | 3.257 | 1.637 | 43.800 |

Shared FFN includes the three projections plus SiLU and quantization.
Routing includes both router dots, top-eight selection and grouping.
The [initial profile](phase12.md#target-verification) counted shared Q8
projections under dense and measured 43.73 ms total. Family medians
are independent. The median interval outside dispatches within a target
pass was 26.714 ms under tracing. Across warm-ups and timing the process
read 1,471,627,264 bytes and system full memory pressure increased by
518,281 µs. The traced 79.40 tok/s is unsuitable as a throughput baseline;
use unprofiled timing for decisions.

## Fixed-width verification

Build with `scripts/run_build.sh -- cmake --build build --target
gungnir-verify-width`. Run `scripts/run_gpu.sh --bench --
build/gungnir-verify-width "$MODEL" 48` with the first original GGUF shard.
Widths 1–4 use one slot. Widths 8/12/16 use four slots with 2/3/4 rows
each, including each anchor. Each width starts from the same fixed essay
prompts, with a different prefix per slot. Check the common greedy prefix
across widths and require identical output and per-slot commit counts on
all three repetitions at each width. The first repetition warms the graphs.

The timed region covers synchronous proposal, verification and rollback.
It excludes prompt processing, HTTP and the first token returned by prefill.
Each row below covers 48 cycles, so wider groups can reach later positions
in the essay. These are local policy measurements, not HTTP benchmarks.

| Width | Committed | Warm ms/cycle | Warm tok/s |
|---:|---:|---:|---:|
| 1 | 48 | 18.78 / 18.78 | 53.26 / 53.24 |
| 2 | 82 | 24.20 / 24.20 | 70.59 / 70.58 |
| 3 | 104 | 28.71 / 35.99 | 75.47 / 60.20 |
| 4 | 109 | 33.04 / 32.84 | 68.73 / 69.15 |
| 8 | 325 | 44.05 / 43.83 | 153.70 / 154.46 |
| 12 | 395 | 56.13 / 55.86 | 146.61 / 147.33 |
| 16 | 441 | 67.02 / 67.28 | 137.08 / 136.55 |

All 14 warm repetitions recorded zero major faults and zero storage reads.
Width three varied substantially despite this. At the observed width-eight
rate, widths 12 and 16 would need to finish in approximately 53.4 and
59.6 ms per cycle respectively to break even at unchanged acceptance.

Reversing only the width order reproduced every commit count. Both
warm repeats again had zero major faults and storage reads at all widths.
Widths 1/2/3/4 reached 53.12/70.39/75.84/68.98 tok/s on average in
reverse order. Four-slot results were 153.77/153.68 at eight rows,
146.42/133.96 at twelve and 138.18/137.43 at sixteen. Every eight-row
sample beat every wider sample in both sweeps.

## Route replay

In a separate instrumented build, copy each layer's top-eight IDs into
device scratch immediately after the routed FFN. After graph execution,
read back the width and 40 × width × 8 IDs in layer, row, rank order.
The 1,008 cycles produced 2,119,680 IDs. Each row had eight distinct IDs
in [0,255]. All ordered IDs matched on both repeats, and all commit
counts matched the uninstrumented run. Exclude the capture from timing.

For each layer and cycle count uses \(c_e\) of each expert, then sum
\(\lceil c_e/4\rceil\) over experts to reconstruct four-entry groups.
The means below use one copy of each of the 1,920 layer observations
per width. A partial group has one to three entries.

| Width | Distinct experts | Used once | Groups | Partial groups | Removable groups at most |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.00 | 8.00 | 8.00 | 8.00 | 0% |
| 2 | 12.24 | 8.49 | 12.24 | 12.24 | 0% |
| 3 | 15.85 | 10.05 | 15.85 | 15.85 | 0% |
| 4 | 19.28 | 11.65 | 19.28 | 17.70 | 0% |
| 8 | 29.01 | 14.28 | 32.21 | 26.40 | 9.92% |
| 12 | 36.92 | 16.83 | 44.16 | 33.49 | 16.39% |
| 16 | 43.11 | 18.15 | 54.89 | 38.70 | 21.46% |

The last column assumes one group per distinct expert with unlimited
capacity. It bounds the reduction in group count only. Wider groups
still perform every dot product and may require more registers.

## Width profile

Separately trace the Phase 11 libraries with 12 cycles per width.
Discard the first repetition at each width, leaving 24 passes per row.
The columns are median milliseconds using the same dispatch boundaries
as the HTTP trace. Gap is elapsed time inside those boundaries minus
summed kernel time. Tracing perturbs dispatch spacing; these gaps exceed
entire untraced cycles for some widths and cannot predict launch savings.

| Width | Routed | Other Q8 | Shared | Routing | HC | GDN | Head | Other | Total | Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.15 | 7.24 | 0.91 | 1.08 | 2.96 | 0.55 | 1.77 | 0.73 | 19.43 | 27.89 |
| 2 | 7.15 | 7.14 | 1.47 | 1.15 | 3.17 | 0.69 | 1.80 | 0.85 | 23.49 | 26.12 |
| 3 | 9.51 | 7.17 | 1.63 | 1.18 | 3.42 | 0.84 | 1.80 | 0.93 | 26.39 | 24.54 |
| 4 | 11.67 | 7.22 | 1.76 | 1.17 | 3.70 | 0.98 | 1.82 | 0.99 | 29.31 | 22.70 |
| 8 | 18.07 | 7.64 | 1.80 | 1.55 | 4.01 | 2.50 | 3.24 | 1.50 | 40.21 | 28.59 |
| 12 | 23.80 | 8.07 | 1.83 | 2.00 | 4.92 | 3.03 | 3.28 | 1.87 | 48.79 | 25.97 |
| 16 | 30.38 | 9.08 | 1.78 | 2.04 | 5.27 | 3.72 | 3.40 | 2.07 | 57.63 | 20.58 |

Moving from eight to sixteen rows added 17.42 ms of target dispatch
time. Routed projections alone grew by 12.31 ms. The first 12 cycles
of fixed prompts cost less than full C4 at width eight, particularly for
routed work, so use the longer HTTP workload for retention decisions.
