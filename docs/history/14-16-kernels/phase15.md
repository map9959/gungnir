# Phase 15: Qwen4 performance experiments

The [follow-up audit](phase15-audit.md) breaks down the remaining Loom
gap, traces the two greedy discrepancies and measures peak loader RSS.

## Final HTTP panel

On `gfx1151`, Release, original Q4_K_XL, FP16 KV and default verification,
`d8b4d17` cleared all four throughput milestones in this panel. Rates are
tok/s. Phase 14 and installed Loom 0.3.0 results are from previous sessions
on the same machine. The paired C4 comparison below controls for run order.

| Workload | Phase 14 | Phase 15 | Milestone | Loom |
|---|---:|---:|---:|---:|
| Short | 78.01 | 78.21 | 78 | 98.00 |
| 2K | 81.30 | 81.11 | — | 101.28 |
| 32K | 71.18 | 71.37 | — | 92.11 |
| Four streams | 146.60 | 169.31 | 155 | 218.77 |
| 1K prefill | 2,349 | 2,735.87 | — | 3,262 |
| 2K prefill | 2,578 | 2,921.49 | — | 3,125 |
| 8K prefill | 2,464 | 2,704.88 | 2,700 | 3,463 |
| 16K prefill | 2,301 | 2,515.76 | — | 3,397 |
| 32K prefill | 2,173 | 2,361.49 | 2,350 | 3,080 |

The 32K first-token times were 13.971, 13.939 and 13.948 seconds.
Qwen4 recorded zero process major faults across these sessions. All 344
burst and multi-turn requests completed across both models. At 16 clients
Qwen4 reached 258.70 tok/s and Qwen3.6 reached 234.88; these rates include
prefill. Separate MQ4 short/C4/8K controls reached 82.16/182.55/2,141.10
tok/s. Hybrid short reached 77.05 tok/s.

## Baseline

Control: [Phase 14](phase14-qualification.md), code `710785d`, documentation
`d9c0c92`. Use the original Q4_K_XL model, FP16 KV, 65,536 draft prefix
and four predictors with 16 available verification rows. The [Loom
audit](../../audits/loom-audit-summary.md) describes the pinned same-machine control.

## Starting measurements

Phase 14 delivered 78.01 tok/s short HTTP, 146.60 four-stream HTTP and
2,464/2,173 tok/s at 8K/32K prefill. Parity with Loom requires throughput
increases of 25.6%, 49.2%, 40.5% and 41.7%, respectively.

In a diagnostic four-stream native run, restrict `gungnir-verify-width`
to width eight, extend its cycle limit to 240 and repeat the same four
prompts three times. The lighthouse prompt uses the standard C4 essay
with fixed timestamp prefixes. First and subsequent passes committed the
same token counts. Read bytes are process I/O deltas during decode.

| Prompt | Committed | First ms/cycle | Repeat ms/cycle | First read MB | Repeat read MB |
|---|---:|---:|---:|---:|---:|
| Printing press | 1,606 | 44.75 | 38.71–38.81 | 51.8 | 0 |
| Lighthouses | 1,595 | 44.11 | 38.44–38.48 | 45.9 | 0 |

With the fixed lighthouse prompts HTTP reached 171.84 tok/s, close to
172.81 native on repeat passes. Reusing prompts changes cache residency
and may change acceptance. Use fresh timestamp prefixes for the primary
HTTP comparison. A separate instrumented run of that benchmark delivered
150.27 tok/s. Across the three timed passes, 676 nonempty PLE fetches
with 128 requested rows averaged 61.7 misses and 3.91 ms inside
`pread_ple_rows` (p95 7.13 ms). Of these, 671 used the serial path
because the miss count was below 128. This measures host time; the
recoverable wall time depends on overlap.

Fresh `rocprofv3` kernel traces measured 9.14 ms for grouped routed
gate/up and down per multi-row essay pass (148 passes), 1.82 ms per
full Q6_K head and 878 ms for routed gate/up and down at 8K. The
8K GDN scan and convolution took 264 ms combined. Trace overhead
reduced essay throughput to 42.23 tok/s. Use unprofiled paired runs
for decisions.

## Experiment decisions

| Ticket | Outcome |
|---|---|
| [359: PLE](phase15-ple-reader.md) | Reuse workers across batches. Changing-prompt C4 rose from 155.10 to 168.83 tok/s in the isolated ABBA. |
| [360: dense WMMA](phase15-dense.md) | Preserve on `p15-360`. Combined WMMA improved all six KL summaries and gained two forced matches overall but lost one on ledger. |
| [361: speculation](phase15-depth.md) | Retain the default. Cumulative confidence and wider drafts regressed both the essay and changing-prompt C4. |
| [362: routed decode](phase15-routed-decode.md) | Stage Q8 words, scales and sums at eight or more rows. Keep the original narrow kernels. |
| [363: greedy screen](phase15-screen.md) | Opt in with `GUNGNIR_EXPERIMENTAL_TARGET_SCREEN=1`. The extra bank costs 0.267 GiB; full logits and wide verification still use the original head. |
| [365: routed prefill](phase15-routed.md) | Stream BF16 weight fragments through registers. The isolated candidate improved 8K prefill by 9.90% and reduced TTFT at 29–2,048 tokens. |

## Integrated comparisons (`d8b4d17`)

Native ABBA vs `710785d`, one warmup and three measured repetitions per
leg. The 300-token essay averaged 78.228 → 78.202 tok/s across leg
medians, effectively flat at 149 cycles. Native 8K prefill rose from
2,466.39 to 2,717.90 tok/s (+10.2%). Separate Phase 15 AR, hybrid and
Q8 KV essay controls reached 56.69, 77.31 and 77.45 tok/s.

Changing-prompt lighthouse HTTP C4, original weights, four predictors,
400 generated tokens per stream, fresh server per leg. All 12 timed
passes were valid. Reads are server I/O deltas including warm-up;
acceptance totals cover the 12 timed streams in each leg.

| ABBA leg | Median aggregate tok/s | Read MiB | Accepted / drafted |
|---|---:|---:|---:|
| Phase 14 A1 | 148.27 | 376.5 | 1,907 / 2,909 |
| Phase 15 B1 | 172.98 | 224.6 | 1,925 / 2,903 |
| Phase 15 B2 | 170.40 | 186.8 | 1,885 / 2,927 |
| Phase 14 A2 | 158.36 | 149.4 | 1,921 / 2,904 |

Mean of leg medians: 153.32 to 171.69 tok/s (+11.98%). Both Phase 15
legs beat both controls. Disk reads declined across the run and prompts
vary, so the timing does not isolate each kernel's contribution.

Separate native essay ABBA on Phase 15 with the experimental screen off
and on: 78.235 / 80.257 / 80.262 / 78.252 tok/s. The 2.58% gain cost
0.267 GiB. Each leg had 149 cycles and 150 accepted drafts. The screened
essay matched 300/300. Before the wide dispatch change, the screen also
matched the code, reasoning, JSON and 16K fixtures and passed four sparse
pooled rollbacks.

## Qualification

The integrated default passed 39/39 CTests, 29 frozen comparisons
(4,188/4,188 tokens, zero reported prompt top-k KL and max difference),
ten sparse pooled rollbacks, wide mixed-context verification, stalled
readers, cancellation and slot reuse. All three corrected FP32 reports
matched the [frozen controls](../11-13-verification/phase13-quality.md) byte for byte. The
remote build matched the local source, test, benchmark and CMake hashes.

The 96-cycle replay passed with screening both disabled and enabled.
All per-step commit counts agreed at widths 1, 2, 3, 4, 8, 12 and 16.
On the final default repetition the four-stream widths delivered 179.97,
172.24 and 163.81 tok/s respectively. Retain width eight.

The independent CPU parity failures persist: 51/64 prose, 20/64 code and
1/4 long positions exceeded 0.001 nats. Cross-chunk diagnostic prefixes
remain 0/9 on Qwen4 A and 4/5 on Qwen3.6 B.
