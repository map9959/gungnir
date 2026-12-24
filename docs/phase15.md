# Phase 15: Qwen4 performance experiments

Control: [Phase 14](phase14-qualification.md), code `710785d`, documentation
`d9c0c92`. Use the original Q4_K_XL model, FP16 KV, 65,536 draft prefix
and four predictors with 16 available verification rows. The [Loom
audit](loom-audit-summary.md) describes the pinned same-machine control.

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

## Qualification

- GUNG-359: PLE read concurrency and overlap. Include changing-prompt
  HTTP, request validity, latency, reads and rollout effects at low load.
- GUNG-360 and GUNG-362: dense and routed MoE experiments. Keep arithmetic
  alternatives separate and apply [per-workload criteria](phase13-quality.md).
- GUNG-361: adaptive speculation. The 0.85 cutoff reached 81.99 tok/s at
  width four but only 176.27 at width eight on the fixed 96-cycle panel.
  Check actual generation, rollback and sustained HTTP.
- GUNG-363: bounded greedy screening. Require conservative finite-precision
  error accounting, tie handling and full evaluation when uncertain.
- GUNG-365: register-streaming prefill. Compare against the original BF16
  arithmetic with frozen and independent references before benchmarking.
- GUNG-364: repeat affected checks on the integrated branch, including
  sustained replay, and report changed arithmetic separately.
