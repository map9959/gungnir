# Phase 11: Qwen4 performance and numerical checks

GUNG-296 starts at `d924222`. [Phase 10](phase10.md) measured a large
four-stream gap to [local Loom](phase10-loom.md), intermittent paging even
at 2K, and independent CPU disagreement despite exact internal checks.
These are separate objectives. The original Q4_K_XL with FP16 KV is primary.

## Plan and decision criteria

| Ticket | Experiment | Decision measure |
|---|---|---|
| GUNG-297 | Split single-request paging at first token | TTFT, decode time, bytes read, major faults and speculative cycles |
| GUNG-298 | Reduce grouped routed gate/up traffic | Verified decode and four-stream throughput |
| GUNG-299 | Vary speculative rows per active slot | C4, burst, fairness and rollback |
| GUNG-300 | Compare proposals, depth and conditioning | Verified tokens per millisecond across text types |
| GUNG-301 | Address first-use PLE misses | Unrelated and repeated prompts, stalls over 30 s |
| GUNG-302 | Optimize remaining dense prefill projections | Real and synthetic prefill |
| GUNG-303 | Reduce routed prefill data movement | Real prefill with identical output |
| GUNG-304 | Replay matched recurrent and projection inputs | Full-vocabulary CPU KL ≤0.001 and greedy agreement |
| GUNG-305 | Avoid redundant sparse attention work | Long prefill, causal masks and rollback |
| GUNG-306 | Qualify integrated build and repeat local Loom | Same client, Qwen3.6 controls, memory, power and output checks |

Milestones in tok/s: 78/75/78 short/2K/32K decode, 150 C4, 245 burst,
and 2,700/2,450/2,050 for 2K/8K/32K prefill. Keep the nominal 100 W
profile, 32 GiB cap and 2 GiB reserve. Gate timing on operator tests
and frozen internal references. Compare warm interleaved ABBA runs with
full target verification. Require repeatable gains above 3% or strong
evidence for a simpler, smaller win. Report MQ4, Q8 KV, hybrid drafting
and independent numerical failures separately.

## Single-slot diagnostics

Add `--request-stats` to `gungnir-serve --parallel 1` to emit one
`request_stats ` line followed by JSON on stderr per generation.
The server samples after acquiring the slot, at the first token callback
before network publication, and after generation. An absent first callback
produces one `unsplit` interval. Output contains counts and timings only.
Process faults and reads may include other threads. Memory pressure is
host-wide. Missing or decreasing counters become `null`. Draft and verify
times sum the engine's per-depth statistics. Generation excludes queueing
and tokenization; client TTFT also includes transport and buffering.
Use `--batch-stats` for parallel sessions. Disable diagnostics for release
timings because instrumentation adds work to the request.

On `593c388`, two passes through the original-weight HTTP panel showed
that decode itself can stall. Each pass started with a separate 36-token
warm-up. The measured 29-token essay used 151 cycles with 148/307 accepted
both times, matching the [native control](phase10.md#integrated-warm-comparison).
It delivered 60.06 then 67.79 tok/s, with 4,969 then seven decode major
faults. The native warm median was 68.82 tok/s.

The fourth 2K sample (2,140 input, 256 output) took 14.00 then 3.78 s
inside generation. Both passes accepted 172/217 drafts over 83 cycles.
Prefill took 1.22 then 1.03 s. Decode incurred 1,849 major faults and
464,306,176 bytes of reads on pass one, zero of each on pass two.
The first pass delivered only 19.95 tok/s despite the highest acceptance
of the four samples. This is why we separate paging from proposal quality.

The 33,389-token prompt repeated 68/123 accepted in 59 cycles. Decode
rose from 7.56 to 68.16 tok/s. Drafting took 172 then 166 ms; verification
took 16.62 then 1.70 s. Prefill read 5.36 GB then 23.46 MB, taking
35.42 then 18.56 s. Decode read 409 MB then 4 KiB. All 18 diagnostic
requests including warm-ups had valid phase records. The diagnostics
build passed 36 CTests, the 300-token essay oracle and the rejection
check for `--request-stats --parallel 2`.
