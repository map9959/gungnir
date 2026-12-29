# GUNG-377: graph submission and synchronization

## Interpreting the profiler

Use the [Phase 15 audit](phase15-audit.md) traces after the last prompt
Q6_K head. Divide the sum of adjacent dispatch gaps by verification cycles.
For the short essay, the trace covers 19 cycles. For width eight it covers
16 cycles, including initial graph construction. All times below are ms/cycle.

| Trace | Dispatches/cycle | Kernel sum | Gaps <10 µs | 10–100 µs | ≥100 µs | Span |
|---|---:|---:|---:|---:|---:|---:|
| Solo | 798 | 25.56 | 1.99 | 0.65 | 19.87 | 48.07 |
| Width 8 | 903 | 34.80 | 1.87 | 1.00 | 19.06 | 56.72 |

These gaps include transfers, host work and profiler overhead. The solo
trace alone has 8.49 ms/cycle of long gaps immediately before router
dispatches. The entire unprofiled 300-token essay cycle takes 25.65 ms.
Charging those gaps to the router would overstate the opportunity.

## Where the host waits

With default MTP, `run_mtp_chain` or `draft_spans` reads back proposals,
`begin_ple_plan` reads back the miss count and keys, and `read_tokens`
reads back the target results. Each stage explicitly synchronizes the same
HIP stream. Decode-sized plans copy the keys eagerly. A cache hit still
needs the plan result. A miss may additionally wait for a staging bank.
Commit and optional KV catch-up are queued after verification and can be
charged to the next cycle. A host wait can include all preceding GPU work.

Solo verification caches separate graphs for width, sparse attention and
deferred state. Dense multi-slot verification uses canonical slot order
and encodes the width per slot. Target and draft each have 32 cached tile
graphs. Sparse multi-slot tiles bypass the dense graph cache. The short
four-stream panel does not exercise that long-context path.

## Host timing on the audited binary

**Keep the dense graph path.** On `95e2c5c` the warm target launch took
20–27 µs. The three explicit stream waits together cost about 30 µs.
The host already waited for results inside `hipMemcpyAsync` to ordinary
host buffers. Charging that blocked time as removable synchronization
would double-count nearly all the GPU work.

One scratch build used the same Ninja compile and link commands, wrapping
existing graph, copy and wait calls with `steady_clock` and logging after
each call. No additional GPU fences. Under the benchmark lock, the native
essay with one warmup and one measured repetition returned 78.894 tok/s
stock and 78.560 with logging, both 149 cycles and 150 accepted drafts.
That single pair checks probe perturbation only. Changing-prompt HTTP C4
with three warmups and one timed window delivered 168.10 tok/s with
logging, four valid streams of 400 tokens each.

| Mean per cycle (µs) | Warm native solo | HTTP C4 |
|---|---:|---:|
| Target graph launch | 20.05 | 27.10 |
| Draft graph launch | 8.01 | 8.04 |
| KV catch-up graph launches | 2.88 | 21.20 |
| Explicit draft + plan + target stream waits | 30.71 | 29.84 |
| Draft readback call, including GPU work | 1,895 | 1,998 |
| Target readback call, including GPU work | 23,515 | 36,050 |
| Plan sync return to target launch entry | 4.82 | 860.69 |
| Full elapsed, prefill sync return to final result sync | 25,544 | 39,154 |

Solo covers all 149 cycles (148 draft launches). C4 covers the first 200
cycles after the last prefill sync in the timed group, before any stream
finished. There were 200 shared proposals and 521 KV fills. Launch and wait
times are host durations; rows can overlap. Across consecutive target result
sync returns and the next draft input submission, mean intervals were 19 µs
solo and 109 µs C4, including commit submission, callbacks and scheduling.

No graph instantiations occurred in either measured segment. Eight occurred
in the solo warmup (3.10 ms total inside instantiate); eight more in the C4
tail after 239–242 completed cycles (13.78 ms total). These exclude capture
construction. In steady C4, 184/200 cycles uploaded misses. The plan-to-launch
interval reached 1.44 ms p95 and includes host reads, upload and device work
submission. The [PLE assessment](phase16-ple.md) explains why storage alone
cannot be charged for that interval.

[Loom's IRPF trace](../../audits/loom-audit-spec.md) measured 0.158/0.230 ms median
warm-to-propose turnaround for solo MTP and C4 auto. That device interval
has different boundaries from these host calls. No matched idle-time ranking
is warranted. The evidence favors investigating changing-prompt PLE latency
and target work ahead of graph launch micro-optimizations.

Scratch timing logs, SHA-256 prefixes: `cefe02d9b41e` solo, `1099ed1cb9dc` C4.
