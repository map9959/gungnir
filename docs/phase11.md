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

## Integration decisions

| Experiment | Outcome versus `d924222` in isolated trials |
|---|---|
| [Dense projections](phase11-dense.md) | Keep `c4980cb`. Direct QKV/gate outputs and packed GDN output improved prefill by 3.3–4.3%. |
| [Sparse attention](phase11-qsa.md) | Keep `03d72d4`. Sharing FP16 KV across eight heads improved real 8K/16K prefill by 6.01/8.70%. |
| [Draft selection](phase11-draft.md) | Keep `9fb1ed6` for single-slot Q6_K `--draft-vocab 32768`. Against the previous 32K prefix, code/JSON/reasoning gained 4.8/5.4/2.7%; prose was flat. Primary runs still use 65,536. |
| [Experts](phase11-expert.md) | Reject two specializations. Prose gained 0.68% and 1.15%; wider verification regressed with the first. |
| [Scheduling](phase11-batch.md) | Reject confidence pruning. Confirmation showed C4 +0.4% and burst −2.1%. |
| [PLE](phase11-ple.md) | Reject shorter prefetch windows and wider cache eligibility. First-use stalls persisted and repeat total latency gains were under 1%. |
| [Routed prefill](phase11-moe.md) | Reject paired waves. Real 2K gained 1.29%, 8K lost 0.34%. |
| [Numerical comparison](phase11-parity.md) | No semantic fix identified. The head alone exceeded KL 0.001 on matched inputs. Upstream differences remained with CPU-equivalent head arithmetic. |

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

## Local Loom control

Repeated the [pinned Loom 0.3.0 setup](phase10-loom.md) on the same GPU,
using the same weights, client hash `adfbbde8…`, greedy requests and three
timed passes. Two 2,048-prefill launches returned an empty smoke-test
response before timing. The successful single-stream sessions used
64 MiB weight and 16 MiB state slabs, 28.5 GiB elastic backing and a
32,000,000,000-byte system allocation guard. Prefill capacity was 2,048
through 16K, then 1,024 at 32K. C4 used the four-row 256-prefill preset
with 28 GiB backing. Peak sampled VRAM + GTT was 29.38 GiB. Row median
power ranged from 84.93 to 85.14 W. These controls use the local profile;
published 123 W results are separate.

Loom's template added 11 tokens. All 15 short and 2K timed samples had
zero cached tokens. At 32K, the first request used 33,400 input tokens
and delivered 86.40 tok/s with 10.88 s TTFT. The next two reused 1,024
tokens each and delivered 92.18 and 92.28 tok/s. All reached 128 outputs.
C4 delivered 216.56, 208.37 and 222.21 tok/s, all streams reaching 400
outputs. Different cache histories, templates and speculation policies
limit direct comparisons between engines.
