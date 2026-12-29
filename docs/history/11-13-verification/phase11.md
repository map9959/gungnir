# Phase 11: Qwen4 performance and numerical checks

GUNG-296 starts at `d924222`. [Phase 10](../09-10-baselines/phase10.md) measured a large
four-stream gap to [local Loom](../09-10-baselines/phase10-loom.md), intermittent paging even
at 2K, and independent CPU disagreement despite exact internal checks.
These are separate objectives. The original Q4_K_XL with FP16 KV is primary.

## Release HTTP results

**Warm native 8K prefill improved 10.2%; essay decode was flat.**
The release reached the 32K prefill milestone. It missed the other
throughput milestones and trails local Loom on every shared row.
The [paired comparison](#warm-native-comparison) isolates the integrated
code changes. HTTP medians below are separate sessions in tok/s.

| Workload | Phase 10 | Phase 11 | Goal | Local Loom | Phase 11 MQ4 |
|---|---:|---:|---:|---:|---:|
| Short decode | 68.60 | 68.51 | 78 | 98.13 | 74.58 |
| 2K decode | 57.56 | 66.34 | 75 | 101.51 | 66.28 |
| 32K decode | 69.08 | 69.21 | 78 | 92.18 | 65.78 |
| C4 steady | 129.08 | 130.00 | 150 | 216.56 | 139.41 |
| 1K prefill | 2,159 | 2,231 | — | 3,274 | 1,925 |
| 2K prefill | 2,388 | 2,531 | 2,700 | 3,123 | 2,015 |
| 8K prefill | 2,133 | 2,353 | 2,450 | 3,457 | 1,778 |
| 16K prefill | 1,941 | 2,208 | — | 3,394 | 1,859 |
| 32K prefill | 1,766 | 2,061 | 2,050 | 3,069 | 1,756 |
| 16-client burst | 228.53 | 228.50 | 245 | — | — |

Repeat the [Phase 10 server settings](../09-10-baselines/phase10.md#same-machine-http-results):
fresh server per row, three timed passes, depth 3, 65,536 draft rows,
four predictors at C4. MQ4 is lossy. Original-weight depth-seven hybrid
delivered 67.65/68.40/69.02 tok/s for short/2K/32K. The first 32K
hybrid TTFT was 48.20 s. Both engines generally sustained about 85 W;
original 2K decode had a 73.44 W median and 5,524 MiB of reads. Its three
passes gave 59.33, 66.34 and 69.45 tok/s. Paging confounds the apparent
gain over Phase 10. Original 1K/2K prefill panel medians were 37/103 W.

The first timed original 32K decode request took 39.13 s to first text
and delivered 8.98 tok/s. Repeats took 17.13/17.21 s and delivered
69.22/69.21 tok/s. The panel recorded 100,921 major faults and 8,486 MiB
of reads including warm-ups. Separate 32K prefill TTFT was 23.93 s on
warm-up and 16.21 s median timed. MQ4 first 32K decode TTFT reached
187.51 s at 3.98 tok/s, with 45.94 s host full memory pressure and
11,479 MiB of reads across the panel. MQ4 8K prefill ranged from
967 to 1,982 tok/s. No first-use reliability claim is warranted.

Four bursts each at 1/2/4/8/16 clients followed by 16 clients × three
turns completed all 344 timed requests across both models. With 16 slots,
four predictors and context 512, Qwen4 delivered 53.00/79.10/125.26/
165.79/228.50 tok/s and 228.65 sustained. Qwen3.6 delivered 80.95/93.75/
142.13/181.53/234.43 and 234.91 sustained. At 16 clients Qwen4 burst
TTFT p50/p95 was 401/417 ms and p95 token gap was 76 ms.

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
both times, matching the [native control](../09-10-baselines/phase10.md#integrated-warm-comparison).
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

Repeated the [pinned Loom 0.3.0 setup](../09-10-baselines/phase10-loom.md) on the same GPU,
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

## Integrated qualification

The last source change was `03d72d4`. Checksums matched for all ten
changed source and test files on the build host. The integrated release
passed 36/36 CTests. The [Phase 10 internal matrix](../09-10-baselines/phase10.md#integrated-correctness-gung-294)
plus the 300-token 32K-shortlist essay matched 4,188/4,188 greedy tokens in
29 checks with zero prompt top-64 KL and zero maximum logit difference.
Original and MQ4 each used their own frozen references. All nine pooled
rollbacks across FP16/Q8 KV and both layouts passed. Matched-schedule
batch checks passed; the different-boundary diagnostics still showed
Qwen4 A 0/9 and Qwen3.6 B 4/5.

**Independent CPU checks failed.** Maximum full-vocabulary KL on prose,
code and long input remained 0.165742, 0.017095 and 0.002388 against
0.001. Forced matches were 60/64, 64/64 and 4/4. Free greedy prefixes
were 34/64, 64/64 and 4/4.

### Warm native comparison

Repeat the [Phase 10 ABBA protocol](../09-10-baselines/phase10.md#integrated-warm-comparison)
with Phase 10 release A and Phase 11 B. Original weights, FP16 KV,
65,536 draft rows, one warm-up and three timed passes per leg. Entries
are median [min, max] tok/s. Compare means of leg medians.

| Workload | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| Essay decode | 68.83 [68.48,68.83] | 68.71 [67.39,68.80] | 68.80 [68.78,68.81] | 68.87 [68.86,68.87] | −0.13% |
| 8,143-token prefill | 2,142 [2,080,2,142] | 2,354 [2,313,2,364] | 2,362 [2,312,2,365] | 2,138 [2,137,2,140] | +10.20% |

All essay legs accepted 148/307 drafts over 151 cycles. Separate
diagnostic runs gave M3 53.67, MTP 68.79, hybrid 66.96 and MTP with
Q8 KV 69.47 tok/s. Q8 KV changes precision.

Release SHA-256:

```text
741cc2b77b1dba6d961f6318b1f499e6b409ab642d6b57ece7f42beed0a10f6a  gungnir-serve
adfbbde837823c066cfbdcacb0777cbc49d191568de405803290e83eb4dfc412  gungnir-concurrent
bd98d8c26b9b663282d2c2185b4fdcff524d22e336378183edf0d3a70a0e1658  gungnir-bench
75002844550420af9814da3696df0d0af8e0c4fb4530e092fafe29de4c933c4e  libgungnir_qwen4.so
```
