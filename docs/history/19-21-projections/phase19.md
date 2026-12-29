# Phase 19: Qwen4 hyperconnections (GUNG-441)

Control `00ca131`, production `1d89102`. The [narrow preload trial](../17-18-decode/phase18-427.md)
only tested one schedule. This round separates changes to the two
projections, residual update, normalization, collapse, stage boundaries
and the separate Q5_K draft path. Compare native UD-Q4_K_XL, FP16 KV,
M4 depth three, draft prefix 65,536 and dense target on gfx1151.

## Integrated result

**Keep the combined changes** (`cca7ebe`, qualified at `b62cb40`).
Use the [Phase 18 panel](../17-18-decode/phase18.md#combined-result-gung-426) with
`00ca131` as A, integrated as B, unprofiled under the benchmark lock.
Native legs use one warmup and three requests per process. HTTP C4
uses two changing-prompt repetitions per leg with all four slots.
Values are tok/s; compare means of leg medians within each workload.

| Workload | A1 | B1 | B2 | A2 | A → B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Native 300-output essay | 85.210 | 87.405 | 87.372 | 85.203 | 85.207 → 87.389 | +2.56% |
| Native 8K prefill | 2732.871 | 2781.648 | 2782.122 | 2729.488 | 2731.180 → 2781.885 | +1.86% |
| HTTP C4 | 183.013 | 184.664 | 182.677 | 181.597 | 182.305 → 183.671 | +0.75% |

Reverse C4 BAAB: 184.772 / 183.433 / 180.799 / 184.440. All four
pairs favored B; across both orders **182.211 → 184.138 (+1.06%)**,
16/16 valid repetitions. All native essay legs used 24.007 GiB,
149 cycles and 150/301 accepted drafts. Mean reported draft time fell
1.940 → 1.764 ms/cycle and verification 21.582 → 21.174 ms/cycle.
The separate opt-in compact screen matched 300/300 at zero KL and
maximum error, then reached 89.886 [89.868–89.896] at 24.275 GiB
with the same cycle and acceptance counts. Keep the dense default.

| HTTP decode | Integrated median [range] | Earlier Loom 0.3.0 |
|---|---:|---:|
| Short | 87.06 [85.63–87.17] | 98.00 |
| 2K | 90.42 [89.86–90.57] | 101.28 |
| 32K | 78.88 [77.60–78.96] | 92.11 |

Three valid repetitions each, no additional storage reads or process
major faults, median power 85.01–85.06 W. Loom C4 was 218.77 tok/s
on the same hardware and model in an earlier session. The 90 solo,
200 C4 and 3,100 prefill goals remain open.

### Qualification

43/43 CTests passed. Five frozen fixtures matched 716/716 greedy
tokens with zero prompt-final top-k KL and maximum error. All 21
standard and nine mixed-width 96-cycle runs matched verified rows and
commit counts. Long and wide MTP, four sparse rollbacks, cancellation,
stalled-reader reuse and prefill bounds passed. Corrected FP32 reports
were byte-identical, including the existing 438/2,112 positions above
0.001 nats. Independent CPU parity and short GDN tails remain open.

### Where time changed

Repeating the 40-output trace below on B gave the same 19 cycles and
20/38 accepts. Target HC fell **2.585 → 2.218 ms/cycle** (−14.2%);
draft and catch-up HC fell **0.320 → 0.147** (−54.2%). Target post/up,
down and normalization now cost 1.071, 0.936 and 0.210 ms/cycle.
The draft fused post/up averaged 8.83 µs and down 11.65 µs. Direct
snapshots removed 19 target and 38 draft normalization/update launches
from the trace. The target total is close to the historical Loom
2.209 ms figure, but trace boundaries, width mix and precision differ.
Routed and dense projections remain larger costs in the full request.

## Recount at the integrated baseline

Use the [solo trace recipe](../17-18-decode/phase18.md#full-essay-device-accounting)
with `--max-tokens 40`, then run `scripts/qwen4_solo.sql` followed
by `scripts/qwen4_hc.sql` in the same SQLite session. The 19 cycles
had 20/38 accepts. The separate `FETCH_SIZE` pass matched all 14,052
post-prefill dispatch IDs and names. Device durations are sums, not
wall times. Compare projections with the same profiling setup: the
earlier full 149-cycle trace covered a different width distribution
and a different build.

| Stage | Calls | Mean µs/call | ms/cycle |
|---|---:|---:|---:|
| Target combine + norm | 1,520 | 5.757 | 0.4605 |
| Target grouped norm | 57 | 5.622 | 0.0169 |
| Target down | 1,539 | 11.890 | 0.9631 |
| Target post + up | 1,539 | 14.126 | 1.1442 |
| Draft combine + norm | 76 | 3.998 | 0.0160 |
| Draft grouped norm | 84 | 5.798 | 0.0256 |
| Draft down | 122 | 18.485 | 0.1187 |
| Draft post | 122 | 1.528 | 0.0098 |
| Draft up | 122 | 23.410 | 0.1503 |

The target accounts for 2.585 ms/cycle, plus 0.320 ms inside draft
and catch-up. Target widths 1/2/3/4 took 2.794/2.447/2.564/2.667 ms
over 1/3/10/5 cycles. The draft down projection uses a generic kernel;
identify it by the following HC post dispatch. Counting only names
containing `hc_` would miss those 122 calls.

Separately, trace `gungnir-verify-width MODEL 2` (three repetitions,
six cycles per width). Identify the width by the preceding normalization
grid's Y dimension. There were 486 sequences of norm → down → post → up
per width, 468 starting with combine. The table excludes the two other
combine launches per cycle and all draft work.

| Width | Norm µs | Down µs | Post µs | Up µs | Sum ms/cycle |
|---:|---:|---:|---:|---:|---:|
| 8 | 7.242 | 13.913 | 1.675 | 15.963 | 3.142 |
| 12 | 7.460 | 19.473 | 1.647 | 20.390 | 3.967 |
| 16 | 7.892 | 20.005 | 1.555 | 19.848 | 3.993 |

## Scope

| Ticket | Work |
|---|---|
| [GUNG-442](phase19-442.md) | Ordered DPP wave sums and width-one specialization. Solo +0.116% over 96 outputs. |
| [GUNG-443](phase19-443.md) | Reuse Q8 slices and group residual reads. Solo +0.36% over 96 outputs. |
| [GUNG-444](phase19-444.md) | Paired down rows, full width-eight up and uneven tiles. Width-eight latency −0.50%. |
| [GUNG-445](phase19-445.md) | Publish trunk and solo draft snapshots from normalization. Grouped reads overlap GUNG-443. |
| [GUNG-446](phase19-446.md) | Keep split dispatch. Cooperative grid stalled; five alternatives lost with rotating weights. |
| [GUNG-447](phase19-447.md) | Expand down weights into gate scratch and specialize complete gate tiles. 8K prefill +1.96%. |
| [GUNG-448](phase19-448.md) | Vectorized normalization and packed Q8 stores. Solo +1.14% over 160 outputs. |
| [GUNG-449](phase19-449.md) | Q5_K draft down and fused post/up. Solo +0.77% over 160 outputs with GUNG-443 fixed. |
