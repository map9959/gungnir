# Phase 30: Qwen4 performance profile

**Where to spend time:** C++ already needs fewer passes than Loom.
Reduce the cost of the draft head. Scheduling needs more accepted
tokens per pass. It alone accounts for more lost time than the net
gap across the six requests. Do not assume a common fix.

Baseline `972957f`, gfx1151, original 35B-A3B UD-Q4_K_XL shards,
FP16 KV, original Q6_K target. The last broad [decode profiles](../24-26-accuracy/phase25.md#decode-profiles)
were the Phase 25 release `5e16c0f` qualified at `20256b6`, December 25.
[Phase 24](../24-26-accuracy/phase24.md#dispatch-profiles) also broke down 8K and 32K
prefill. Phase 27 profiled individual DFlash2 operators. Phase 29's
profiler output was empty. For this refresh use the Phase 25 AQL and
rocprofiler runtime libraries (ROCm 7.2.1) on the library path.
Check for HSA initialization and an actual results database.

## Default MTP kernel profile

Same short essay, depth three, 65,536 draft vocabulary, 40 outputs,
zero warmups and one repetition. Run separate `rocprofv3` trace and
`FETCH_SIZE` passes. Match dispatch ID, kernel name and grid on all
13,957 dispatches. [Solo SQL](../../../scripts/qwen4_solo.sql) isolates
19 decode cycles. Summed device ms/cycle:

| Family | Phase 25 | Current |
|---|---:|---:|
| Dense projections | 6.116 | 6.130 |
| Routed gate/up | 3.870 | 3.917 |
| Routed down | 2.348 | 2.369 |
| HC | 2.181 | 2.198 |
| Draft and catch-up | 1.432 | 1.434 |
| Target head | 1.071 | 1.072 |
| GDN | 0.476 | 0.486 |
| All dispatches | 19.163 | 19.325 |

Dense and routed work account for 64.2% of device time; adding HC
brings this to 75.6%. A 5% reduction across the first three rows
would save 0.62 ms/cycle on this shape. That is a budget calculation.
Device sums can overlap, exclude host gaps and depend on verification
width. Raw fetch counters undercount known payloads. Neither these
sums nor cross-engine wall times establish a per-kernel Loom gap.

Sequential MTP option 2, full 512-output C++ and scheduling traces:
176 / 183 passes, 120,767 / 125,444 decode dispatches. Summed device
work was 21.055 / 21.052 ms per pass. Dense took 6.105 / 6.103,
routed gate/up 4.563 / 4.597, down 2.745 / 2.755, HC 2.194 / 2.196,
draft and catch-up 2.047 / 2.054 and target head 1.053 / 0.986.
Width four accounted for 141 / 146 passes. Prioritize width-four
experiments for shared benefits across the two MTP workloads.

## Wide verification, C4 and prefill

[Wide SQL](../../../scripts/qwen4_wide.sql) matched the counter replay.
Six target passes per width, device ms/pass excluding proposal and
rollback. At width 16, routed gate/up plus down take 52.8% of the
total. Default C4 generally exercises width eight.

| Width | Phase 25 | Current | Gate/up | Down | WMMA | GDN recurrence | Head |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | 23.863 | 23.907 | 6.395 | 3.765 | 6.818 | 1.387 | 1.212 |
| 12 | 31.924 | 32.075 | 10.747 | 5.203 | 7.182 | 1.494 | 2.008 |
| 16 | 36.515 | 36.517 | 13.086 | 6.192 | 7.406 | 1.677 | 2.049 |

Changing-prompt C4 HTTP, default Gungnir versus Loom automatic,
two overlap windows per fresh server, all eight valid. In order:
Gungnir 218.33, Loom 211.83, Loom 223.82, Gungnir 223.82 tok/s.
Mean 221.07 versus 217.83 (+1.49%). One pair tied. At fixed work
reaching 230 requires 3.88% less time. Peak sampled device-wide
VRAM plus GTT: 25.261 versus 28.957 GiB.

Single-output documents at 8,143 / 33,370 prompt tokens matched
3,232 / 13,289 dispatch IDs, symbols and grids between the traces
and counter replays. Device sums were 2,306 / 10,300 ms. Routed
projections took 514 / 2,196, packed dense 507 / 2,037, HC 272 /
1,101, sparse KV 166 / 1,412, GDN 182 / 768 and selection 18 /
321 ms. KV plus selection rose from 8.0% to 16.8% of device work.
For long-context prefill prioritize sparse KV reuse. The last paired
HTTP prefill and 32K continuation comparisons remain [Phase 25](../24-26-accuracy/phase25.md);
the new traces do not measure a change in the lead over Loom.

## How to separate pass count from pass cost

For the six [Phase 26](../24-26-accuracy/phase26.md) requests, measure the first-to-last
text interval for 511 tokens after the seed. Collect Loom `/metrics`
immediately after warmup and after each response, outside the timed
interval. Subtract one prefill traversal per request. Check that
passes plus accepted draft inputs equal 511 before using the result.
Read Gungnir cycle counts from native replay, checking all generated
IDs against Phase 26. Timing-sensitive fallback can change the native
count relative to HTTP. Use HTTP for the rate comparison.

For each engine, tokens per pass = 511 / passes. Mean wall milliseconds
per pass = 511,000 / (tok/s × passes). This includes client overhead
and any overlap. The change in throughput factors into the change in
yield divided by the change in cost per pass. The two engines use
different chat templates and may generate different answers, so
neither factor alone identifies an implementation difference.

## Six-request HTTP comparison

Gungnir experimental `GUNGNIR_ADAPTIVE_DFLASH2=2` versus Loom 0.3.0
automatic, full preset, 512 outputs, temperature zero, thinking off,
one essay warmup. All samples valid on the first attempt. The Loom
template added 11 tokens each. Rates below pool equal output counts
by elapsed time. Order G L L G, then an extra G leg after observing
storage reads. Separate locked jobs intervened after the first G leg:
the initial Loom residency guard refused launch before GPU memory was
released. Retain all legs. Gungnir read 246.6 / 2.1 / 0.05 MiB during
the panels; Loom read 20.6 / 0.73 MiB. The slowest scheduling sample
was in the last G leg, so storage alone cannot explain the variation.

| Request | Gungnir runs | Loom runs | Pooled G / L tok/s | G vs L |
|---|---|---|---:|---:|
| C++ | 129.14 / 132.97 / 132.69 | 139.48 / 141.58 | 131.58 / 140.53 | −6.37% |
| Scheduling | 119.61 / 121.86 / 109.05 | 162.95 / 164.48 | 116.56 / 163.71 | −28.80% |
| Fiction | 90.59 / 93.20 / 93.94 | 88.33 / 89.08 | 92.56 / 88.70 | +4.35% |
| French | 88.71 / 91.10 / 92.01 | 89.42 / 90.49 | 90.59 / 89.95 | +0.71% |
| Chinese | 62.06 / 63.34 / 63.82 | 58.67 / 59.10 | 63.06 / 58.89 | +7.09% |
| JSON | 104.88 / 107.15 / 107.97 | 104.62 / 106.86 | 106.65 / 105.73 | +0.87% |

Average panel times: 32.324 versus 31.710 seconds (−1.90% throughput).
Gungnir lost 1.262 s on scheduling and 0.247 s on C++. It recovered
0.575 s on Chinese and 0.240 s on fiction. Excluding scheduling gives
+2.32%, a diagnostic of concentration. The sample ranges overlap on
French and JSON. Peak sampled residency: 25.986 versus 28.819 GiB.

### Pass accounting

Separate instrumented Gungnir HTTP leg with zero decode reads or major
faults. Counts agreed with the native run; the latter matched all
3,072 Phase 26 IDs for each of default MTP, sequential option 2 and
assisted DFlash2. Both full Loom legs had identical counter deltas.
Every request on both engines satisfied passes + accepts = 511.

| Request | Passes G / L | Accepted G / L | Proposed G / L | Tokens/pass G / L | Wall ms/pass G / L |
|---|---:|---:|---:|---:|---:|
| C++ | 138 / 152 | 373 / 359 | 552 / 531 | 3.70 / 3.36 | 27.82 / 23.92 |
| Scheduling | 183 / 122 | 328 / 389 | 498 / 513 | 2.79 / 4.19 | 22.49 / 25.59 |
| Fiction | 258 / 280 | 253 / 231 | 511 / 472 | 1.98 / 1.83 | 21.08 / 20.57 |
| French | 262 / 273 | 249 / 238 | 553 / 516 | 1.95 / 1.87 | 21.19 / 20.81 |
| Chinese | 438 / 429 | 73 / 82 | 291 / 589 | 1.17 / 1.19 | 18.29 / 20.23 |
| JSON | 215 / 204 | 296 / 307 | 487 / 623 | 2.38 / 2.50 | 22.01 / 23.69 |

The instrumented Gungnir leg delivered 133.09 / 124.16 / 93.97 /
92.04 / 63.79 / 107.97 tok/s. The uninstrumented legs do not expose
cycle counts. Native DFlash2 cycles were 138 / 3 / 3 / 3 / 3 / 37.
Separate matched 4,096-capacity Loom runs changed from forced MTP
depth three to automatic depth seven. C++ went 186 → 152 passes
(124.48 → 141.65 tok/s), scheduling 166 → 122 (134.78 → 164.94).
Automatic counters matched the full preset. These runs change the
drafter and depth together.

### What to test first

1. **Reduce C++ proposal cost.** At 138 passes the instrumented run
   needs 26.35 ms/pass to tie Loom, a saving of 1.47 ms/pass. The
   request reported 711.94 ms drafting and 3,111.96 ms verifying.
   Profiling itself triggered fallback after three blocks, so repeat
   with just the time check disabled in a scratch build. This restored
   the 138-block C++ path. Scheduling then ran 159 blocks, a diagnostic
   of staying on DFlash2. Both matched all 512 IDs. Use
   [assisted SQL](../../../scripts/qwen4_assisted.sql) on these traces.

   | Proposal stage, device ms/block | C++ | Scheduling |
   |---|---:|---:|
   | Draft Q6_K projection | 1.897 | 1.892 |
   | Mask network | 1.819 | 1.842 |
   | MTP assist | 0.346 | 0.344 |
   | Top 16 | 0.118 | 0.116 |
   | Selector | 0.035 | 0.034 |
   | Position copy | 0.001 | 0.001 |

   A 417.18 MB draft projection in 1.897 ms corresponds to 220 GB/s
   of weight payload. First replay a compact **draft-only** head with
   Q6_K rescoring on shortlisted rows. Keep the target untouched. At
   the same payload rate, even a 640-byte-per-row sketch would save
   only about 1.17 ms before rescoring. Check lost accepted prefixes
   and pair with mask-network profiling. Selector-only tuning cannot
   close the gap on execution time alone.
2. **Raise scheduling yield.** At 22.49 ms/pass, tying Loom requires
   about 139 passes and 3.68 tokens/pass. The current run took 183.
   Even keeping the assisted drafter active took 159, at higher cost
   per pass. On the live path Gungnir proposed only 15 fewer tokens
   than Loom but accepted 61 fewer. Compare proposal survival by
   position on repeated structured spans, including decisions to skip
   costly low-confidence tails. Test time per token on complete
   requests. [Phase 28](phase28.md) already rejected simple history
   bonuses, and [Phase 29](phase29.md) showed that a short initial
   trial can misjudge later spans. Measure timing sensitivity: the
   109.05 tok/s sample lacks pass counts, so its cause is unresolved.
3. **Protect existing wins.** Chinese benefits from cheaper passes
   despite lower yield. Fiction wins through fewer passes. Check both
   alongside C4 before retaining a change. French and JSON need more
   pairs before claiming a consistent lead.
