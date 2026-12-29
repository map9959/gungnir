# Four-stream MTP verification (GUNG-316)

The [fixed-width controls](phase12-controls.md) favored two rows per
stream on four short essay prefixes. Neither the [routed](phase12-expert.md)
nor [wide Q8](phase12-wide.md) experiment reduced the cost of verifying
more rows. Check whether later positions in a 400-token HTTP response
accept enough extra drafts to offset the cost.

## Adaptive entry

Use `9a4b3ed` and change only the scheduler. With four speculative jobs,
16 rows and at least 12 snapshots, raise the shared draft cap from one
to three and freeze the per-slot depth while all four are ready. Keep
water filling, queue space, remaining length, rotation and rollback
checks. A slot can enter this cohort with a lower adaptive depth.

The Qwen4 operator test, mixed MTP four-predictor test (two rejected
spans, subsequent AR KLD zero) and frozen 300-token essay (all matched,
zero prompt top-64 KLD and maximum logit difference) passed. Use the
Phase 11 C4 client with original weights, FP16 KV, 65,536 draft rows,
three warm-ups and two timed passes per process under the benchmark lock.
All 32 timed streams reached 400 output events.

| Leg | Steady tok/s | Timed peak rows | Drafted | Accepted | Process reads, GB | Median W |
|---|---:|---|---:|---:|---:|---:|
| A1 | 122.98 | 8–9 | 1,994 | 1,241 | 1.72 | 85.03 |
| B1 | 104.91 | 15 | 4,032 | 1,666 | 2.78 | 85.30 |
| B2 | 105.26 | 15 | 4,116 | 1,656 | 2.79 | 85.07 |
| A2 | 125.73 | 8–9 | 1,963 | 1,255 | 2.52 | 85.03 |

Reads and power include warm-ups. Timed draft acceptance fell from
63.1% to 40.8%. The trial more than doubled proposal count for a 33%
increase in accepted drafts. Paging affected both arms; the independent
warm sweep also favored eight rows. All timed trial streams peaked at
15 rows, so this experiment alone does not establish full-width cost.

## Four rows per stream

Repeat the gates and ABBA, ignoring the previous per-slot depth when
four predictors are ready. Retain the same output, snapshot and row
limits. The same correctness checks passed. Every timed trial request
now reached a 16-row batch. All 32 timed streams completed 400 outputs.

| Leg | Steady tok/s | Timed peak rows | Drafted | Accepted | Process reads, GB | Median W |
|---|---:|---|---:|---:|---:|---:|
| A1 | 128.87 | 8–9 | 1,947 | 1,270 | 1.60 | 84.99 |
| B1 | 94.96 | 16 | 4,346 | 1,694 | 2.50 | 85.24 |
| B2 | 104.41 | 16 | 4,368 | 1,695 | 3.03 | 85.06 |
| A2 | 125.43 | 8–9 | 1,976 | 1,256 | 2.29 | 85.03 |

**Revert both trials.** Even the fastest full-width sample (105.69)
trailed the slowest control (122.44). The added work exceeded the
benefit of more accepted drafts. Keep the existing four-predictor policy
and 16-row, 12-snapshot capacity. The 155 tok/s goal remains open.
The [local Loom controls](phase12.md) also gave no four-stream essay
advantage to automatic drafting over MTP. Defer multi-stream DFlash2
until a structured workload demonstrates an advantage worth its extra
state and rollback work.
