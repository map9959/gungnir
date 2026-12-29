# GUNG-359: concurrent PLE reads

The original changing-prompt C4 trace had 671 of 676 miss batches below
the 128-row parallel cutoff (61.7 rows on average; mean 3.91 ms, p95
7.13 ms). `PleReader` starts up to seven helpers once per engine. The
caller participates, taking one row at a time for decode or eight sorted
rows at a time from 128 rows up. Fewer than eight rows stay serial.
The caller waits for every reader before upload or error propagation.

## Correctness

- 39/39 CTests; frozen M4 essay 300/300, zero top-k KLD and max error.
  Scheduler cancellation and reuse passed. The expanded reader test also
  passed 20 repeats and local ASan/UBSan and TSan runs, covering 36/72/512
  byte rows, duplicates, EOF recovery and shutdown on descriptor failure.
- Story, source and ledger FP32 replay reports matched the frozen Phase 13
  controls byte for byte (forced matches 690, 700 and 700 of 704). The
  candidate library linked at 04:48:31; replay files opened at 04:51:14,
  04:51:48 and 04:52:23 on the same host.
- Separate `--mtp --long`: four sparse rollbacks, three and seven rejected
  spans, zero AR max KLD and exact depth 0–3 transitions.

## Changing lighthouse HTTP C4

`map9959`, gfx1151, ROCm Clang 22 Release, Qwen4-35B-A3B UD-Q4_K_XL,
FP16 KV, no repack, ctx 1024, M4 depth 3, draft vocab 65536, four predictors.
Phase 14 final (A) vs reader based on `d9c0c92` (B), one locked `--bench`
ABBA. Original `pressure10.sh` and release `--loom c4` client, fresh server
per leg, three warmups then three valid timed passes of 4 × 400 tokens.
Reads are server `read_bytes` deltas including warmups; drafts are timed only.

| Leg | Steady tok/s median [min–max] | Reads MiB | Accepted/drafted |
|---|---:|---:|---:|
| A1 | 153.34 [150.48–155.03] | 161.81 | 1859/2962 |
| B1 | 168.93 [168.61–170.10] | 138.13 | 1889/2940 |
| B2 | 168.74 [165.67–169.42] | 113.48 | 1869/2951 |
| A2 | 156.86 [156.58–160.39] | 106.65 | 1905/2906 |

Keep: mean of leg medians 155.10 → 168.83 tok/s (+8.86%), pooled
acceptance 64.14% → 63.79%. Page-cache warming reduced reads across legs;
both B legs beat A2 despite more physical reads.

A separate instrumented B run measured 1,434 nonempty fetches of ≤256
rows (mean 73.3 rows, 0.490 ms, p95 1.203 ms). Their combined 702 ms
across six passes of roughly nine seconds each bounds potential savings
from completely hiding these reads at about 1.3% on this run. Leave
layer zero inside the decode graph: splitting it adds another launch on
every replay, including cache hits. Prefill retains its existing overlap.
