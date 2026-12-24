# GUNG-383: second C4 drafts after recent hits

Baseline `95e2c5c`, scheduler trial `372b2b1`. Release, Clang 22 (host
and HIP), gfx1151, Qwen4-35B-A3B-UD-Q4_K_XL, original weights, FP16 KV,
M4 depth 3, draft vocabulary 65,536.

The [Phase 15 trace](phase15-audit.md) attributed 15.46 of 34.80 ms of
width-eight kernel time to routed projections. In the corrected 96-cycle
replay, widening from 8 to 12 increased verified rows from 768 to 1,152
and commits from 645 to 756. At 37.32 vs 45.71 ms/cycle (last warm runs),
width 12 needed about 790 commits to break even. These runs advance to
different token positions.

Test whether recent first-draft acceptance identifies when to widen.
With four speculative requests sharing rollback storage, allow a second
draft only for streams that accepted at least one draft on their previous
call, and only when at least three qualify. Preserve the row, snapshot,
output and remaining-token limits. This avoids the extra probability
readback in the [previous confidence trial](phase15-depth.md). Solo,
target verification and rollback are unchanged.

There is little predictive signal in the fixed replay: among the 167
stream positions that would qualify in the width-12 trace, 54 (32.3%)
committed both drafts, versus 129/384 (33.6%) overall. This retrospective
count cannot predict timing for a scheduler that changes the next prefix.

## Correctness

`qwen4-kernels` and `qwen4-depth` passed. The frozen AR oracle matched
300/300 greedy tokens with zero top-k KLD and max absolute difference.
`gungnir-batch-test --mtp --four` passed three rejected spans; `--mtp
--long` passed four sparse pooled block rollbacks and groups of three
and seven rejected spans. AR max KLD was zero.

A temporary scheduler check submitted four copies of the stalled-client
rain lesson for 64 tokens each. Peak verified rows rose from 8 to 12.
The initial comparison to a single scheduled stream failed: all four
streams first differed at token 34. Repeating with the baseline library
showed the same divergence. Comparing C4 directly, all 256 token IDs
matched between baseline and trial. The solo discrepancy remains
unexplained; this check establishes parity only for that C4 sample.

## Paired requests

Warm ABBA under `--bench`, two measured repetitions per leg. Each leg
ran the native 300-token printing-press essay after one warmup, then
started a fresh HTTP server with four predictors and context 1024.
The same concurrent client used default warmups and a fresh timestamp
on each lighthouse prompt. C4 throughput covers the four-way overlap.

| Median [min, max] tok/s | Default | Trial | Change |
|---|---:|---:|---:|
| C4 overlap | 171.22 [169.82, 172.98] | 170.37 [167.09, 171.78] | −0.50% |
| Solo decode | 78.227 [78.119, 78.286] | 78.230 [78.153, 78.278] | +0.003% |

Every timed C4 stream returned 400 tokens and 400 events. Server storage
reads rose 122–193 MB per leg including warmups. Solo stayed at 149 cycles
and 150/301 drafts accepted. For each arm, the 16 timed HTTP streams
produced 6,384 decode tokens after removing one seed per request. Subtract
accepted drafts to obtain stream verification calls, then add actual
drafts to count verified rows. These whole-request counts include joins
and tails; they do not measure synchronized four-stream cycles.

| Arm | Accepted / drafted | Stream calls | Tokens/call | Verified rows |
|---|---:|---:|---:|---:|
| Default | 2,536 / 3,895 | 3,848 | 1.659 | 7,743 |
| Trial | 2,890 / 5,159 | 3,494 | 1.827 | 8,653 |

Yield per call rose 10.1%, but verification processed 11.8% more rows
and acceptance fell from 65.1% to 56.0%. The changing prompts and
overlapping ranges preclude a firm slowdown claim. There was no measured
throughput win. Reverted in `ad49177`; keep the default one-draft C4 cap.
