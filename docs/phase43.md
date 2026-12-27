# Phase 43: verification and proposal traffic

Baseline `727c6d2`, gfx1151, ROCm Clang 22 Release, original
Q4_K_XL and Q8_0 DFlash2 files, FP16 KV, greedy verification,
32 GiB cap and 2 GiB reserve. [Phase 42](phase42.md) identified
an extra 2.03 ms per pass on code and 2.25 ms on tables versus
Loom. The comparison includes both proposal and verification.

## Profile a sustained wide request

Use the CSV sensor prompt from [Phase 39](phase39-prompts.txt),
line 4. Run `gungnir-bench --model "$model" --dflash2 "$draft"
--prompt "$prompt" --max-tokens 512 --reps 1 --warmup 0 --spec-stats`
under separate `rocprofv3` trace and `FETCH_SIZE` runs. Both
used 65 eight-row passes and one four-row pass, 458 proposals
and 445 accepted. All 61,121 dispatches matched by ID, kernel
and grid. Exclude prefill and the four-row pass from target
measurements. Divide the draft filter by 66 calls.

| Kernel | ms/pass | Raw MB/pass |
|---|---:|---:|
| Q4_K gate/up | 5.327 | 492.52 |
| Q5_K gate/up | 4.365 | 452.18 |
| Q6_K down | 3.493 | 391.62 |
| Q5_K down | 2.009 | 191.03 |
| GDN input and attention QKV | 4.605 | 507.92 |
| Block output | 1.832 | 179.24 |
| Shared down | 0.306 | 32.89 |
| HC up | 1.145 | 101.02 |
| HC down | 1.015 | 94.65 |
| Four-bit target filter | 1.114 | 119.48 |
| Three-bit draft filter | 0.934 | 103.52 |

Raw MB are counter KiB × 1,024 / 10⁶. Do not interpret them as
physical bandwidth. Each GDN input consumes 26.88 MB in 120.37 µs
(223 GB/s of logical weights). Across each wide verification,
695 dispatches from embedding up to the deferred commit summed
to 28.63 ms of device work. Profiled elapsed times include tracing
overhead. Use unprofiled runs for throughput.

## Can the verifier drop low-confidence tail rows?

The four routed projections cost 15.19 ms/pass. Consider keeping
the eight-row dense kernels but omitting expert work for a suffix
of discarded proposals. Test the potential saving before adding
partial routing and rollback handling. Walk the [Phase 28](phase28.md)
histories with [the Phase 41 replay](../bench/verification_cost.cpp).
For a seven-proposal block, stop before the first proposal in
positions five through seven whose cumulative confidence is below
the threshold. Advance through the actual accepted prefix plus one.
Charge the usual eight-row cost less 1.4 ms per removed row, an
estimate allowing for shared experts. Leave narrow blocks unchanged.
No MTP fallback, no overhead charged for changes in scheduling.

| Threshold | C++ | Scheduling | CSV reader | Tournament | Calendar | Book exchange |
|---|---:|---:|---:|---:|---:|---:|
| 0.1 | +0.04% | +0.07% | +0.03% | 0 | 0 | 0 |
| 0.2 | +0.30% | −1.02% | +0.30% | +0.13% | +0.04% | −0.87% |
| 0.3 | −0.96% | −0.46% | +1.33% | −0.38% | −0.32% | −0.81% |
| 0.4 | −1.39% | −1.79% | −0.98% | −0.44% | −0.92% | −0.74% |

At 0.1 the four held-out requests dropped only one row in total.
All four lost at every threshold from 0.4 to 0.7 in 0.1 steps.
Keep the existing verification widths.

## Adaptive DFlash2 draft filter

The seven mask rows scan a 206.60 MB filter on each block.
Among the 8,192 Phase 42 native output IDs on code and tables,
only three were at or above 98,304. The [Phase 31](phase31.md)
unconditional prefix experiments lost coverage on other workloads.
Try narrowing only after 16 outputs, provided the most recent
32 or fewer all lie in the covered set. Check again after every
pass, including the target's bonus token.

`14033af` scores the first 98,304 IDs and the last 512 containing
control tokens. At 832 bytes per row, skipping 149,504 IDs
saves 124.39 MB per eligible block, about 0.56 ms at 220 GB/s.
Write sentinel IDs for skipped partitions so stale logits cannot
enter the candidate merge. Preserve the per-mask Q6_K rescore,
assisted selection, full target vocabulary and exact verification.
Test window boundaries, stale winners and control IDs separately.
